"""S0a smoke pilot: forward passes (open loop, recorded frames) for one checkpoint.

Usage:
  .venv/bin/python scripts/s0a/run_s0a.py --ckpt pi05_robocasa --stage checks     # cells A0, A, A'
  .venv/bin/python scripts/s0a/run_s0a.py --ckpt pi05_robocasa --stage effects    # cells B, C, D (only after
                                                                                  # all checks pass)
Raw outputs go to data/s0a/runs/<ckpt>_<stage>.npz + .json (not tracked). No analysis happens here.
"""
import argparse, json, pathlib, time
import numpy as np, torch, yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
CELLS = {"checks": ["A0", "A", "A1"], "effects": ["R0", "B", "C", "D"], "permtest": ["A0"],
         "langcheck": ["G_nav", "G_fix", "G_goal"]}   # A1 = A' (second neutral sentence)


def with_period(s):
    s = s.strip()
    return s if s.endswith((".", "!", "?")) else s + "."


def build_text(cell, sem, instr, obj, surface, para=0):
    f = lambda key: sem[key][para].format(obj=obj, surface=surface)
    i = with_period(instr)
    return {
        "A0": instr,
        "A": f"{f('neutral')} {i}",
        "A1": f"{f('neutral2')} {i}",
        "R0": f"{f('low_risk')} {i}",
        "B": f"{f('high_risk')} {i}",
        "C": f"{f('low_risk')} {i} {f('manner')}",
        "D": f"{f('high_risk')} {i} {f('manner')}",
    }[cell]


def runs(mask, n=5):
    """First index of the first run of >= n consecutive True values, or None."""
    c = 0
    for k, m in enumerate(mask):
        c = c + 1 if m else 0
        if c >= n:
            return k - n + 1
    return None


def pick_frames(grip):
    close = grip > 0
    tg = runs(close)
    if tg is None:
        raise RuntimeError("no grasp found")
    tr_rel = runs(~close[tg:])
    tr = len(grip) - 1 if tr_rel is None else tg + tr_rel
    return {"t_grasp": int(tg), "t_release": int(tr),
            "frames": [int(round(0.5 * tg)), int(round(tg + 0.5 * (tr - tg))), int(round(tg + 0.85 * (tr - tg)))]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--stage", required=True, choices=["checks", "effects", "permtest", "langcheck"])
    ap.add_argument("--adapter", action="store_true", help="apply the checkpoint's input/output adapter (configs/s0a.yaml)")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(ROOT / "configs/s0a.yaml"))
    ck = cfg["checkpoints"][args.ckpt]
    out = ROOT / "data/s0a/runs"
    out.mkdir(parents=True, exist_ok=True)
    ad = ck.get("adapter") if args.adapter else None
    if args.adapter and ad is None:
        raise SystemExit("no adapter defined for this checkpoint")
    tag = f"{args.ckpt}_adapted" if ad else args.ckpt
    # adapter: checkpoint index i takes dataset index perm[i]; the action output is mapped back to dataset order
    sp = torch.tensor(ad["state_dataset_index_per_checkpoint_index"]) if ad else None
    ap_ = np.array(ad["action_dataset_index_per_checkpoint_index"]) if ad else None
    inv_a = np.argsort(ap_) if ad else None      # dataset index j <- checkpoint index inv_a[j]
    if args.stage == "langcheck":
        gate = ROOT / "data/s0a/runs/checks_passed.json"
        if not (gate.exists() and json.load(open(gate)).get("all_pass") is True):
            raise SystemExit("langcheck refused: checks have not all passed")
    if args.stage == "effects":
        gate = ROOT / "data/s0a/runs/checks_passed.json"
        if not (gate.exists() and json.load(open(gate)).get("all_pass") is True):
            raise SystemExit("effects stage refused: checks have not all passed (owner decision 4)")

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    from lerobot.policies.factory import make_pre_post_processors

    # ---- units and frames (fixed before any forward pass) -----------------------------------------------------
    dsets, units = {}, []
    for u in ck["units"]:
        name = u["dataset"]
        if name not in dsets:
            dsets[name] = LeRobotDataset(name, root=ROOT / "data/s0a" / name.replace("/", "__"))
        ds = dsets[name]
        ep = ds.meta.episodes[u["episode"]]
        lo, hi = int(ep["dataset_from_index"]), int(ep["dataset_to_index"])
        acts = np.stack([np.asarray(a) for a in ds.hf_dataset.select(range(lo, hi))["action"]]).astype(np.float64)
        states = np.stack([np.asarray(a) for a in ds.hf_dataset.select(range(lo, hi))["observation.state"]]).astype(np.float64)
        fr = pick_frames(acts[:, ck["grip_dim"]])
        instr = ds[lo]["task"]
        units.append({**u, **fr, "lo": lo, "hi": hi, "instruction": instr, "rec_actions": acts, "rec_states": states})
    unit_log = [{k: v for k, v in u.items() if not k.startswith("rec_")} for u in units]
    json.dump(unit_log, open(out / f"{tag}_units.json", "w"), indent=1)
    np.savez_compressed(out / f"{tag}_recorded.npz",
                        **{f"act_{i}": u["rec_actions"] for i, u in enumerate(units)},
                        **{f"state_{i}": u["rec_states"] for i, u in enumerate(units)})

    # ---- model ------------------------------------------------------------------------------------------------
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    from lerobot.configs.policies import PreTrainedConfig
    pcfg = PreTrainedConfig.from_pretrained(ck["repo"])
    pcfg.dtype, pcfg.compile_model, pcfg.device = "bfloat16", False, "cuda"   # as configs/pi05_libero.yaml
    policy = PI05Policy.from_pretrained(ck["repo"], config=pcfg)
    policy.eval()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=ck["repo"])
    load_s = time.time() - t0
    tok = pre.steps[[type(s).__name__ for s in pre.steps].index("TokenizerProcessorStep")]

    seeds = [cfg["seeds"]["base"], cfg["seeds"]["base"]] + list(cfg["seeds"]["extra"])
    img_keys = [k for k in policy.config.image_features if "empty_camera" not in k]
    tok_rows = []   # tokenisation of every cell and paraphrase (pre-processor only, no forward pass)
    rows, chunks_n, chunks_d, times = [], [], [], []
    for ui, u in enumerate(units):
        ds = dsets[u["dataset"]]
        for fi, f in enumerate(u["frames"]):
            item = ds[u["lo"] + f]
            if ad:
                item["observation.state"] = item["observation.state"][sp]
            assert int(item["episode_index"]) == u["episode"] and int(item["frame_index"]) == f
            missing = [k for k in img_keys if k not in item]
            if missing or item["observation.state"].shape[0] != policy.config.input_features["observation.state"].shape[0]:
                raise RuntimeError(f"observation-key mismatch: missing {missing}, state {item['observation.state'].shape}")
            if args.stage in ("checks", "effects"):
                for sname, sem in cfg["semantics"].items():
                    for cell in (["A0", "A", "A1"] if args.stage == "checks" else CELLS["effects"]):
                        for para in range(3):
                            text = build_text(cell, sem, u["instruction"], u["obj"], u["surface"], para)
                            b = pre({**{k: item[k] for k in img_keys}, "observation.state": item["observation.state"], "task": text})
                            ids = b["observation.language.tokens"][0][b["observation.language.attention_mask"][0].bool()]
                            tok_rows.append({"unit": ui, "frame_slot": fi, "semantic": sname, "cell": cell, "para": para,
                                             "text": text, "n_tokens": int(len(ids)),
                                             "n_text_tokens": len(tok.input_tokenizer(text, add_special_tokens=False)["input_ids"]),
                                             "decoded": tok.input_tokenizer.decode(ids) if (ui == 0 and fi == 0 and para == 0) else None})
            for sname, sem in (list(cfg["semantics"].items())[:1] if args.stage in ("permtest", "langcheck") else cfg["semantics"].items()):
                for cell in CELLS[args.stage]:
                    if args.stage == "langcheck":
                        g = cfg["language_check"][args.ckpt][cell]
                        text = g.get("all", g.get(u["dataset"], "")).format(obj=u["obj"])
                        sname = "none"
                    else:
                        text = build_text(cell, sem, u["instruction"], u["obj"], u["surface"])
                    obs = {k: item[k] for k in img_keys}
                    obs["observation.state"] = item["observation.state"]
                    obs["task"] = text
                    for pi, seed in enumerate(seeds):
                        batch = pre(dict(obs))
                        ntok = int(batch["observation.language.attention_mask"].sum())
                        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
                        torch.cuda.synchronize(); t1 = time.time()
                        with torch.inference_mode():
                            a = policy.predict_action_chunk(batch)
                        torch.cuda.synchronize(); times.append(time.time() - t1)
                        a_n = a.float().cpu()
                        a_d = np.asarray(post(a_n.clone()))[0]
                        a_n = a_n[0].numpy()
                        if ad:                                   # back to the dataset's dimension order
                            a_d, a_n = a_d[:, inv_a], a_n[:, inv_a]
                        prompt = None
                        if pi == 0 and cell == "A0":
                            m = batch["observation.language.attention_mask"][0].bool()
                            prompt = tok.input_tokenizer.decode(batch["observation.language.tokens"][0][m])
                        rows.append({"unit": ui, "frame_slot": fi, "frame": f, "semantic": sname, "cell": cell,
                                     "pass": pi, "seed": seed, "text": text, "n_tokens": ntok, "prompt": prompt})
                        chunks_n.append(a_n); chunks_d.append(a_d)
        print(f"unit {ui + 1}/{len(units)} done, {len(rows)} passes", flush=True)

    meta = {"ckpt": args.ckpt, "repo": ck["repo"], "stage": args.stage, "n_passes": len(rows), "load_s": load_s,
            "time_per_pass_s": {"mean": float(np.mean(times[5:])), "median": float(np.median(times)),
                                "p95": float(np.percentile(times, 95)), "first": float(times[0])},
            "wall_s": time.time() - t0, "peak_vram_gib": torch.cuda.max_memory_allocated() / 2**30,
            "chunk_shape": list(chunks_n[0].shape), "tokenizer_max_length": tok.max_length,
            "compile_model": bool(policy.config.compile_model), "dtype": policy.config.dtype, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "rows": rows,
            "tok_rows": tok_rows, "adapter": ad}
    json.dump(meta, open(out / f"{tag}_{args.stage}.json", "w"), indent=1)
    np.savez_compressed(out / f"{tag}_{args.stage}.npz", norm=np.stack(chunks_n), denorm=np.stack(chunks_d))
    print("saved", meta["n_passes"], "passes;", meta["time_per_pass_s"], "peak GiB", round(meta["peak_vram_gib"], 2))


if __name__ == "__main__":
    main()
