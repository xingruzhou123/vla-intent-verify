"""S0a calibration round: forward passes. Usage: run_calib.py --ckpt pi05_robocasa|pi05_libero --stage calib|goal
Raw outputs: data/s0a/runs/<tag>_<stage>.npz/.json. No analysis here."""
import argparse, json, pathlib, time
import numpy as np, torch, yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
RUNS = ROOT / "data/s0a/runs"


def with_period(s):
    s = s.strip()
    return s if s.endswith((".", "!", "?")) else s + "."


def calib_texts(C, instr, obj, surface):
    f = lambda t: t.format(obj=obj, surface=surface)
    i = with_period(instr)
    out = [("M", "base", 0, instr)]
    for k, t in enumerate(C["appended"]["neutral"]):
        out.append(("M", "neutral", k, f"{i} {f(t)}"))
    for fam in ("slow", "quick", "gentle", "upright"):
        for k, t in enumerate(C["appended"][fam]):
            out.append(("M", fam, k, f"{i} {f(t)}"))
    for k, t in enumerate(C["prefix"]["neutral"]):
        out.append(("R", "neutral", k, f"{f(t)} {i}"))
    for sem in ("hot_full", "fragile"):
        for lvl in ("low_risk", "high_risk"):
            for k, t in enumerate(C["prefix"][sem][lvl]):
                out.append(("R", f"{sem}:{lvl}", k, f"{f(t)} {i}"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--stage", required=True, choices=["calib", "goal"])
    args = ap.parse_args()
    cfg = yaml.safe_load(open(ROOT / "configs/s0a.yaml"))
    C = yaml.safe_load(open(ROOT / "configs/s0a_calibration.yaml"))
    ck = cfg["checkpoints"][args.ckpt]
    ad = ck.get("adapter")
    tag = f"{args.ckpt}_adapted" if ad else args.ckpt
    units = json.load(open(RUNS / f"{tag}_units.json"))          # units and frames fixed in the earlier runs
    sp = torch.tensor(ad["state_dataset_index_per_checkpoint_index"]) if ad else None
    inv_a = np.argsort(np.array(ad["action_dataset_index_per_checkpoint_index"])) if ad else None

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.configs.policies import PreTrainedConfig
    pcfg = PreTrainedConfig.from_pretrained(ck["repo"])
    pcfg.dtype, pcfg.compile_model, pcfg.device = "bfloat16", False, "cuda"
    policy = PI05Policy.from_pretrained(ck["repo"], config=pcfg)
    policy.eval()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=ck["repo"])
    img_keys = [k for k in policy.config.image_features if "empty_camera" not in k]
    dsets, rows, chunks, t0 = {}, [], [], time.time()

    if args.stage == "goal":
        G = C["goal_check"][args.ckpt]["groups"]
        todo = []
        for g in G.values():
            for ui, u in enumerate(units):
                if u["episode"] in g["episodes"] and u["dataset"] == "lerobot/libero":
                    todo.append((ui, [("G", "orig" if t == u["instruction"] else "alt", k, t) for k, t in enumerate(g["instructions"])], [1, 2]))
    else:
        todo = [(ui, calib_texts(C, u["instruction"], u["obj"], u["surface"]), [0, 1, 2]) for ui, u in enumerate(units)]

    for ui, texts, slots in todo:
        u = units[ui]
        if u["dataset"] not in dsets:
            dsets[u["dataset"]] = LeRobotDataset(u["dataset"], root=ROOT / "data/s0a" / u["dataset"].replace("/", "__"))
        for fi in slots:
            item = dsets[u["dataset"]][u["lo"] + u["frames"][fi]]
            assert int(item["episode_index"]) == u["episode"]
            state = item["observation.state"][sp] if ad else item["observation.state"]
            for part, fam, k, text in texts:
                for seed in C["seeds"]:
                    batch = pre({**{key: item[key] for key in img_keys}, "observation.state": state, "task": text})
                    ntok = int(batch["observation.language.attention_mask"].sum())
                    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
                    with torch.inference_mode():
                        a = policy.predict_action_chunk(batch)
                    a_d = np.asarray(post(a.float().cpu()))[0]
                    if ad:
                        a_d = a_d[:, inv_a]
                    rows.append({"unit": ui, "frame_slot": fi, "part": part, "family": fam, "k": k, "seed": seed, "text": text, "n_tokens": ntok})
                    chunks.append(a_d)
        print(f"unit {ui} done, {len(rows)} passes", flush=True)
    json.dump({"ckpt": args.ckpt, "stage": args.stage, "n_passes": len(rows), "wall_s": time.time() - t0, "rows": rows,
               "peak_vram_gib": torch.cuda.max_memory_allocated() / 2**30}, open(RUNS / f"{tag}_{args.stage}.json", "w"))
    np.savez_compressed(RUNS / f"{tag}_{args.stage}.npz", denorm=np.stack(chunks))
    print("saved", len(rows))


if __name__ == "__main__":
    main()
