"""Internal speed-controllability test on pi05_robocasa (configs/speed_direction_test.yaml).
Stages: extract (train split) -> select (validation split) -> test (frozen configuration, once).
Usage: .venv/bin/python scripts/s0a/speed_direction.py --stage extract|select|test
Raw outputs: data/s0a/speed/. Direct activation interventions only."""
import argparse, json, pathlib, sys, time
import numpy as np, torch, yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "data/s0a/speed"
sys.path.insert(0, str(ROOT / "scripts/s0a"))
from run_s0a import pick_frames  # noqa: E402

cfg = yaml.safe_load(open(ROOT / "configs/s0a.yaml"))
T = yaml.safe_load(open(ROOT / "configs/speed_direction_test.yaml"))
ck = cfg["checkpoints"]["pi05_robocasa"]
AD = ck["adapter"]
NL, NS, N = 18, 10, 10
STEPSETS = {"all": list(range(10)), "early": list(range(5)), "late": list(range(5, 10))}


def build_splits():
    """Episode lists and frames, from the recorded data only."""
    import pandas as pd, glob
    rng = np.random.default_rng(2026)
    S = {"train": [], "validation": [], "test": []}
    for name in T["datasets"]:
        d = ROOT / "data/s0a" / name.replace("/", "__")
        df = pd.concat([pd.read_parquet(f, columns=["episode_index", "index", "action", "observation.state"]) for f in sorted(glob.glob(str(d / "data/*/*.parquet")))])
        eps = {}
        for e, g in df.groupby("episode_index"):
            a = np.stack(g["action"].values); s = np.stack(g["observation.state"].values)
            try:
                fr = pick_frames(a[:, ck["grip_dim"]])
            except RuntimeError:
                continue
            if fr["t_release"] - fr["t_grasp"] < 30 or fr["t_release"] + 1 >= len(a):
                continue
            eps[int(e)] = (int(g["index"].iloc[0]), a, s, fr)
        order = rng.permutation(sorted(eps))
        k = 0
        for split in ("train", "validation", "test"):
            n = T["splits"][split]["episodes_per_dataset"]
            for e in order[k:k + n]:
                lo, a, s, fr = eps[int(e)]
                for frac in T["splits"][split]["carry_fractions"]:
                    f = int(round(fr["t_grasp"] + frac * (fr["t_release"] - fr["t_grasp"])))
                    p = s[:, 7:10]
                    sp = float(np.linalg.norm(np.diff(p[f:f + N + 1], axis=0), axis=1).mean())
                    S[split].append({"dataset": name, "episode": int(e), "frame": f, "index": lo + f, "carry_fraction": frac,
                                     "speed_next10": sp, "dist_to_release": float(np.linalg.norm(p[fr["t_release"]] - p[f])),
                                     "ee": p[f].tolist(), "rec_grip": float(a[f, ck["grip_dim"]])})
            k += n
    return S


class Rig:
    def __init__(self):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.configs.policies import PreTrainedConfig
        pcfg = PreTrainedConfig.from_pretrained(ck["repo"])
        pcfg.dtype, pcfg.compile_model, pcfg.device = "bfloat16", False, "cuda"
        self.policy = PI05Policy.from_pretrained(ck["repo"], config=pcfg).eval()
        self.pre, self.post = make_pre_post_processors(self.policy.config, pretrained_path=ck["repo"])
        self.ds = {n: LeRobotDataset(n, root=ROOT / "data/s0a" / n.replace("/", "__")) for n in T["datasets"]}
        self.img = [k for k in self.policy.config.image_features if "empty_camera" not in k]
        self.sp = torch.tensor(AD["state_dataset_index_per_checkpoint_index"])
        self.inv = np.argsort(np.array(AD["action_dataset_index_per_checkpoint_index"]))
        self.layers = self.policy.model.paligemma_with_expert.gemma_expert.model.layers
        assert len(self.layers) == NL
        self.cache = {}
        self.mode, self.rec, self.add, self.count = None, None, None, [0] * NL
        for i, layer in enumerate(self.layers):
            layer.register_forward_hook(self._hook(i))

    def _hook(self, i):
        def fn(mod, inp, out):
            s = self.count[i]
            self.count[i] += 1
            h = out[0] if isinstance(out, tuple) else out
            if self.mode == "record":
                self.rec[i, s] = h[0, -50:].float().mean(0).cpu()
            elif self.mode == "add" and self.add is not None and i == self.add["layer"] and s in self.add["steps"]:
                v = self.add["vec"][s].to(h.dtype)
                h2 = h + v
                return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2
        return fn

    def batch(self, fr):
        key = (fr["dataset"], fr["index"])
        if key not in self.cache:
            it = self.ds[fr["dataset"]][fr["index"]]
            assert int(it["episode_index"]) == fr["episode"] and int(it["frame_index"]) == fr["frame"]
            self.cache = {key: self.pre({**{k: it[k] for k in self.img}, "observation.state": it["observation.state"][self.sp], "task": it["task"]})}
        return self.cache[key]

    def run(self, fr, mode=None, add=None):
        b = self.batch(fr)
        self.mode, self.add, self.count = mode, add, [0] * NL
        if mode == "record":
            self.rec = torch.zeros(NL, NS, 1024)
        torch.manual_seed(T["noise_seed"]); torch.cuda.manual_seed_all(T["noise_seed"])
        with torch.inference_mode():
            a = self.policy.predict_action_chunk(b)
        assert all(c == NS for c in self.count), self.count
        self.mode = None
        return np.asarray(self.post(a.float().cpu()))[0][:, self.inv]


def proxy(c):
    return float(np.linalg.norm(c[:N][:, ck["pos_dims"]], axis=1).mean())


def sanity(c, c0):
    d, d0 = c[:N][:, ck["pos_dims"]].sum(0), c0[:N][:, ck["pos_dims"]].sum(0)
    return {"cos": float(d @ d0 / (np.linalg.norm(d) * np.linalg.norm(d0) + 1e-12)),
            "grip": float((np.sign(c[:N, ck["grip_dim"]]) == np.sign(c0[:N, ck["grip_dim"]])).mean()),
            "mode": float((np.sign(c[:N, 4]) == np.sign(c0[:N, 4])).mean()),
            "rot": float(np.linalg.norm(c[:N][:, ck["rot_dims"]], axis=1).mean()), "pos_full": float(np.linalg.norm(c[:, ck["pos_dims"]], axis=1).mean())}


def sane(rows):
    return bool(np.median([r["cos"] for r in rows]) >= 0.8 and np.mean([r["grip"] for r in rows]) >= 0.95 and np.mean([r["mode"] for r in rows]) >= 0.95)


def extract():
    S = build_splits()
    json.dump(S, open(OUT / "splits.json", "w"), indent=1)
    rig = Rig()
    tr = S["train"]
    acts = torch.zeros(len(tr), NL, NS, 1024)
    prox = []
    for i, fr in enumerate(tr):
        prox.append(proxy(rig.run(fr, mode="record")))
        acts[i] = rig.rec
    A = acts.numpy()
    # matching
    pairs, bal = [], {}
    cov_names = ["carry_fraction", "dist_to_release", "ee_x", "ee_y", "ee_z"]
    for name in T["datasets"]:
        ix = [i for i, f in enumerate(tr) if f["dataset"] == name]
        X = np.array([[tr[i]["carry_fraction"], tr[i]["dist_to_release"], *tr[i]["ee"]] for i in ix])
        Z = (X - X.mean(0)) / (X.std(0) + 1e-12)
        sp = np.array([tr[i]["speed_next10"] for i in ix])
        hi, lo = np.where(sp >= np.quantile(sp, 0.6))[0], np.where(sp <= np.quantile(sp, 0.4))[0]
        D = np.linalg.norm(Z[hi][:, None] - Z[lo][None], axis=2)
        for a_, h in enumerate(hi):
            for b_, l in enumerate(lo):
                if tr[ix[h]]["episode"] == tr[ix[l]]["episode"]:
                    D[a_, b_] = np.inf
        used_h, used_l, mine = set(), set(), []
        for flat in np.argsort(D, axis=None):
            a_, b_ = divmod(int(flat), len(lo))
            if D[a_, b_] > 1.5:
                break
            if a_ in used_h or b_ in used_l:
                continue
            used_h.add(a_); used_l.add(b_); mine.append((ix[hi[a_]], ix[lo[b_]], float(D[a_, b_])))
        smd = lambda u, v: ((X[u].mean(0) - X[v].mean(0)) / (np.sqrt((X[u].var(0) + X[v].var(0)) / 2) + 1e-12)).tolist()
        mh = [ix.index(p[0]) for p in mine]; ml = [ix.index(p[1]) for p in mine]
        bal[name] = {"n_frames": len(ix), "n_fast": len(hi), "n_slow": len(lo), "n_pairs": len(mine), "covariates": cov_names,
                     "smd_before": smd(hi, lo), "smd_after": smd(mh, ml) if mine else None,
                     "speed_fast_mean_matched": float(sp[mh].mean()) if mine else None, "speed_slow_mean_matched": float(sp[ml].mean()) if mine else None,
                     "mean_pair_distance": float(np.mean([p[2] for p in mine])) if mine else None}
        pairs += mine
    d = np.mean([A[h] - A[l] for h, l, _ in pairs], axis=0)                 # (NL, NS, 1024)
    dn = np.linalg.norm(d, axis=2, keepdims=True)
    dhat = d / dn
    proj = np.einsum("flsd,lsd->fls", A, dhat)
    sigma = proj.std(0).mean(1)                                             # (NL,)
    np.savez_compressed(OUT / "direction.npz", dhat=dhat.astype(np.float32), sigma=sigma, dnorm=dn[..., 0])
    sp_all = np.array([f["speed_next10"] for f in tr])
    info = {"n_train_frames": len(tr), "n_pairs": len(pairs), "balance": bal,
            "corr_recorded_speed_vs_model_proxy_train": float(np.corrcoef(sp_all, prox)[0, 1]),
            "diff_norm_over_sigma_per_layer": (dn[..., 0].mean(1) / sigma).tolist(), "sigma_per_layer": sigma.tolist(),
            "corr_projection_vs_recorded_speed_per_layer": [float(np.corrcoef(proj[:, l].mean(1), sp_all)[0, 1]) for l in range(NL)]}
    json.dump(info, open(OUT / "extract.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in info.items() if k != "balance"})[:600]); print(json.dumps(bal)[:900])


def vec(dirs, sigma, L, alpha, device):
    return {s: torch.tensor(alpha * sigma[L] * dirs[L, s], device=device) for s in range(NS)}


def select():
    S = json.load(open(OUT / "splits.json")); z = np.load(OUT / "direction.npz")
    rig = Rig(); dev = "cuda"
    val = S["validation"]
    base = [rig.run(f) for f in val]
    p0 = np.array([proxy(c) for c in base])
    sites = []
    for L in range(NL):
        for sn, steps in STEPSETS.items():
            res = {}
            for al in (4, -4):
                cs = [rig.run(f, mode="add", add={"layer": L, "steps": steps, "vec": vec(z["dhat"], z["sigma"], L, al, dev)}) for f in val]
                res[al] = {"proxy": [proxy(c) for c in cs], "san": [sanity(c, c0) for c, c0 in zip(cs, base)]}
            score = float(np.mean((np.array(res[4]["proxy"]) - np.array(res[-4]["proxy"])) / p0))
            sites.append({"layer": L, "steps": sn, "score": score, "sane": sane(res[4]["san"]) and sane(res[-4]["san"]),
                          "median_cos_plus": float(np.median([r["cos"] for r in res[4]["san"]])), "median_cos_minus": float(np.median([r["cos"] for r in res[-4]["san"]])),
                          "plus_pct": float(100 * np.mean(np.array(res[4]["proxy"]) / p0 - 1)), "minus_pct": float(100 * np.mean(np.array(res[-4]["proxy"]) / p0 - 1))})
        print("layer", L, [round(s["score"], 3) for s in sites[-3:]], [s["sane"] for s in sites[-3:]], flush=True)
    ok = [s for s in sites if s["sane"] and s["score"] > 0]
    out = {"n_validation_frames": len(val), "sites": sites, "chosen": None, "alpha_star": None, "sweep": None}
    if ok:
        ch = max(ok, key=lambda s: s["score"]); steps = STEPSETS[ch["steps"]]
        sweep = {}
        for mag in (1, 2, 4, 8, 16):
            r = {}
            for sg in (1, -1):
                cs = [rig.run(f, mode="add", add={"layer": ch["layer"], "steps": steps, "vec": vec(z["dhat"], z["sigma"], ch["layer"], sg * mag, dev)}) for f in val]
                san = [sanity(c, c0) for c, c0 in zip(cs, base)]
                r[sg] = {"pct": float(100 * np.mean(np.array([proxy(c) for c in cs]) / p0 - 1)), "sane": sane(san),
                         "median_cos": float(np.median([x["cos"] for x in san])), "grip": float(np.mean([x["grip"] for x in san])), "mode": float(np.mean([x["mode"] for x in san]))}
            sweep[mag] = {"plus": r[1], "minus": r[-1], "sane_both": r[1]["sane"] and r[-1]["sane"]}
        good = [m for m, v in sweep.items() if v["sane_both"]]
        out.update({"chosen": ch, "sweep": sweep, "alpha_star": max(good) if good else None})
    json.dump(out, open(OUT / "select.json", "w"), indent=1)
    print("chosen", out["chosen"], "alpha*", out["alpha_star"]); print(json.dumps(out["sweep"])[:1200])


def test():
    S = json.load(open(OUT / "splits.json")); z = np.load(OUT / "direction.npz"); sel = json.load(open(OUT / "select.json"))
    if (OUT / "test.json").exists():
        raise SystemExit("the test split has already been evaluated; it is evaluated once")
    if not sel["chosen"] or not sel["alpha_star"]:
        raise SystemExit("no admissible configuration; the test split is not touched")
    L, steps, a_star = sel["chosen"]["layer"], STEPSETS[sel["chosen"]["steps"]], sel["alpha_star"]
    rig = Rig(); dev = "cuda"
    rng = np.random.default_rng(7)
    R = rng.standard_normal((40, NL, NS, 1024)).astype(np.float32)
    R /= np.linalg.norm(R, axis=3, keepdims=True)
    fracs = [-1, -2 / 3, -1 / 3, 0, 1 / 3, 2 / 3, 1]
    rows = []
    for i, f in enumerate(S["test"]):
        c0 = rig.run(f)
        r = {"dataset": f["dataset"], "episode": f["episode"], "frame": f["frame"], "scales": {}, "random": []}
        for fr_ in fracs:
            c = c0 if fr_ == 0 else rig.run(f, mode="add", add={"layer": L, "steps": steps, "vec": vec(z["dhat"], z["sigma"], L, fr_ * a_star, dev)})
            r["scales"][f"{fr_:+.3f}"] = {"proxy": proxy(c), **sanity(c, c0)}
        for k in range(40):
            pr = [proxy(rig.run(f, mode="add", add={"layer": L, "steps": steps, "vec": vec(R[k], z["sigma"], L, sg * a_star, dev)})) for sg in (1, -1)]
            r["random"].append(pr)
        rows.append(r)
        if i % 10 == 9:
            print(i + 1, "frames", flush=True)
    json.dump({"layer": L, "steps": sel["chosen"]["steps"], "alpha_star": a_star, "fractions": fracs, "rows": rows}, open(OUT / "test.json", "w"))
    print("saved test")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True, choices=["extract", "select", "test"])
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    {"extract": extract, "select": select, "test": test}[ap.parse_args().stage]()
    print("wall", round(time.time() - t0), "s")
