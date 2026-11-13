"""Evaluate the internal speed-controllability test (configs/speed_direction_test.yaml) from data/s0a/speed/."""
import json, pathlib
import numpy as np, yaml
from scipy.stats import spearmanr

ROOT = pathlib.Path(__file__).resolve().parents[2]
D = ROOT / "data/s0a/speed"
T = yaml.safe_load(open(ROOT / "configs/speed_direction_test.yaml"))


def boot(x, rng, n=10000):
    x = np.asarray(x, float)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def run():
    rng = np.random.default_rng(0)
    S = json.load(open(D / "splits.json")); ex = json.load(open(D / "extract.json")); sel = json.load(open(D / "select.json"))
    out = {"config": "configs/speed_direction_test.yaml (commit e9ec0e2)", "wording_if_pass": T["test"]["wording_if_pass"],
           "not_established_by_a_pass": T["test"]["not_established_by_a_pass"],
           "splits": {k: {"episodes": len({(f["dataset"], f["episode"]) for f in v}), "frames": len(v)} for k, v in S.items()},
           "extraction": ex, "selection": {"n_validation_frames": sel["n_validation_frames"], "chosen": sel["chosen"], "alpha_star": sel["alpha_star"], "sweep": sel["sweep"],
                                          "sites_meeting_sanity": int(sum(s["sane"] for s in sel["sites"])), "n_sites": len(sel["sites"]),
                                          "per_layer_all_steps": [{"layer": s["layer"], "score": s["score"], "sane": s["sane"], "plus_pct": s["plus_pct"], "minus_pct": s["minus_pct"],
                                                                   "median_cos_plus": s["median_cos_plus"], "median_cos_minus": s["median_cos_minus"]} for s in sel["sites"] if s["steps"] == "all"],
                                          "best_site_ignoring_sanity": max(sel["sites"], key=lambda s: s["score"])},
           "test": None}
    if not (D / "test.json").exists():
        out["status"] = "no admissible configuration on the validation split; the test split was not touched" if not sel["alpha_star"] else "test not run"
        out["pass"] = False if not sel["alpha_star"] else None
        return out
    t = json.load(open(D / "test.json"))
    fr = [f"{x:+.3f}" for x in t["fractions"]]
    units = {}
    for r in t["rows"]:
        units.setdefault((r["dataset"], r["episode"]), []).append(r)
    keys = sorted(units)
    P = np.array([[np.mean([r["scales"][f]["proxy"] for r in units[k]]) for f in fr] for k in keys])      # (units, 7)
    rho = np.array([spearmanr(t["fractions"], p).statistic for p in P])
    S_dir = float((P[:, -1] - P[:, 0]).mean())
    Rnd = np.array([[np.mean([r["random"][j][0] - r["random"][j][1] for r in units[k]]) for j in range(40)] for k in keys])   # (units, 40)
    S_r = np.abs(Rnd.mean(0))
    san = {}
    for lab, f in (("plus", fr[-1]), ("minus", fr[0])):
        rows = [r["scales"][f] for r in t["rows"]]
        san[lab] = {"median_cos": float(np.median([x["cos"] for x in rows])), "gripper_sign_agreement": float(np.mean([x["grip"] for x in rows])),
                    "control_mode_sign_agreement": float(np.mean([x["mode"] for x in rows])),
                    "rot_cmd_change_pct": float(100 * (np.mean([x["rot"] for x in rows]) / np.mean([r["scales"]["+0.000"]["rot"] for r in t["rows"]]) - 1)),
                    "ok": bool(np.median([x["cos"] for x in rows]) >= 0.8 and np.mean([x["grip"] for x in rows]) >= 0.95 and np.mean([x["mode"] for x in rows]) >= 0.95)}
    base = P[:, 3]
    crit = {"a_monotonic": bool((rho >= 0.9).mean() >= 0.8), "b_beyond_random": bool(S_dir > 0 and S_dir > np.percentile(S_r, 95)), "c_sanity": bool(san["plus"]["ok"] and san["minus"]["ok"])}
    byds = {}
    for name in sorted({k[0] for k in keys}):
        ix = [i for i, k in enumerate(keys) if k[0] == name]
        byds[name] = {"n_units": len(ix), "units_monotonic": int((rho[ix] >= 0.9).sum()), "plus_pct": float(100 * (P[ix, -1] / base[ix] - 1).mean()), "minus_pct": float(100 * (P[ix, 0] / base[ix] - 1).mean())}
    out["test"] = {"layer": t["layer"], "steps": t["steps"], "alpha_star": t["alpha_star"], "n_units": len(keys), "n_frames": len(t["rows"]), "n_passes": len(t["rows"]) * 87,
                   "fractions": t["fractions"], "proxy_mean_per_scale": P.mean(0).tolist(),
                   "pct_change_vs_unsteered_per_scale": [{"mean": float(100 * (P[:, j] / base - 1).mean()), "ci95": [100 * x for x in boot(P[:, j] / base - 1, rng)]} for j in range(7)],
                   "spearman_per_unit": rho.tolist(), "units_monotonic": int((rho >= 0.9).sum()), "share_monotonic": float((rho >= 0.9).mean()),
                   "S_direction": S_dir, "S_direction_pct_of_base": float(100 * S_dir / base.mean()), "S_direction_ci95": boot(P[:, -1] - P[:, 0], rng),
                   "random_abs_S_p95": float(np.percentile(S_r, 95)), "random_abs_S_max": float(S_r.max()), "random_abs_S_median": float(np.median(S_r)),
                   "ratio_S_over_random_p95": float(S_dir / np.percentile(S_r, 95)), "sanity": san, "by_dataset": byds, "sub_criteria": crit}
    out["pass"] = bool(all(crit.values()))
    out["status"] = "evaluated once on the test split"
    return out
