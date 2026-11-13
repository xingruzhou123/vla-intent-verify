"""Contact sanity, part 2: the same quantities restricted to the rows BEFORE the first-failure onset of each branch
(all rows for safe branches). Tells whether extreme contact events can have caused a label or only follow a failure.

Usage: python3 -m analysis.coupled_contact_preonset data/coupled/pilot_v2 --out results/coupled/pilot/contact_sanity_preonset.md
"""
import argparse, json, pathlib
from multiprocessing import Pool
import numpy as np

Q = ["pad_peak", "frag_peak", "obj_obs_peak", "arm_peak", "pen_obj_pad", "pen_obj_env", "pen_arm_env", "dv_max", "v_max", "w_max"]


def one(job):
    f, cols, rows = job
    out = []
    ci = cols.index
    for r in rows:
        rec = np.load(f / "rec" / f"k{r['k']}_w{r['tilt_idx']}_F{r['F_idx']}_t{r['traj_idx']}_s{r['s_idx']}.npz")["rec"].astype(float)
        t = rec[:, ci("t")] - rec[0, ci("t")]
        oc = r["A"]["outcome"]
        on = None if oc == "safe" else r["A"]["onset_t"][oc]
        a = rec if on is None else rec[t < on - 1e-9]
        if on is not None and oc == "placement_instability":
            a = rec
        if len(a) < 2:
            out.append({"key": [r["scene_id"], r["k"], r["tilt_idx"], r["F_idx"], r["traj_idx"], r["s_idx"]], "outcome": oc, "empty": True}); continue
        g = lambda n: a[:, ci(n)]
        v = a[:, [ci("obj_vx"), ci("obj_vy"), ci("obj_vz")]]
        w = a[:, [ci("obj_wx"), ci("obj_wy"), ci("obj_wz")]]
        ph = g("phase")
        held = (ph >= 3) & (ph <= 6)
        out.append({"key": [r["scene_id"], r["k"], r["tilt_idx"], r["F_idx"], r["traj_idx"], r["s_idx"]], "outcome": oc, "empty": False, "F": r["F"],
                    "pad_peak": float(max(g("f_left").max(), g("f_right").max())), "pad_peak_held": float(max(g("f_left")[held].max(), g("f_right")[held].max())) if held.any() else 0.0,
                    "frag_peak": float(max(g("f_frag0").max(), g("f_frag1").max())), "obj_obs_peak": float(g("f_obj_obs").max()),
                    "arm_peak": float(max(g("f_arm_obs").max(), g("f_arm_table").max())),
                    "pen_obj_pad": float(g("pen_obj_pad").max()), "pen_obj_env": float(g("pen_obj_env").max()), "pen_arm_env": float(g("pen_arm_env").max()),
                    "dv_max": float(np.linalg.norm(np.diff(v, axis=0), axis=1).max()), "v_max": float(np.linalg.norm(v, axis=1).max()),
                    "w_max": float(np.linalg.norm(w, axis=1).max())})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("root"); ap.add_argument("--out", required=True); ap.add_argument("--parallel", type=int, default=12)
    a = ap.parse_args(argv)
    jobs = []
    for f in sorted(pathlib.Path(a.root).glob("s*/r0/summary.json")):
        j = json.loads(f.read_text())
        jobs.append((f.parent, j["meta"]["sample_cols"], j["branches"]))
    with Pool(a.parallel) as p:
        res = [x for o in p.map(one, jobs) for x in o]
    pathlib.Path(a.out).with_suffix(".json").write_text(json.dumps(res))
    ok = [r for r in res if not r["empty"]]
    L = [f"# Contact sanity before the first failure — {a.root}", "",
         f"{len(res)} branches; {len(res) - len(ok)} have no row before the onset (approach-time arm collisions) and are left out.",
         "For each branch only the rows before its first-failure onset are used (all rows for safe and placement-instability branches).", ""]
    groups = [("safe", [r for r in ok if r["outcome"] == "safe"])] + [(o, [r for r in ok if r["outcome"] == o]) for o in
              ("trans_slip_drop", "rot_slip", "fragile_damage", "object_collision", "arm_collision", "placement_instability")]
    units = {"pad_peak": "N", "frag_peak": "N", "obj_obs_peak": "N", "arm_peak": "N", "pen_obj_pad": "mm", "pen_obj_env": "mm", "pen_arm_env": "mm", "dv_max": "m/s", "v_max": "m/s", "w_max": "rad/s"}
    for name, rs in groups:
        if not rs:
            continue
        L += [f"## {name} ({len(rs)} branches)", "", "| quantity | median | p99 | max |", "|---|---|---|---|"]
        for q in Q:
            sc = 1000 if units[q] == "mm" else 1
            v = np.array([r[q] for r in rs]) * sc
            L.append(f"| {q} [{units[q]}] | {np.median(v):.3f} | {np.percentile(v, 99):.3f} | {v.max():.3f} |")
        v = np.array([r["pad_peak_held"] / r["F"] for r in rs])
        L += [f"| pad peak during the carry / commanded F | {np.median(v):.2f} | {np.percentile(v, 99):.2f} | {v.max():.2f} |", ""]
    thr = {"pad_peak": 300, "frag_peak": 300, "obj_obs_peak": 300, "arm_peak": 300, "pen_obj_pad": 0.005, "pen_obj_env": 0.005, "dv_max": 0.5, "v_max": 2.0, "w_max": 30.0}
    L += ["## Branches with an extreme value before the onset", "", "| condition | all | safe | " + " | ".join(g for g, _ in groups[1:]) + " |", "|---|---|---|" + "---|" * len(groups[1:])]
    for q, t in thr.items():
        L.append(f"| {q} > {t:g} | {sum(r[q] > t for r in ok)} | " + " | ".join(str(sum(r[q] > t for r in rs)) for _, rs in groups) + " |")
    pathlib.Path(a.out).write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
