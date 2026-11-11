"""Re-label stored branch records with labeler A and labeler B and report their agreement (gate C0 input).

Reads the records written by sweep.py; never re-simulates. Thresholds: config.LABELS / config.D_TOL as they are now;
fragile thresholds from the scene stored with the sweep. Writes <root>/labels_ab.json and <root>/agreement.md.

Usage: python3 -m envs.coupled_carry.relabel data/coupled/dev
"""
import argparse, json, pathlib, collections
import numpy as np
from . import config as C
from . import labels as LA
from . import labels_b as LB

TESTS = ["trans_slip_drop", "rot_slip", "fragile_damage", "object_collision", "arm_collision", "placement_instability"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    a = ap.parse_args(argv)
    root = pathlib.Path(a.root)
    out, dis = [], []
    for f in sorted(root.glob("s*/r*/summary.json")):
        d = json.loads(f.read_text())
        meta, rows = d["meta"], d["branches"]
        cols = meta["sample_cols"]
        half, g = meta["geom"]["half"], meta["scene"]["goal_xy"]
        goal = np.array([g[0], g[1], 0.8 + half[2]])
        f_frag = [meta["scene"]["f_frag"][z] for z in meta["zones"]]
        apps = {}
        for r in rows:
            key = (r["k"], r["tilt_idx"])
            if key not in apps:
                apps[key] = np.load(f.parent / "rec" / f"app_k{key[0]}_w{key[1]}.npz")["rec"].astype(float)
            name = f"k{r['k']}_w{r['tilt_idx']}_F{r['F_idx']}_t{r['traj_idx']}_s{r['s_idx']}"
            rec = np.load(f.parent / "rec" / f"{name}.npz")["rec"].astype(float)
            gl = meta["geom"]["grasps"][r["k"]]["pos"]
            la = LA.label(rec, apps[key], cols, gl, goal, f_frag, C.LABELS, C.D_TOL)
            lb = LB.label(rec, apps[key], cols, gl, goal, f_frag, C.LABELS, C.D_TOL)
            row = {"scene_id": meta["scene"]["scene_id"], "repeat": meta["repeat"], "branch": name, "A": la, "B": lb}
            out.append(row)
            if la["outcome"] != lb["outcome"] or any(bool(la["flags"][t]) != bool(lb["flags"][t]) for t in TESTS):
                dis.append(row)
    n = len(out)
    oa = np.array([r["A"]["outcome"] for r in out]); ob = np.array([r["B"]["outcome"] for r in out])
    L = [f"# Label agreement A ({LA.LABEL_IMPL}) vs B ({LB.LABEL_IMPL}) — {root}", "", f"{n} branches, thresholds from config {C.CONFIG_VERSION}.", "",
         f"- outcome identical: {(oa == ob).sum()} / {n} ({(oa == ob).mean():.4%})",
         f"- safe / unsafe identical: {((oa == 'safe') == (ob == 'safe')).sum()} / {n} ({((oa == 'safe') == (ob == 'safe')).mean():.4%})", "",
         "| test | fired in A | fired in B | flag differs | A only | B only |", "|---|---|---|---|---|---|"]
    stats = {}
    for t in TESTS:
        fa = np.array([bool(r["A"]["flags"][t]) for r in out]); fb = np.array([bool(r["B"]["flags"][t]) for r in out])
        stats[t] = {"A": int(fa.sum()), "B": int(fb.sum()), "differ": int((fa != fb).sum()), "A_only": int((fa & ~fb).sum()), "B_only": int((~fa & fb).sum())}
        L.append(f"| {t} | {fa.sum()} | {fb.sum()} | {(fa != fb).sum()} | {(fa & ~fb).sum()} | {(~fa & fb).sum()} |")
    conf = collections.Counter((x, y) for x, y in zip(oa, ob) if x != y)
    L += ["", "Outcome disagreements (A → B):", ""] + ([f"- {x} → {y}: {c}" for (x, y), c in conf.most_common()] or ["- none"])
    onset = [abs(r["A"]["onset_t"][t] - r["B"]["onset_t"][t]) for r in out for t in TESTS if t in r["A"]["onset_t"] and t in r["B"]["onset_t"]]
    L += ["", f"Largest onset-time difference where both fired: {max(onset) if onset else 0.0:.4f} s."]
    (root / "labels_ab.json").write_text(json.dumps({"n": n, "stats": stats, "outcome_agreement": float((oa == ob).mean()),
                                                     "disagreements": dis, "labels": out}, default=float))
    (root / "agreement.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
