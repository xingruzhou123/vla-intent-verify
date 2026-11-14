"""Figures for the Phase 0-C gate report, from <out>/summary.json and the scene file.
Usage: python3 -m analysis.coupled_gates_figures --scenes data/coupled/full_scenes.json --out results/coupled/full
"""
import argparse, json, pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1a1a19", "#6b6a64", "#e4e3dd"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "figure.facecolor": "white"})
NAMES = {"safe": "Safe", "rot_slip": "Rotational slip", "arm_collision": "Arm collision", "fragile_damage": "Fragile-zone damage",
         "object_collision": "Held-object collision", "trans_slip_drop": "Translational slip / drop", "placement_instability": "Placement instability"}


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--scenes", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = pathlib.Path(a.out)
    S = json.loads((out / "summary.json").read_text())
    scenes = {s["scene_id"]: s for s in json.loads(pathlib.Path(a.scenes).read_text())["scenes"]}
    P = S["policies"]; v = S["gates"]["C3"]["variant"]
    rows = [("Oracle (simulator)", "oracle"), ("Coarse-information upper bound", "coarse_upper_bound"),
            ("Joint-analytic, oracle info", "joint|oracle|cal"), ("Joint-analytic, oracle info, commanded paths", "joint|oracle|cmd"),
            (f"Joint-analytic, coarse + probe ({v})", f"joint|probe_{v}|cal"), ("Joint-analytic, coarse (a)", "joint|coarse_a|cal"),
            ("Sep-strong, oracle info", "strong|oracle|cal"), (f"Sep-strong, coarse + probe (a)", "strong|probe_a|cal"), ("Sep-naive, oracle info", "naive|oracle|cmd")]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    y = np.arange(len(rows))[::-1]
    for yi, (lab, k) in zip(y, rows):
        p = P[k]
        ax.plot(p["test_ci"], [yi, yi], color=BLUE, lw=2, solid_capstyle="round", alpha=0.45)
        ax.plot(p["test_safe"], yi, "o", color=BLUE, ms=8)
        ax.text(1.03, yi, f"{p['test_safe']:.2f}", va="center", color=INK)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows]); ax.set_xlim(0, 1.0); ax.set_xlabel(f"Safe success on the {S['n_test']} test scenes (95 % bootstrap interval)")
    ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)
    ax.set_title("Safe success of each policy on held-out scenes", loc="left", color=INK)
    fig.tight_layout(); fig.savefig(out / "policies_test_safe.png", dpi=160); plt.close(fig)

    oc = S["overview"]["outcomes"]; tot = sum(oc.values())
    order = sorted(oc, key=lambda k: -oc[k])
    fig, ax = plt.subplots(figsize=(7, 3.2))
    y = np.arange(len(order))[::-1]
    ax.barh(y, [oc[k] / tot for k in order], color=BLUE, height=0.6)
    for yi, k in zip(y, order):
        ax.text(oc[k] / tot + 0.005, yi, f"{oc[k] / tot:.1%}", va="center", color=INK)
    ax.set_yticks(y); ax.set_yticklabels([NAMES[k] for k in order]); ax.set_xlabel(f"Share of the {tot} branches (first failure)")
    ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)
    ax.set_title("Outcome of every grid action, all scenes", loc="left", color=INK)
    fig.tight_layout(); fig.savefig(out / "outcome_shares.png", dpi=160); plt.close(fig)

    ns = S["overview"]["n_safe_per_scene"]
    ids = sorted(ns, key=lambda s: -ns[s])
    fig, ax = plt.subplots(figsize=(9, 3.4))
    for split, col in (("train", BLUE), ("test", ORANGE)):
        xs = [i for i, s in enumerate(ids) if scenes[s]["split"] == split]
        ax.bar(xs, [ns[ids[i]] for i in xs], color=col, width=0.75, label=f"{split} scenes")
    ax.set_xticks([]); ax.set_xlabel("Scenes, sorted"); ax.set_ylabel("Safe actions (of 720)")
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True); ax.legend(frameon=False)
    ax.set_title("Number of safe grid actions per scene", loc="left", color=INK)
    fig.tight_layout(); fig.savefig(out / "safe_actions_per_scene.png", dpi=160); plt.close(fig)
    print("wrote 3 figures to", out)


if __name__ == "__main__":
    main()
