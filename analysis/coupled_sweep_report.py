"""Summary of a CoupledCarry sweep directory (plan_coupled_phase0.md §2): timing, projected wall time, label agreement
A vs B, distribution of outcomes, safe-action counts per scene. Reads only the summary.json files written by
envs/coupled_carry/sweep.py; writes report.md and report.json next to them. Nothing here selects or filters scenes.

Usage: python3 -m analysis.coupled_sweep_report data/coupled/dev [--full_scenes 60 --repeat_fraction 0.2 --repeats 3 --parallel 12]
"""
import argparse, json, pathlib, collections
import numpy as np

OUTCOMES = ["safe", "trans_slip_drop", "rot_slip", "fragile_damage", "object_collision", "arm_collision", "placement_instability"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--full_scenes", type=int, default=60)
    ap.add_argument("--repeat_fraction", type=float, default=0.2)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--parallel", type=int, default=12)
    ap.add_argument("--out", default=None, help="directory for report.md / report.json (default: the sweep directory)")
    a = ap.parse_args(argv)
    root = pathlib.Path(a.root)
    out = pathlib.Path(a.out) if a.out else root
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(root.glob("s*/r*/summary.json"))
    assert files, f"no summaries under {root}"
    per_scene, rows_all, walls = [], [], []
    for f in files:
        d = json.loads(f.read_text())
        rows, meta = d["branches"], d["meta"]
        rows_all += rows
        walls.append(meta["wall_scene_s"])
        A = [r["A"]["outcome"] for r in rows]
        per_scene.append({"scene_id": meta["scene"]["scene_id"], "repeat": meta["repeat"], "object_id": meta["scene"]["object_id"],
                          "hidden": meta["scene"]["hidden"], "n": len(rows), "n_safe_A": sum(o == "safe" for o in A),
                          "outcomes_A": dict(collections.Counter(A)), "wall_s": meta["wall_scene_s"],
                          "frozen": meta["frozen"], "config_version": meta["config_version"]})
    n = len(rows_all)
    A = np.array([r["A"]["outcome"] for r in rows_all]); B = np.array([r["B"]["outcome"] for r in rows_all])
    agree_outcome = float((A == B).mean())
    agree_safe = float(((A == "safe") == (B == "safe")).mean())
    flag_names = list(rows_all[0]["A"]["flags"])
    agree_flags = {k: float(np.mean([r["A"]["flags"][k] == r["B"]["flags"][k] for r in rows_all])) for k in flag_names}
    dist = {o: int((A == o).sum()) for o in OUTCOMES}
    any_flag = {k: int(sum(r["A"]["flags"][k] for r in rows_all)) for k in flag_names}
    sec_branch = float(sum(walls) / n)
    runs_full = a.full_scenes * (1 + a.repeat_fraction * (a.repeats - 1))
    cpu_h = runs_full * 720 * sec_branch / 3600
    rep = {"n_scene_runs": len(files), "n_branches": n, "sec_per_branch_incl_approach": sec_branch,
           "sec_per_branch_only": float(np.mean([r["wall_s"] for r in rows_all])),
           "projected_full_cpu_hours": cpu_h, "projected_full_wall_hours": cpu_h / a.parallel, "projection": {k: v for k, v in vars(a).items() if k != "out"},
           "agreement_outcome": agree_outcome, "agreement_safe": agree_safe, "agreement_flags": agree_flags,
           "n_disagree": int((A != B).sum()), "outcome_distribution_A": dist, "flag_counts_A": any_flag, "per_scene": per_scene,
           "frozen": all(p["frozen"] for p in per_scene)}
    (out / "report.json").write_text(json.dumps(rep, indent=1))
    L = [f"# Sweep report — {root}", "",
         f"Config: {per_scene[0]['config_version']} (frozen: {rep['frozen']}). {len(files)} scene runs, {n} branches.", "",
         "## Timing", "",
         f"- {sec_branch:.2f} s per branch including approaches ({rep['sec_per_branch_only']:.2f} s for the branch alone), single process.",
         f"- Projected full run ({a.full_scenes} scenes, {a.repeats} repeats on {a.repeat_fraction:.0%}): {cpu_h:.1f} CPU-hours, "
         f"{cpu_h / a.parallel:.1f} h wall with {a.parallel} processes.", "",
         "## Label agreement A vs B", "",
         f"- outcome (7 classes): {agree_outcome:.4%} ({rep['n_disagree']} of {n} differ)", f"- safe / unsafe: {agree_safe:.4%}"]
    L += [f"- flag {k}: {v:.4%}" for k, v in agree_flags.items()]
    L += ["", "## Outcomes (labeler A; outcome = earliest failure)", "", "| outcome | branches | share |", "|---|---|---|"]
    L += [f"| {o} | {c} | {c / n:.1%} |" for o, c in dist.items()]
    L += ["", "Branches on which each test fired at all (not exclusive):", "", "| test | branches | share |", "|---|---|---|"]
    L += [f"| {k} | {c} | {c / n:.1%} |" for k, c in any_flag.items()]
    L += ["", "## Per scene", "", "| scene | object | m [kg] | μ | com | safe actions / 720 | most common failure |", "|---|---|---|---|---|---|---|"]
    for p in per_scene:
        fails = {k: v for k, v in p["outcomes_A"].items() if k != "safe"}
        top = max(fails, key=fails.get) if fails else ""
        h = p["hidden"]
        L.append(f"| {p['scene_id']} r{p['repeat']} | {p['object_id']} | {h['mass']} | {h['mu']} | {h['com_frac']} | {p['n_safe_A']} | {top} |")
    (out / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
