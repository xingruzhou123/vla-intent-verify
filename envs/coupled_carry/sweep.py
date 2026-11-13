"""Same-state branching sweep over the joint action grid for one or more scenes (plan_coupled_phase0.md §1–§2).

Per scene: 15 approaches (grasp point k × wrist tilt), each ending at a saved pre-contact branch state; from each,
48 branches (F × trajectory × s) are run after restoring that state. Every branch is labelled by implementation A and
by implementation B on the same record. 5 × 3 × 4 × 3 × 4 = 720 branches per scene.

Usage:
  MUJOCO_GL=egl python3 -m envs.coupled_carry.sweep --scenes data/coupled/dev_scenes.json --out data/coupled/dev --dev --parallel 8
Pilot and full runs (no --dev) require config.FROZEN = True and scenes generated with the frozen seed.
"""
import argparse, json, pathlib, time, itertools
from multiprocessing import Pool
import numpy as np
from . import config as C
from . import labels as LA
from . import diag as DG

PERT = {"pose_sd": 0.002, "yaw_sd": float(np.deg2rad(2.0)), "mu_sd": 0.03}     # repeat perturbations, as Phase 1


def perturbation(scene_id, r):
    if r == 0:
        return {"dxy": [0.0, 0.0], "dyaw": 0.0, "mu_scale": 1.0}
    rng = np.random.default_rng([int(scene_id[1:]), r, 7])
    return {"dxy": rng.normal(0, PERT["pose_sd"], 2).tolist(), "dyaw": float(rng.normal(0, PERT["yaw_sd"])),
            "mu_scale": float(1 + rng.normal(0, PERT["mu_sd"]))}


def run_scene(job):
    from .env import CoupledCarry                       # import here: one MuJoCo context per worker
    scene, out_root, repeat, save_rec, grid = job
    from . import labels_b as LB
    from .calibrate import load_profiles
    from .realized import scene_motion
    profiles = load_profiles()
    goal_delta = np.array(scene["goal_xy"]) - np.array(scene["pick_xy"])
    scaled = {f: DG.scaled_thresholds(f) for f in (0.8, 1.2)}
    out = pathlib.Path(out_root) / scene["scene_id"] / f"r{repeat}"
    (out / "rec").mkdir(parents=True, exist_ok=True)
    env = CoupledCarry(scene)
    pert = perturbation(scene["scene_id"], repeat)
    env.set_perturbation(**pert)
    cols = env.SAMPLE_COLS
    f_frag = [scene["f_frag"][z] for z in env.zones]
    rows, t_scene = [], time.perf_counter()
    for k, (ti, tilt) in itertools.product(grid["k"], enumerate(grid["tilt"])):
        env.reset()
        app = []
        t0 = time.perf_counter()
        gp, mat = env.approach(k, tilt, app)
        app = np.array(app)
        wall_app = time.perf_counter() - t0
        saved = env.save_state()
        g_local = env.geom["grasps"][k]["pos"]
        if save_rec:
            np.savez_compressed(out / "rec" / f"app_k{k}_w{ti}.npz", rec=app.astype(np.float32), state=saved["state"])
        for (fi, F), (tj, traj), (si, s) in itertools.product(enumerate(grid["F"]), enumerate(grid["traj"]), enumerate(grid["s"])):
            env.restore_state(saved)
            rec = []
            t0 = time.perf_counter()
            gs = env.grasp(F, rec)
            pg = env.carry(traj, s, gp, mat, rec)
            env.release(pg, mat, rec)
            wall = time.perf_counter() - t0
            arr = np.array(rec)
            a = LA.label(arr, app, cols, g_local, env.goal_pos(), f_frag, C.LABELS, C.D_TOL)
            b = LB.label(arr, app, cols, g_local, env.goal_pos(), f_frag, C.LABELS, C.D_TOL)
            if save_rec:
                np.savez_compressed(out / "rec" / f"k{k}_w{ti}_F{fi}_t{tj}_s{si}.npz", rec=arr.astype(np.float32))
            sc = {}
            for f, (Lf, df) in scaled.items():
                x = LA.label(arr, app, cols, g_local, env.goal_pos(), f_frag, Lf, df)
                sc[f"x{f:g}"] = {"outcome": x["outcome"], "flags": x["flags"]}
            dg = {"scaled": sc, "frag_split": DG.frag_split(arr, cols, f_frag), "contact": DG.contact_stats(arr, cols),
                  "deviation": DG.path_deviation(arr, cols, scene_motion(profiles[f"t{tj}_s{si}_w{ti}"], goal_delta))}
            rows.append({"scene_id": scene["scene_id"], "repeat": repeat, "k": k, "tilt_idx": ti, "tilt_deg": tilt, "F_idx": fi, "F": F,
                         "traj_idx": tj, "traj": traj, "s_idx": si, "s": s, "wall_s": wall, "wall_approach_s": wall_app,
                         "sim_s": float(arr[-1, 0] - arr[0, 0]), "ss_f_left": gs["ss_f_left"], "ss_f_right": gs["ss_f_right"],
                         "T_carry": env.T_carry_nominal(traj) * s, "A": a, "B": b, "diag": dg})
    meta = {"scene": scene, "repeat": repeat, "perturbation": pert, "grid": grid, "config_version": C.CONFIG_VERSION, "frozen": C.FROZEN,
            "labels": C.LABELS, "d_tol": C.D_TOL, "zones": env.zones, "config": env.config_dict(), "sample_cols": cols,
            "geom": env.geom, "inertial": {"mass": env._inertial[0], "com": env._inertial[1].tolist(), "payload_pos": env._inertial[3].tolist()},
            "solver": {"timestep": float(env.sim.model.opt.timestep)}, "wall_scene_s": time.perf_counter() - t_scene}
    (out / "summary.json").write_text(json.dumps({"meta": meta, "branches": rows}, default=float))
    return scene["scene_id"], repeat, len(rows), meta["wall_scene_s"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ids", nargs="*", default=None)
    ap.add_argument("--repeats", type=int, nargs="*", default=[0])
    ap.add_argument("--parallel", type=int, default=1)
    ap.add_argument("--no_rec", action="store_true", help="do not store the per-branch records")
    ap.add_argument("--dev", action="store_true")
    a = ap.parse_args(argv)
    sf = json.loads(pathlib.Path(a.scenes).read_text())
    if not a.dev:
        assert C.FROZEN and sf["frozen"] and not sf["dev"] and sf["seed"] == C.GENERATOR_SEED, \
            "pilot / full runs need the frozen config and frozen-seed scenes; use --dev for development scenes"
    else:
        assert sf["dev"], "--dev runs only on development scenes"
    grid = {"k": list(range(C.GRASP_K)), "tilt": list(C.WRIST_TILT_DEG), "traj": list(C.TRAJECTORIES), "s": list(C.S_LEVELS), "F": list(C.F_LEVELS)}
    scenes = [s for s in sf["scenes"] if a.ids is None or s["scene_id"] in a.ids]
    jobs = [(s, a.out, r, not a.no_rec, grid) for s in scenes for r in a.repeats]
    t0 = time.perf_counter()
    with Pool(a.parallel) as pool:
        for sid, r, n, w in pool.imap_unordered(run_scene, jobs):
            print(f"{sid} r{r}: {n} branches in {w:.0f} s ({w / n:.2f} s/branch incl. approaches)", flush=True)
    print(f"total wall {time.perf_counter() - t0:.0f} s for {len(jobs)} scene runs")


if __name__ == "__main__":
    main()
