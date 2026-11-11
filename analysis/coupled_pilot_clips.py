"""Video clips of pilot branches for the owner's review (plan_coupled_phase0.md §2: 10 clips of distinct failure types).

Selection is mechanical and seeded, made from labeler A's outcomes only: failure types are taken in a fixed order,
one branch per type per round, each round preferring a scene not used yet for that type, until n clips are chosen.
Each chosen branch is re-simulated from its stored pre-contact state with offscreen rendering; the replayed outcome is
labelled again and compared with the stored one (replay-fidelity column of the index).

Usage: MUJOCO_GL=egl python3 -m analysis.coupled_pilot_clips data/coupled/pilot --out results/coupled/pilot/clips --n 10
"""
import argparse, json, os, pathlib
import numpy as np

TYPES = ["trans_slip_drop", "rot_slip", "fragile_damage", "object_collision", "arm_collision", "placement_instability"]


def choose(rows_by_scene, n, seed):
    rng = np.random.default_rng(seed)
    pool = {t: [(sid, r) for sid, rows in rows_by_scene.items() for r in rows
                if r["A"]["outcome"] == t and r["A"]["onset_t"].get(t, 0.0) >= 0.0] for t in TYPES}   # in-branch failures only (visible in the clip)
    for t in TYPES:
        rng.shuffle(pool[t])
    picked, used = [], {t: set() for t in TYPES}
    while len(picked) < n and any(pool.values()):
        for t in TYPES:
            if len(picked) >= n or not pool[t]:
                continue
            j = next((i for i, (sid, _) in enumerate(pool[t]) if sid not in used[t]), 0)
            sid, r = pool[t].pop(j)
            used[t].add(sid)
            picked.append((t, sid, r))
    return picked


def render(root, sid, r, out, fps=25, size=(640, 480)):
    os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco, imageio
    from envs.coupled_carry.env import CoupledCarry
    from envs.coupled_carry import config as C, labels as LA
    sd = root / sid / f"r{r['repeat']}"
    meta = json.loads((sd / "summary.json").read_text())["meta"]
    env = CoupledCarry(meta["scene"])
    env.set_perturbation(**meta["perturbation"])
    env.reset()
    appz = np.load(sd / "rec" / f"app_k{r['k']}_w{r['tilt_idx']}.npz")
    gp = env.grasp_point_world(r["k"])                       # same target as in the sweep (object pose at reset)
    saved = env.save_state(); saved["state"] = appz["state"]  # stored pre-contact state of this (k, tilt) cell
    m, d = env.sim.model._model, env.sim.data._data
    renderer = mujoco.Renderer(m, size[1], size[0])
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.02, 0.0, 0.88]; cam.distance = 0.85; cam.azimuth = 35; cam.elevation = -22
    frames = []
    every = max(1, int(round(1.0 / fps / m.opt.timestep)))
    cnt = {"k": 0}

    def hook(e):
        cnt["k"] += 1
        if cnt["k"] % every == 0:
            renderer.update_scene(d, camera=cam); frames.append(renderer.render().copy())
    env.restore_state(saved)
    pm = gp; mat = env.grasp_mat(r["tilt_deg"])
    env.step_hook = hook
    rec = []
    env.grasp(r["F"], rec)
    pg = env.carry(r["traj"], r["s"], pm, mat, rec)
    env.release(pg, mat, rec)
    env.step_hook = None
    f_frag = [meta["scene"]["f_frag"][z] for z in env.zones]
    lab = LA.label(np.array(rec), appz["rec"].astype(float), env.SAMPLE_COLS, env.geom["grasps"][r["k"]]["pos"], env.goal_pos(), f_frag, C.LABELS, C.D_TOL)
    name = f"{r['A']['outcome']}__{sid}_k{r['k']}_w{r['tilt_idx']}_F{r['F_idx']}_t{r['traj_idx']}_s{r['s_idx']}"
    imageio.mimwrite(out / f"{name}.mp4", frames, fps=fps, codec="libx264", quality=7)
    return name, lab, meta


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("root"); ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=10); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    root, out = pathlib.Path(a.root), pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows_by_scene = {f.parent.parent.name: json.loads(f.read_text())["branches"] for f in sorted(root.glob("s*/r0/summary.json"))}
    picked = choose(rows_by_scene, a.n, a.seed)
    L = ["# Pilot clips", "", "Real-time playback, 25 fps. Fragile zones are red, obstacles green (neighbours) / brown (shelf) / grey (slot stops).", "",
         "| clip | stored outcome (A) | onset [s] | replayed outcome | object | action (k, tilt, traj, s, F) | key metrics |", "|---|---|---|---|---|---|---|"]
    for t, sid, r in picked:
        name, lab, meta = render(root, sid, r, out)
        mt = r["A"]["metrics"]
        L.append(f"| {name}.mp4 | {r['A']['outcome']} | {r['A']['onset_t'][t]:.2f} | {lab['outcome']} | {meta['scene']['object_id']} | "
                 f"{r['k']}, {r['tilt_deg']:g}°, {r['traj']}, {r['s']:g}, {r['F']:g} N | trans {mt['trans_max'] * 1000:.1f} mm, rot {mt['rot_max_deg']:.1f}°, "
                 f"frag peak {max(mt['frag_peak']) if mt['frag_peak'] else 0:.0f} N, obj–obs peak {mt['obj_obs_peak']:.0f} N |")
        print(L[-1], flush=True)
    (out / "index.md").write_text("\n".join(L) + "\n")
    print("wrote", out / "index.md")


if __name__ == "__main__":
    main()
