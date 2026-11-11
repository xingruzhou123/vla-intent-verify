"""Realized motion profiles for the analytic evaluators (plan_coupled_phase0.md §3b, owner requirement 2026-11-11).

Joint-analytic and Sep-strong must predict from what the controller actually does, not from the commanded path. One
profile is recorded per (trajectory, s, wrist tilt) by executing it once with a fixed REFERENCE PAYLOAD that carries no
information about any scene's hidden properties: the tool geometry at scale 1, mass 0.5 kg, friction 1.0, centre of
mass at the grasp point, grasped at the middle grasp point with the highest force level, nominal pick and goal
positions, no obstacles. The profiles are stored in calibration/profiles_v1.npz and frozen with config.py (sha256 in
calibration/profiles_v1.json and in config.CALIBRATION_SHA256; content hash over the arrays).

Stored per profile, sampled at 100 Hz from the lift start to the end of the settle phase:
  t [s from lift start], phase, realized gripper-site position relative to its lift-start position (3), velocity (3),
  acceleration (3; finite difference of the recorded velocity, 50 ms moving average as in Phase 1), orientation
  quaternion wxyz (4), angular velocity (3) and angular acceleration (3) in the world frame, and the COMMANDED
  pad-midpoint position relative to its lift-start value (3) and commanded orientation (4), held between 20 Hz commands.

Usage: MUJOCO_GL=egl python3 -m envs.coupled_carry.calibrate
"""
import hashlib, json, pathlib
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.spatial.transform import Rotation as Rot
from . import config as C

OUT = pathlib.Path(__file__).parent / "calibration"
REF = {"family": "tool", "scale": 1.0, "mass": 0.5, "mu": 1.0, "k": 2, "pick_xy": [0.0, -0.15], "goal_xy": [0.0, 0.16]}
COLS = (["t", "phase"] + [f"p_{c}" for c in "xyz"] + [f"v_{c}" for c in "xyz"] + [f"a_{c}" for c in "xyz"]
        + [f"q_{c}" for c in "wxyz"] + [f"w_{c}" for c in "xyz"] + [f"alpha_{c}" for c in "xyz"]
        + [f"pcmd_{c}" for c in "xyz"] + [f"qcmd_{c}" for c in "wxyz"])


def content_sha(arrays):
    """sha256 over the profile arrays in key order (independent of zip metadata)."""
    h = hashlib.sha256()
    for k in sorted(arrays):
        h.update(k.encode()); h.update(np.ascontiguousarray(arrays[k], dtype=np.float32).tobytes())
    return h.hexdigest()


def load_profiles(verify=True):
    """Frozen profiles as {key: array}; checks the content hash against config.CALIBRATION_SHA256."""
    z = np.load(OUT / "profiles_v1.npz")
    arrays = {k: z[k] for k in z.files}
    if verify:
        assert content_sha(arrays) == C.CALIBRATION_SHA256, "calibration profiles do not match the frozen config"
    return arrays


def reference_scene():
    from . import families
    g = families.build(REF["family"], REF["scale"])
    lo, hi = g["com_span"]
    gx = g["grasps"][REF["k"]]["pos"][0] - g["ref_x_in_body"]                 # grasp x in builder coordinates
    com_frac = (gx - 0.5 * (lo + hi)) / (0.5 * (hi - lo))                     # COM exactly at the grasp point
    return {"scene_id": "s999", "object_id": "reference_payload", "family": REF["family"], "scale": REF["scale"],
            "bins": {}, "hidden": {"mass": REF["mass"], "mu": REF["mu"], "com_frac": float(com_frac)},
            "f_frag": dict(C.F_FRAG[REF["family"]]), "pick_xy": REF["pick_xy"], "goal_xy": REF["goal_xy"], "obstacles": []}


def profile(rec, cols, cmd, smooth=0.05, rate=100.0):
    ci = cols.index
    ph = rec[:, ci("phase")]
    sel = np.where((ph >= 3) & (ph <= 6))[0]
    a = rec[sel]
    t = a[:, ci("t")]
    dt = float(np.median(np.diff(t)))
    p = a[:, [ci("eef_x"), ci("eef_y"), ci("eef_z")]]
    v = a[:, [ci("eef_vx"), ci("eef_vy"), ci("eef_vz")]]
    k = max(1, int(round(smooth / dt)))
    acc = uniform_filter1d(np.gradient(v, dt, axis=0), size=k, axis=0, mode="nearest")
    q = a[:, [ci("eef_qw"), ci("eef_qx"), ci("eef_qy"), ci("eef_qz")]]
    R = Rot.from_quat(q[:, [1, 2, 3, 0]])
    w = np.zeros_like(p)
    w[1:] = (R[1:] * R[:-1].inv()).as_rotvec() / dt                           # world-frame angular velocity
    w = uniform_filter1d(w, size=k, axis=0, mode="nearest")
    alpha = uniform_filter1d(np.gradient(w, dt, axis=0), size=k, axis=0, mode="nearest")
    cmd = np.asarray(cmd)
    j = np.clip(np.searchsorted(cmd[:, 0], t, side="right") - 1, 0, len(cmd) - 1)
    j0 = np.clip(np.searchsorted(cmd[:, 0], t[0], side="right") - 1, 0, len(cmd) - 1)
    full = np.column_stack([t - t[0], a[:, ci("phase")], p - p[0], v, acc, q, w, alpha, cmd[j, 1:4] - cmd[j0, 1:4], cmd[j, 4:8]])
    step = max(1, int(round(1.0 / (rate * dt))))
    return full[::step].astype(np.float32)


def main():
    import itertools
    from .env import CoupledCarry
    scene = reference_scene()
    env = CoupledCarry(scene)
    cols = env.SAMPLE_COLS
    arrays, summary = {}, []
    for ti, tilt in enumerate(C.WRIST_TILT_DEG):
        env.reset()
        gp, mat = env.approach(REF["k"], tilt)
        saved = env.save_state()
        for (tj, traj), (si, s) in itertools.product(enumerate(C.TRAJECTORIES), enumerate(C.S_LEVELS)):
            env.restore_state(saved)
            rec = []
            env.grasp(max(C.F_LEVELS), rec)
            env.cmd_log = []
            pg = env.carry(traj, s, gp, mat, rec)
            cmd, env.cmd_log = env.cmd_log, None
            env.release(pg, mat, rec)
            rec = np.array(rec)
            pr = profile(rec, cols, cmd)
            key = f"t{tj}_s{si}_w{ti}"
            arrays[key] = pr
            c = COLS.index
            perr = np.linalg.norm(pr[:, c("p_x"):c("p_z") + 1] - pr[:, c("pcmd_x"):c("pcmd_z") + 1], axis=1)
            qa, qb = pr[:, c("q_w"):c("q_z") + 1], pr[:, c("qcmd_w"):c("qcmd_z") + 1]
            oerr = np.degrees(2 * np.arccos(np.clip(np.abs(np.sum(qa * qb, axis=1)), 0, 1)))
            from . import labels as LA
            lab = LA.label(rec, rec[:1], cols, env.geom["grasps"][REF["k"]]["pos"], env.goal_pos(), [1e9] * len(env.zones), C.LABELS, C.D_TOL)
            summary.append({"key": key, "traj": traj, "s": s, "tilt_deg": tilt, "T": float(pr[-1, 0]),
                            "a_peak": float(np.linalg.norm(pr[:, c("a_x"):c("a_z") + 1], axis=1).max()),
                            "a_vert_peak": float(np.abs(pr[:, c("a_z")]).max()),
                            "alpha_peak": float(np.linalg.norm(pr[:, c("alpha_x"):c("alpha_z") + 1], axis=1).max()),
                            "track_pos_err_max_mm": float(perr.max() * 1000), "track_ori_err_max_deg": float(oerr.max()),
                            "reference_outcome": lab["outcome"], "reference_rot_max_deg": lab["metrics"]["rot_max_deg"],
                            "reference_trans_max_mm": lab["metrics"]["trans_max"] * 1000})
            print(summary[-1], flush=True)
    OUT.mkdir(exist_ok=True)
    f = OUT / "profiles_v1.npz"
    np.savez_compressed(f, **arrays)
    sha = content_sha(arrays)
    (OUT / "profiles_v1.json").write_text(json.dumps({"sha256": sha, "columns": COLS, "reference": REF, "reference_hidden": scene["hidden"],
                                                      "grid": {"traj": list(C.TRAJECTORIES), "s": list(C.S_LEVELS), "tilt_deg": list(C.WRIST_TILT_DEG)},
                                                      "key_format": "t{traj_idx}_s{s_idx}_w{tilt_idx}",
                                                      "traj_lib": env.config_dict()["traj"], "osc_kp": env.cfg.osc_kp, "profiles": summary}, indent=1))
    print("wrote", f, f.stat().st_size, "bytes; content sha256", sha)


if __name__ == "__main__":
    main()
