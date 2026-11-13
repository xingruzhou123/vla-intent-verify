"""Realized motion of a scene's carry, predicted from the frozen reference-payload profiles (plan §3b "C2 tracking").

A profile was recorded for the nominal pick → goal displacement REF_DELTA. The commanded path of every library
trajectory is linear in the pick → goal displacement Δ: cmd_scene(t) = cmd_ref(t) + λ(t)·(Δ − Δ_ref), with λ(t) the
commanded progress along y of the reference. Treating the tracking controller as linear, the realized motion is mapped
the same way with the realized progress: real_scene(t) = real_ref(t) + (real_ref,y(t) / Δ_ref,y)·(Δ − Δ_ref).
Orientation, angular velocity and angular acceleration are taken from the profile unchanged (they do not depend on Δ).
Nothing here uses hidden properties or simulation outcomes of the scene.
"""
import numpy as np
from .calibrate import COLS, REF

REF_DELTA = np.array([REF["goal_xy"][0] - REF["pick_xy"][0], REF["goal_xy"][1] - REF["pick_xy"][1]])
_c = COLS.index


def scene_motion(profile, goal_delta, commanded=False):
    """Returns dict: t, phase, p (pad-midpoint displacement from the lift start, world), a (linear acceleration),
    quat (wxyz gripper orientation), alpha. commanded=True gives the commanded path (accelerations by differencing it)."""
    pr = np.asarray(profile, float)
    t = pr[:, _c("t")]
    extra = np.array([goal_delta[0] - REF_DELTA[0], goal_delta[1] - REF_DELTA[1], 0.0])
    if commanded:
        p = pr[:, _c("pcmd_x"):_c("pcmd_z") + 1]
        p = p + np.outer(p[:, 1] / REF_DELTA[1], extra)
        dt = float(np.median(np.diff(t)))
        k = max(1, int(round(0.05 / dt)))                      # commands are 20 Hz steps: smooth over one command period
        ker = np.ones(k) / k
        ps = np.column_stack([np.convolve(np.pad(p[:, i], (k, k), mode="edge"), ker, mode="same")[k:-k] for i in range(3)])
        a = np.gradient(np.gradient(ps, dt, axis=0), dt, axis=0)
        a = np.column_stack([np.convolve(np.pad(a[:, i], (k, k), mode="edge"), ker, mode="same")[k:-k] for i in range(3)])
        from scipy.spatial.transform import Rotation as Rot
        q = pr[:, _c("qcmd_w"):_c("qcmd_z") + 1]
        R = Rot.from_quat(q[:, [1, 2, 3, 0]])
        w = np.zeros_like(p)
        w[1:] = (R[1:] * R[:-1].inv()).as_rotvec() / dt
        sm = lambda x: np.column_stack([np.convolve(np.pad(x[:, i], (k, k), mode="edge"), ker, mode="same")[k:-k] for i in range(3)])
        w = sm(w)
        return {"t": t, "phase": pr[:, _c("phase")], "p": p, "a": a, "quat": q, "w": w, "alpha": sm(np.gradient(w, dt, axis=0))}
    p = pr[:, _c("p_x"):_c("p_z") + 1]
    lam = p[:, 1] / REF_DELTA[1]
    a = pr[:, _c("a_x"):_c("a_z") + 1]
    return {"t": t, "phase": pr[:, _c("phase")], "p": p + np.outer(lam, extra), "a": a + np.outer(a[:, 1] / REF_DELTA[1], extra),
            "quat": pr[:, _c("q_w"):_c("q_z") + 1], "w": pr[:, _c("w_x"):_c("w_z") + 1], "alpha": pr[:, _c("alpha_x"):_c("alpha_z") + 1]}
