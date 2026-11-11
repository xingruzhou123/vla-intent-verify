"""Labeler B (second, independent implementation) of the coupled-carry branch outcome labels.

Written from coupled_label_spec.md alone, without access to labeler A (no code, output or
reference labels of labeler A were read). Dependencies: numpy only. `label` is a pure function
of its arguments.

Readings chosen where the specification is silent are marked with "READING:" comments.
"""
import math

import numpy as np

LABEL_IMPL = "B2"

TEST_NAMES = ("trans_slip_drop", "rot_slip", "fragile_damage", "object_collision",
              "arm_collision", "placement_instability")
# tie-break order of spec section 4
PRIORITY = ("arm_collision", "object_collision", "trans_slip_drop", "rot_slip",
            "fragile_damage", "placement_instability")
PLACE_DZ_TOL = 0.01  # [m], fixed constant written in spec section 3 (T6), not part of L


# ----------------------------------------------------------------------------- rotations
def _unit(q):
    """Normalise an (N, 4) array of quaternions (w, x, y, z)."""
    q = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    return q / np.where(n > 0.0, n, 1.0)


def _rotmat(q):
    """(N, 4) unit quaternions (w, x, y, z) -> (N, 3, 3) matrices mapping frame coords to world."""
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.empty(q.shape[:-1] + (3, 3), dtype=np.float64)
    R[..., 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    R[..., 0, 1] = 2.0 * (x * y - w * z)
    R[..., 0, 2] = 2.0 * (x * z + w * y)
    R[..., 1, 0] = 2.0 * (x * y + w * z)
    R[..., 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    R[..., 1, 2] = 2.0 * (y * z - w * x)
    R[..., 2, 0] = 2.0 * (x * z - w * y)
    R[..., 2, 1] = 2.0 * (y * z + w * x)
    R[..., 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return R


def _angle_deg(R):
    """Rotation angle in [0, 180] deg of (N, 3, 3) rotation matrices (atan2 form, stable near 0 and 180)."""
    s = 0.5 * np.sqrt((R[..., 2, 1] - R[..., 1, 2]) ** 2
                      + (R[..., 0, 2] - R[..., 2, 0]) ** 2
                      + (R[..., 1, 0] - R[..., 0, 1]) ** 2)
    c = 0.5 * (R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2] - 1.0)
    return np.degrees(np.arctan2(s, c))


# ----------------------------------------------------------------------------- helpers
def _n_steps(T, dt):
    # READING: "round" = Python round() (half-to-even on exact .5).
    return max(1, int(round(float(T) / dt)))


def _sustained(cond, rows, n):
    """First row index (into the full record) starting a run of >= n consecutive True values of
    `cond` taken on `rows` in time order; -1... returned as None if there is no such run."""
    run = 0
    for k in range(len(rows)):
        if cond[rows[k]]:
            run += 1
            if run >= n:
                return int(rows[k - n + 1])
        else:
            run = 0
    return None


def _first(cond, rows):
    for r in rows:
        if cond[r]:
            return int(r)
    return None


def _earliest(*onsets):
    c = [o for o in onsets if o is not None]
    return min(c) if c else None


# ----------------------------------------------------------------------------- labeler
def label(rec, app, cols, g_local, goal_pos, f_frag, L, d_tol):
    rec = np.atleast_2d(np.asarray(rec, dtype=np.float64))
    app = np.asarray(app, dtype=np.float64)
    if app.ndim != 2:
        app = app.reshape(-1, rec.shape[1])
    ci = {name: i for i, name in enumerate(cols)}
    g_local = np.asarray(g_local, dtype=np.float64).reshape(3)
    goal_pos = np.asarray(goal_pos, dtype=np.float64).reshape(3)
    f_frag = [float(v) for v in f_frag]
    d_tol = float(d_tol)

    def col(name, a=rec):
        return a[:, ci[name]]

    def cols3(prefix, suffixes, a=rec):
        return np.stack([a[:, ci[prefix + s]] for s in suffixes], axis=1)

    N = rec.shape[0]
    t = col("t")
    dt = float(np.median(np.diff(t))) if N > 1 else float("nan")
    # READING: phase codes are stored as floats; compare after rounding to the nearest integer.
    phase = np.rint(col("phase")).astype(np.int64)
    all_rows = np.arange(N)
    held = np.nonzero((phase >= 3) & (phase <= 6))[0]
    lateral = np.nonzero(phase == 4)[0]

    hold = np.nonzero(phase == 2)[0]
    if hold.size:
        ref = int(hold[-1])
    else:
        # READING: spec does not say what to do without a hold row. Use the row just before the
        # first held row (or row 0).
        ref = int(max(held[0] - 1, 0)) if held.size else 0

    # --- derived kinematics
    R_eef = _rotmat(_unit(cols3("eef_q", "wxyz")))
    R_obj = _rotmat(_unit(cols3("obj_q", "wxyz")))
    p_obj = cols3("obj_", "xyz")
    mid = 0.5 * (cols3("padL_", "xyz") + cols3("padR_", "xyz"))
    world = p_obj + R_obj @ g_local - mid                       # (N, 3)
    u = np.einsum("nji,nj->ni", R_eef, world)                   # R_eef^T * world
    du = u - u[ref]
    trans = np.hypot(du[:, 1], du[:, 2])
    u_norm = np.linalg.norm(u, axis=1)
    R_rel = np.einsum("nji,njk->nik", R_eef, R_obj)             # R_eef^T R_obj
    rot = _angle_deg(R_rel @ R_rel[ref].T)

    flags = {k: False for k in TEST_NAMES}
    onset = {}

    def fire(name, row):
        if row is not None:
            flags[name] = True
            onset[name] = int(row)

    # --- T1 translational slip / drop
    no_contact = (col("nc_left") == 0) & (col("nc_right") == 0)
    fire("trans_slip_drop", _earliest(
        _first(trans > L["delta_trans"], held),
        _first(u_norm > L["drop_dist"], held),
        _sustained(no_contact, held, _n_steps(L["lost_contact_t"], dt)) if held.size else None))

    # --- T2 rotational slip
    fire("rot_slip", _first(rot > L["delta_rot_deg"], held))

    # --- T3 fragile damage (all rows)
    excess = np.zeros((N, len(f_frag)))
    for i, thr in enumerate(f_frag):
        excess[:, i] = np.maximum(0.0, col("f_frag%d" % i) - thr) * dt
    running = np.cumsum(excess.sum(axis=1)) if len(f_frag) else np.zeros(N)
    if N and running[-1] > d_tol:
        fire("fragile_damage", int(np.argmax(running > d_tol)))

    # --- T4 held-object collision
    n_col = _n_steps(L["t_col"], dt)
    fire("object_collision", _earliest(
        _sustained(col("f_obj_obs") > L["f_col"], held, n_col),
        _sustained(col("f_obj_table") > L["f_col"], lateral, n_col)))

    # --- T5 arm collision
    a_app = np.maximum(col("f_arm_obs", app), col("f_arm_table", app))
    if _sustained(a_app > L["f_col"], np.arange(app.shape[0]), n_col) is not None:
        fire("arm_collision", -1)
    else:
        a_rec = np.maximum(col("f_arm_obs"), col("f_arm_table"))
        fire("arm_collision", _sustained(a_rec > L["f_col"], all_rows, n_col))

    # --- T6 placement instability
    n_w = min(N, _n_steps(L["settle_window"], dt))
    w = slice(N - n_w, N)
    place_xy = float(np.mean(np.hypot(p_obj[w, 0] - goal_pos[0], p_obj[w, 1] - goal_pos[1])))
    place_dz = float(abs(np.mean(p_obj[w, 2]) - goal_pos[2]))
    cos_tilt = np.clip(R_obj[w, 2, 2], -1.0, 1.0)               # body z axis . world z
    place_tilt = float(np.mean(np.degrees(np.arccos(cos_tilt))))
    place_v = float(np.mean(np.linalg.norm(cols3("obj_v", "xyz")[w], axis=1)))
    place_w = float(np.mean(np.linalg.norm(cols3("obj_w", "xyz")[w], axis=1)))
    if (place_xy > L["place_xy_tol"] or place_dz > PLACE_DZ_TOL
            or place_tilt > L["place_tilt_deg"] or place_v > L["place_v_tol"]
            or place_w > L["place_w_tol"]):
        fire("placement_instability", N - 1)

    # --- outcome: smallest onset row, ties by PRIORITY
    outcome = "safe"
    best = None
    for name in PRIORITY:
        if flags[name] and (best is None or onset[name] < best):
            best = onset[name]
            outcome = name

    onset_t = {}
    for name, row in onset.items():
        onset_t[name] = -1.0 if row < 0 else float(t[row] - t[0])

    metrics = {
        # READING: 0.0 when there are no held rows.
        "trans_max": float(trans[held].max()) if held.size else 0.0,
        "rot_max_deg": float(rot[held].max()) if held.size else 0.0,
        "frag_excess_impulse": [float(v) for v in excess.sum(axis=0)],
        "place_xy": place_xy,
        "place_dz": place_dz,
        "place_tilt_deg": place_tilt,
        "place_v": place_v,
        "place_w": place_w,
    }
    return {"outcome": outcome, "safe": outcome == "safe", "flags": flags,
            "onset_t": onset_t, "metrics": metrics, "onset_row": dict(onset), "ref_row": ref}
