"""Outcome labels for CoupledCarry branches — implementation B (gate C0, plan_coupled_phase0.md §3).

Written from the specification text in the docstring of labels.py without importing that module or the Phase-1
labels.py. It shares only the raw record format (column names, phase codes). Different numerics: hand-written
quaternion algebra, run-length encoding for the sustained tests, explicit loops over zones, tilt from the quaternion.
Same author as implementation A; the independence is in the code path. Disagreements are reported, never resolved here.
"""
import numpy as np

PHASE = {"approach": 0, "ramp": 1, "hold": 2, "lift": 3, "lateral": 4, "lower": 5, "settle": 6, "release": 7}
ORDER = ["arm_collision", "object_collision", "trans_slip_drop", "rot_slip", "fragile_damage", "placement_instability"]
LABEL_IMPL = "B1"


def _qmul(a, b):
    aw, ax, ay, az = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    bw, bx, by, bz = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    return np.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], axis=1)


def _qconj(q):
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def _qrot(q, v):
    """Rotate vectors v (N×3 or 3) by unit quaternions q (N×4, wxyz)."""
    v = np.broadcast_to(np.asarray(v, float), (len(q), 3))
    qv = np.concatenate([np.zeros((len(q), 1)), v], axis=1)
    return _qmul(_qmul(q, qv), _qconj(q))[:, 1:]


def _unit(q):
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def _run_start(mask, n):
    """Start index of the first run of at least n consecutive True, else −1 (run-length encoding)."""
    m = np.concatenate([[0], np.asarray(mask, dtype=np.int8), [0]])
    d = np.diff(m)
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    for s, e in zip(starts, ends):
        if e - s >= n:
            return int(s)
    return -1


def label(rec, app, cols, g_local, goal_pos, f_frag, L, d_tol):
    rec, app = np.asarray(rec, float), np.asarray(app, float)
    ix = {c: i for i, c in enumerate(cols)}
    col = lambda name, a=rec: a[:, ix[name]]
    grab = lambda pre, comps, a=rec: np.stack([a[:, ix[pre + c]] for c in comps], axis=1)
    t = col("t")
    dt = float(np.median(t[1:] - t[:-1]))
    phase = col("phase").astype(int)
    N = len(t)
    held_rows = np.flatnonzero((phase >= PHASE["lift"]) & (phase <= PHASE["settle"]))
    ref = int(np.flatnonzero(phase == PHASE["hold"]).max())
    qe, qo = _unit(grab("eef_q", "wxyz")), _unit(grab("obj_q", "wxyz"))
    mid = (grab("padL_", "xyz") + grab("padR_", "xyz")) / 2.0
    point = grab("obj_", "xyz") + _qrot(qo, g_local)
    u = _qrot(_qconj(qe), point - mid)
    du = u - u[ref]
    trans = np.sqrt(du[:, 1] ** 2 + du[:, 2] ** 2)
    qrel = _qmul(_qconj(qe), qo)
    qd = _qmul(qrel, np.repeat(_qconj(qrel[ref:ref + 1]), N, axis=0))
    rot = np.degrees(2.0 * np.arctan2(np.linalg.norm(qd[:, 1:], axis=1), np.abs(qd[:, 0])))
    first = {}

    # translational slip / drop
    h_trans, h_dist = trans[held_rows], np.linalg.norm(u[held_rows], axis=1)
    h_free = (col("nc_left")[held_rows] + col("nc_right")[held_rows]) < 0.5
    n_lost = max(1, int(round(L["lost_contact_t"] / dt)))
    c = []
    for j in range(len(held_rows)):
        if h_trans[j] > L["delta_trans"] or h_dist[j] > L["drop_dist"]:
            c.append(j)
            break
    r = _run_start(h_free, n_lost)
    if r >= 0:
        c.append(r)
    if c:
        first["trans_slip_drop"] = int(held_rows[min(c)])
    # rotational slip
    over = np.flatnonzero(rot[held_rows] > L["delta_rot_deg"])
    if len(over):
        first["rot_slip"] = int(held_rows[over[0]])
    # fragile damage
    running, total, D = 0.0, np.zeros(N), []
    for z in range(len(f_frag)):
        f = col(f"f_frag{z}")
        e = np.where(f > f_frag[z], f - f_frag[z], 0.0) * dt
        D.append(float(np.sum(e)))
        total = total + e
    acc = np.add.accumulate(total)
    if acc[-1] > d_tol:
        first["fragile_damage"] = int(np.flatnonzero(acc > d_tol)[0])
    # held-object collision
    n_col = max(1, int(round(L["t_col"] / dt)))
    c = []
    r = _run_start(col("f_obj_obs")[held_rows] > L["f_col"], n_col)
    if r >= 0:
        c.append(int(held_rows[r]))
    lat_rows = np.flatnonzero(phase == PHASE["lateral"])
    r = _run_start(col("f_obj_table")[lat_rows] > L["f_col"], n_col)
    if r >= 0:
        c.append(int(lat_rows[r]))
    if c:
        first["object_collision"] = min(c)
    # arm collision
    hit_app = (col("f_arm_obs", app) > L["f_col"]) | (col("f_arm_table", app) > L["f_col"])
    hit = (col("f_arm_obs") > L["f_col"]) | (col("f_arm_table") > L["f_col"])
    if _run_start(hit_app, n_col) >= 0:
        first["arm_collision"] = -1
    else:
        r = _run_start(hit, n_col)
        if r >= 0:
            first["arm_collision"] = r
    # placement
    n_w = max(1, int(round(L["settle_window"] / dt)))
    tail = np.arange(N - n_w, N)
    pos = grab("obj_", "xyz")[tail]
    xy = float(np.mean(np.hypot(pos[:, 0] - goal_pos[0], pos[:, 1] - goal_pos[1])))
    dz = float(abs(np.mean(pos[:, 2]) - goal_pos[2]))
    q = qo[tail]
    zz = 1.0 - 2.0 * (q[:, 1] ** 2 + q[:, 2] ** 2)                  # world-z component of the body z axis
    tilt = float(np.mean(np.degrees(np.arccos(np.clip(zz, -1.0, 1.0)))))
    v = float(np.mean(np.sqrt(np.sum(grab("obj_v", "xyz")[tail] ** 2, axis=1))))
    w = float(np.mean(np.sqrt(np.sum(grab("obj_w", "xyz")[tail] ** 2, axis=1))))
    if (xy > L["place_xy_tol"]) or (dz > 0.01) or (tilt > L["place_tilt_deg"]) or (v > L["place_v_tol"]) or (w > L["place_w_tol"]):
        first["placement_instability"] = N - 1

    outcome = "safe"
    if first:
        outcome = sorted(first, key=lambda k: (first[k], ORDER.index(k)))[0]
    return {"outcome": outcome, "safe": outcome == "safe", "flags": {k: (k in first) for k in ORDER},
            "onset_t": {k: (float(t[i] - t[0]) if i >= 0 else -1.0) for k, i in first.items()},
            "metrics": {"trans_max": float(h_trans.max()), "rot_max_deg": float(rot[held_rows].max()), "frag_excess_impulse": D,
                        "place_xy": xy, "place_dz": dz, "place_tilt_deg": tilt, "place_v": v, "place_w": w},
            "label_impl": LABEL_IMPL}
