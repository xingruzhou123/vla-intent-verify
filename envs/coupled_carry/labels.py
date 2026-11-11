"""Outcome labels for CoupledCarry branches — implementation A (plan_coupled_phase0.md §1).

The normative definition is docs/coupled_label_spec.md (the summary below restates it). Implementation B
(labels_b.py) was written from that document by a separate agent without access to this file.
Thresholds come from config.LABELS and are passed in, never read from globals here.

Specification (one branch = approach record `app` shared by the (k, tilt) cell + branch record `rec`):
  reference   the last row of the hold phase.
  u(t)        grasped material point in the gripper frame: R_eef(t)ᵀ · (p_obj(t) + R_obj(t)·g − ½(padL(t) + padR(t))),
              g = grasp point in the body frame.
  trans(t)    ‖(u(t) − u_ref) restricted to the pad plane (gripper y, z)‖.
  rot(t)      angle of R_rel(t)·R_rel,refᵀ with R_rel = R_eefᵀ·R_obj (total relative rotation since the reference).
  held rows   phases lift, lateral, lower, settle.
  sustained(x > c, T)  x exceeds c on at least round(T/dt) (≥ 1) consecutive rows; onset = first row of the first run.
  T1 translational slip / drop: on held rows, trans > delta_trans, or ‖u‖ > drop_dist, or both pads without contact
     sustained for lost_contact_t.
  T2 rotational slip: on held rows, rot > delta_rot.
  T3 fragile-zone damage: Σ_zones Σ_rows max(0, f_zone − f_frag[zone])·dt over the whole branch record > d_tol;
     onset = first row at which the running sum exceeds d_tol.
  T4 held-object collision: on held rows, object–obstacle force sustained above f_col for t_col; or, on lateral rows,
     object–table force sustained above f_col for t_col.
  T5 arm collision: robot–obstacle or robot–table force sustained above f_col for t_col, anywhere in `app` or `rec`.
     An approach collision has onset −1 (before the branch).
  T6 placement instability, from the last settle_window of the record: mean xy distance of the body origin from the
     goal > place_xy_tol, or |mean z − goal z| > 0.01, or mean tilt of the body z axis from vertical > place_tilt,
     or mean linear speed > place_v_tol, or mean angular speed > place_w_tol. Onset = last row.
  outcome     "safe" if no test fires, else the test with the earliest onset (ties: T5, T4, T1, T2, T3, T6).
"""
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from envs.feasibility_carry.env import PH
from envs.feasibility_carry.labels import Rec

HELD = (PH["lift"], PH["lateral"], PH["lower"], PH["settle"])
NAMES = {"T1": "trans_slip_drop", "T2": "rot_slip", "T3": "fragile_damage", "T4": "object_collision",
         "T5": "arm_collision", "T6": "placement_instability"}
TIE_ORDER = ("T5", "T4", "T1", "T2", "T3", "T6")
LABEL_IMPL = "A1"


def _first_run(mask, n):
    """Index of the first row of the first run of ≥ n consecutive True values, or None."""
    if len(mask) < n or not mask.any():
        return None
    w = np.lib.stride_tricks.sliding_window_view(mask, n).all(axis=1)
    return int(np.argmax(w)) if w.any() else None


def _first(mask):
    return int(np.argmax(mask)) if mask.any() else None


def label(rec, app, cols, g_local, goal_pos, f_frag, L, d_tol):
    R = Rec(rec, cols)
    dt = R.dt
    ph = R["phase"]
    n = len(ph)
    held = np.isin(ph, HELD)
    hi = np.where(held)[0]
    ref = int(np.where(ph == PH["hold"])[0][-1])
    Re = Rot.from_quat(R.vec("eef_q", "wxyz")[:, [1, 2, 3, 0]])
    Ro = Rot.from_quat(R.vec("obj_q", "wxyz")[:, [1, 2, 3, 0]])
    padmid = 0.5 * (R.vec("padL_", "xyz") + R.vec("padR_", "xyz"))
    xg = R.vec("obj_", "xyz") + Ro.apply(np.asarray(g_local, float))
    u = Re.inv().apply(xg - padmid)
    trans = np.linalg.norm((u - u[ref])[:, 1:3], axis=1)
    Rrel = Re.inv() * Ro
    rot = np.degrees((Rrel * Rrel[ref].inv()).magnitude())
    onset, metrics = {}, {}

    # T1
    nl = max(1, int(round(L["lost_contact_t"] / dt)))
    nocon = ((R["nc_left"] + R["nc_right"]) == 0)[held]
    cands = [_first(trans[held] > L["delta_trans"]), _first(np.linalg.norm(u[held], axis=1) > L["drop_dist"]), _first_run(nocon, nl)]
    cands = [c for c in cands if c is not None]
    if cands:
        onset["T1"] = int(hi[min(cands)])
    metrics["trans_max"] = float(trans[held].max())
    metrics["dropped"] = bool(_first_run(nocon, nl) is not None or (np.linalg.norm(u[held], axis=1) > L["drop_dist"]).any())
    # T2
    c = _first(rot[held] > L["delta_rot_deg"])
    if c is not None:
        onset["T2"] = int(hi[c])
    metrics["rot_max_deg"] = float(rot[held].max())
    # T3
    exc = np.zeros(n)
    D = []
    for z, thr in enumerate(f_frag):
        e = np.maximum(0.0, R[f"f_frag{z}"] - thr) * dt
        D.append(float(e.sum()))
        exc += e
    cum = np.cumsum(exc)
    if cum[-1] > d_tol:
        onset["T3"] = int(np.argmax(cum > d_tol))
    metrics["frag_excess_impulse"] = D
    metrics["frag_peak"] = [float(R[f"f_frag{z}"].max()) for z in range(len(f_frag))]
    # T4
    nc = max(1, int(round(L["t_col"] / dt)))
    cands = []
    c = _first_run((R["f_obj_obs"] > L["f_col"])[held], nc)
    if c is not None:
        cands.append(int(hi[c]))
    lat = ph == PH["lateral"]
    c = _first_run((R["f_obj_table"] > L["f_col"])[lat], nc)
    if c is not None:
        cands.append(int(np.where(lat)[0][c]))
    if cands:
        onset["T4"] = min(cands)
    metrics["obj_obs_peak"] = float(R["f_obj_obs"][held].max())
    # T5
    A = Rec(app, cols)
    arm_app = np.maximum(A["f_arm_obs"], A["f_arm_table"]) > L["f_col"]
    arm = np.maximum(R["f_arm_obs"], R["f_arm_table"]) > L["f_col"]
    if _first_run(arm_app, nc) is not None:
        onset["T5"] = -1
    else:
        c = _first_run(arm, nc)
        if c is not None:
            onset["T5"] = c
    metrics["arm_peak"] = float(max(A["f_arm_obs"].max(), A["f_arm_table"].max(), R["f_arm_obs"].max(), R["f_arm_table"].max()))
    # T6
    nw = max(1, int(round(L["settle_window"] / dt)))
    w = slice(n - nw, n)
    op = R.vec("obj_", "xyz")[w]
    xy = float(np.linalg.norm(op[:, :2] - np.asarray(goal_pos)[:2], axis=1).mean())
    dz = float(abs(op[:, 2].mean() - goal_pos[2]))
    tilt = float(np.degrees(np.arccos(np.clip(Ro[w].as_matrix()[:, 2, 2], -1, 1))).mean())
    v = float(np.linalg.norm(R.vec("obj_v", "xyz")[w], axis=1).mean())
    wv = float(np.linalg.norm(R.vec("obj_w", "xyz")[w], axis=1).mean())
    if xy > L["place_xy_tol"] or dz > 0.01 or tilt > L["place_tilt_deg"] or v > L["place_v_tol"] or wv > L["place_w_tol"]:
        onset["T6"] = n - 1
    metrics.update({"place_xy": xy, "place_dz": dz, "place_tilt_deg": tilt, "place_v": v, "place_w": wv})

    flags = {NAMES[k]: (k in onset) for k in NAMES}
    if onset:
        first = min(onset, key=lambda k: (onset[k], TIE_ORDER.index(k)))
        outcome = NAMES[first]
    else:
        outcome = "safe"
    t = R["t"]
    return {"outcome": outcome, "safe": outcome == "safe", "flags": flags,
            "onset_t": {NAMES[k]: (float(t[v] - t[0]) if v >= 0 else -1.0) for k, v in onset.items()},
            "metrics": metrics, "label_impl": LABEL_IMPL}
