"""Per-branch diagnostics computed in the sweep (owner requirements 5a, 5c, 6 of 2026-11-13). None of them is a label."""
import numpy as np
from . import config as C

SCALED_KEYS = ("delta_trans", "delta_rot_deg", "drop_dist", "lost_contact_t", "f_col", "t_col",
               "place_xy_tol", "place_tilt_deg", "place_v_tol", "place_w_tol")      # not: settle_window (an averaging window)


def scaled_thresholds(f):
    """Label thresholds × f (requirement 5c): every entry of config.LABELS except the averaging window, and D_TOL.
    Not scaled: the fragile-zone force threshold (an object property, decision D3) and the 1 cm placement-height tolerance
    hard-coded in the label spec."""
    L = dict(C.LABELS)
    for k in SCALED_KEYS:
        L[k] = L[k] * f
    return L, C.D_TOL * f


def frag_split(rec, cols, f_frag):
    """Fragile-zone excess impulse [N·s] split by source: 'pinch' = rows where a finger geom is the zone's largest
    load, 'impact' = rows where another geom (obstacle, table) is. Sum = the labeler's excess impulse."""
    ci = cols.index
    t = rec[:, ci("t")]
    dt = float(np.median(np.diff(t)))
    out = {"pinch": 0.0, "impact": 0.0, "pinch_peak": 0.0, "impact_peak": 0.0}
    for z, thr in enumerate(f_frag):
        fp, fo = rec[:, ci(f"f_fragpad{z}")], rec[:, ci(f"f_fragoth{z}")]
        e = np.maximum(0.0, np.maximum(fp, fo) - thr) * dt
        out["pinch"] += float(e[fp >= fo].sum()); out["impact"] += float(e[fp < fo].sum())
        out["pinch_peak"] = max(out["pinch_peak"], float(fp.max())); out["impact_peak"] = max(out["impact_peak"], float(fo.max()))
    return out


def contact_stats(rec, cols):
    """Peak contact forces, penetration depths and the largest step-to-step change of the object velocity."""
    ci = cols.index
    g = lambda n: rec[:, ci(n)]
    v = rec[:, [ci("obj_vx"), ci("obj_vy"), ci("obj_vz")]]
    dv = np.linalg.norm(np.diff(v, axis=0), axis=1)
    w = rec[:, [ci("obj_wx"), ci("obj_wy"), ci("obj_wz")]]
    return {"frag_peak": float(max(g("f_frag0").max(), g("f_frag1").max())), "pad_peak": float(max(g("f_left").max(), g("f_right").max())),
            "obj_obs_peak": float(g("f_obj_obs").max()), "obj_table_peak": float(g("f_obj_table").max()),
            "arm_obs_peak": float(g("f_arm_obs").max()), "arm_table_peak": float(g("f_arm_table").max()),
            "pen_obj_pad": float(g("pen_obj_pad").max()), "pen_obj_env": float(g("pen_obj_env").max()), "pen_arm_env": float(g("pen_arm_env").max()),
            "dv_max": float(dv.max()), "dv_argmax_t": float(g("t")[1:][int(dv.argmax())] - g("t")[0]),
            "v_max": float(np.linalg.norm(v, axis=1).max()), "w_max": float(np.linalg.norm(w, axis=1).max())}


def path_deviation(rec, cols, motion):
    """Deviation of the branch's realized gripper path from the reference-payload prediction (requirement 5a):
    max and RMS position difference [m] and max orientation difference [deg] over the held rows."""
    from scipy.spatial.transform import Rotation as Rot
    ci = cols.index
    ph = rec[:, ci("phase")]
    sel = (ph >= 3) & (ph <= 6)
    a = rec[sel]
    t = a[:, ci("t")] - a[0, ci("t")]
    p = a[:, [ci("eef_x"), ci("eef_y"), ci("eef_z")]]; p = p - p[0]
    pp = np.column_stack([np.interp(t, motion["t"], motion["p"][:, i]) for i in range(3)])
    d = np.linalg.norm(p - pp, axis=1)
    j = np.clip(np.searchsorted(motion["t"], t), 0, len(motion["t"]) - 1)
    q, qq = a[:, [ci("eef_qw"), ci("eef_qx"), ci("eef_qy"), ci("eef_qz")]], motion["quat"][j]
    ang = np.degrees(2 * np.arccos(np.clip(np.abs(np.sum(q * qq, axis=1)), 0, 1)))
    return {"pos_max": float(d.max()), "pos_rms": float(np.sqrt((d ** 2).mean())), "ori_max_deg": float(ang.max())}
