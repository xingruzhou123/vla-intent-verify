"""Action-selection policies on the coupled grid (plan_coupled_phase0.md §3, §3a, §3b; notes/coupled_policies_spec.md).

Every policy returns one grid index (k, tilt, trajectory, s, F). None of them sees a simulation outcome of the scene;
calibration constants are fitted on training scenes only (analysis/coupled_gates.py).
  sep_naive     grasp nearest the uniform-density centroid → shortest trajectory whose commanded gripper path is free → B5a
  sep_strong    grasp with the smallest static force requirement incl. the gravity torque about the grasp axis →
                shortest trajectory free for the gripper and the attached object (realized profile) → B5a
  joint         exhaustive search over the 720 actions, max–min normalised margin over all analytic evaluators
Information: `S` property samples (mass, μ, COM x); `variant` says how they are combined:
  "point"  one sample (oracle values, or bin centre = variant a)
  "worst"  every sample must pass (variant b; samples = bin corners + centre)
  "mc"     chance constraint P(pass) ≥ 1 − ε over uniform samples (variant c)
"""
import itertools
import numpy as np
from envs.coupled_carry import config as C
from .coupled_analytic import CR_GRID, TRAJ_ORDER

EPS, MC_N, MC_SEED = 0.10, 200, 20261113            # §3a constants (config.py is frozen, so they live here)
F = np.array(C.F_LEVELS)
F_SPAN = F[-1] - F[0]
CLEAR_SCALE = 0.02                                  # m of clearance that counts as a full margin
# calibration grids; the first entry of each is the nominal value (ties in the fit keep the earlier combination)
GRID = {"c_f": (1.0, 0.7, 0.85, 1.2, 1.5, 2.0, 3.0),          # multiplier on the friction requirement
        "c_r": tuple(range(len(CR_GRID))),                     # index into CR_GRID (torsional radius / patch extent)
        "m_c": (0.0, -0.006, -0.003, 0.003, 0.006),            # required clearance to obstacles and table [m]
        "m_g": (0.0, -0.004, 0.004)}                           # required hand–object clearance at the grasp [m]
NOMINAL = {k: v[0] for k, v in GRID.items()}


def param_grid(keys):
    return [dict(zip(keys, vals)) for vals in itertools.product(*[GRID[k] for k in keys])]


# ------------------------------------------------------------------------------------------------ property samples
def com_x_of(geom, frac):
    lo, hi = geom["com_span"]
    return geom["ref_x_in_body"] + 0.5 * (lo + hi) + frac * 0.5 * (hi - lo)


def coarse_box(scene, geom):
    b = scene["bins"]
    cb = C.BANDS["com"][b["com"]]
    return np.array([C.BANDS["mass"][b["mass"]], C.BANDS["friction"][b["friction"]], (com_x_of(geom, cb[0]), com_x_of(geom, cb[1]))])


def samples(box, variant, seed):
    """box [3, 2] → property samples [S, 3]."""
    box = np.asarray(box, float)
    centre = box.mean(axis=1)
    if variant == "point":
        return centre[None]
    if variant == "worst":
        return np.array([centre] + [[box[i, j] for i, j in enumerate(c)] for c in itertools.product((0, 1), repeat=3)])
    rng = np.random.default_rng([MC_SEED, seed])
    return box[:, 0] + rng.random((MC_N, 3)) * (box[:, 1] - box[:, 0])


def _combine(margin, variant):
    """margin [S, ...] → (score to maximise, analytically-safe mask). Lexicographic scores are packed as primary + tiny·secondary."""
    if variant == "point":
        return margin[0], margin[0] > 0
    if variant == "worst":
        w = margin.min(axis=0)
        return w, w > 0
    p = (margin > 0).mean(axis=0)
    return p + 1e-6 * np.clip(margin.mean(axis=0), -10, 10), p >= 1 - EPS


# ------------------------------------------------------------------------------------------------------- policies
def joint_margin(M, L, prm):
    """Normalised margins of all analytic evaluators, [S, k, tilt, traj, s, F]; > 0 = predicted safe."""
    col = np.minimum(np.minimum(M.clear_arm, M.clear_obj), M.clear_app[:, :, None, None]) - prm["m_c"]
    geo = np.minimum(col, (M.clear_grasp - prm["m_g"])[:, :, None, None]) / CLEAR_SCALE
    geo = np.where(M.patch_ok()[:, :, None, None], geo, -1.0)
    slip = 1.0 - prm["c_f"] * L["u"][prm["c_r"]]
    tilt = 1.0 - L["v"]
    cap = M.frag_cap()[None, :, :, None, None, None]
    frag = 1.0 - (F + L["nx"][..., None] / 2) / cap                     # cap = inf → 1
    return np.minimum(np.minimum(slip, tilt), np.minimum(frag, np.minimum(geo, 1.0)[None, ..., None]))


def joint(M, L, prm, variant):
    score, _ = _combine(joint_margin(M, L, prm), variant)
    return np.unravel_index(int(np.argmax(score)), M.shape)


def _b5a_stage(M, L, k, w, tj, s_ok, c_f, variant):
    """(F, s) by B5a on the chosen grasp and trajectory. Interval [F_min(s), F_max(s)]; the interval centre is taken,
    with the margin rule of Phase 1 (min of the half width in F and the distance in s to an infeasible or off-grid level)."""
    ns = len(C.S_LEVELS)
    Fmin = c_f * L["b5a"][:, w, tj, :]                                   # [S, s]
    Fmax = np.minimum(M.frag_cap()[k, w] - L["nx"][:, k, w, tj, :] / 2, F[-1])
    if variant == "mc":
        P = ((Fmin[:, :, None] <= F) & (F <= Fmax[:, :, None])).mean(axis=0) * np.asarray(s_ok)[:, None]      # [s, F]
        lo, hi = Fmin.mean(axis=0), Fmax.mean(axis=0)
        key = P + 1e-6 * (-np.abs(F[None] - 0.5 * (lo + hi)[:, None]) / F_SPAN) + 1e-9 * (-np.abs(np.arange(ns) - 1))[:, None]
        if P.max() > 0:
            si, fi = np.unravel_index(int(np.argmax(key)), key.shape)
            return int(si), int(fi)
        lo, hi = lo, hi
    elif variant == "worst":
        lo, hi = Fmin.max(axis=0), Fmax.min(axis=0)
    else:
        lo, hi = Fmin[0], Fmax[0]
    feas = [bool(s_ok[j]) and bool(((F >= lo[j]) & (F <= hi[j])).any()) for j in range(ns)]
    best = None
    for j in range(ns):
        if not feas[j]:
            continue
        ok = np.where((F >= lo[j]) & (F <= hi[j]))[0]
        fi = int(ok[np.argmin(np.abs(F[ok] - 0.5 * (lo[j] + hi[j])))])
        mF = 0.5 * (hi[j] - lo[j]) / F_SPAN
        mS = min([abs(j - jj) for jj in range(ns) if not feas[jj]] + [j + 1, ns - j]) / ns
        key = (round(min(mF, mS), 9), -abs(j - 1), -j)
        if best is None or key > best[0]:
            best = (key, j, fi)
    if best is not None:
        return best[1], best[2]
    j = max([jj for jj in range(ns) if s_ok[jj]] or [ns - 1])           # nothing feasible: slowest admissible s
    up = np.where(F >= lo[j])[0]
    fi = int(up[0]) if len(up) else len(F) - 1
    if F[fi] > hi[j]:
        dn = np.where(F <= hi[j])[0]
        fi = int(dn[-1]) if len(dn) else 0
    return j, fi


def _traj_stage(clear, m_c):
    """Shortest trajectory with at least one admissible s. clear [traj, s]."""
    for tj in TRAJ_ORDER:
        ok = clear[tj] - m_c > 0
        if ok.any():
            return tj, ok
    tj, sj = np.unravel_index(int(np.argmax(clear)), clear.shape)
    ok = np.zeros(clear.shape[1], bool); ok[sj] = True
    return int(tj), ok


def sep_strong(M, L, prm, variant):
    nk, nw = M.shape[:2]
    cand = M.patch_ok() & (M.clear_app - prm["m_c"] > 0) & (M.clear_grasp - prm["m_g"] > 0)
    if not cand.any():
        g = np.where(M.patch_ok(), np.minimum(M.clear_app - prm["m_c"], M.clear_grasp - prm["m_g"]), -np.inf)
        cand = g >= g.max()
    cap = np.minimum(M.frag_cap(), F[-1])
    ratio = L["fstat"][prm["c_r"]] / cap[None]                           # [S, k, tilt]; ≤ 1 = statically holdable
    score, _ = _combine(1.0 - ratio, variant)
    score = np.where(cand, score, -np.inf)
    k, w = np.unravel_index(int(np.argmax(score)), score.shape)
    tj, s_ok = _traj_stage(np.minimum(M.clear_arm, M.clear_obj)[k, w], prm["m_c"])
    si, fi = _b5a_stage(M, L, k, w, tj, s_ok, prm["c_f"], variant)
    return int(k), int(w), int(tj), si, fi


def sep_naive(Mc, Lc, prm, variant="point"):
    """Mc, Lc: scene model and loads built on COMMANDED paths."""
    cand = Mc.patch_ok() & (Mc.clear_app > 0) & (Mc.clear_grasp > 0)
    nofrag = np.isinf(Mc.frag_cap())
    if (cand & nofrag).any():
        cand = cand & nofrag
    elif not cand.any():
        cand = Mc.patch_ok() if Mc.patch_ok().any() else np.ones_like(cand)
    gx = np.array([[Mc.patch[k][w]["cx"] for w in range(Mc.shape[1])] for k in range(Mc.shape[0])])
    score = np.where(cand, -np.abs(gx - Mc.centroid_x), -np.inf)
    k, w = np.unravel_index(int(np.argmax(score)), score.shape)
    tj, s_ok = _traj_stage(Mc.clear_arm[k, w], 0.0)
    si, fi = _b5a_stage(Mc, Lc, k, w, tj, s_ok, prm["c_f"], variant)
    return int(k), int(w), int(tj), si, fi
