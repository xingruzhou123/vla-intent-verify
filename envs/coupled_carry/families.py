"""Object families (plan_coupled_phase0.md §1): tool, bottle, tray, mug. PROVISIONAL geometry (config.py header).

Every object is one rigid body made of box geoms. Body frame: x = long axis, y = closing axis of the grasp, z = up,
origin at the centre of the bounding box. The object rests on the table with x along world x and is grasped top-down
with the pads on its ±y faces, at one of K = 5 points along x.

Each geom: (name, role, centre (x, y, z above the object's bottom), half sizes). role ∈ {"body", "fragile:<zone>"}.
Fragile geoms are raised off the table so that resting on it loads no fragile zone.
Each grasp point: (x, pad-centre height above the bottom, grasp width along y).
`scale` stretches x only (lengths and grasp x positions).
Gripper clearances (measured on the robosuite Panda hand, 2026-11-11): the palm's collision mesh starts 27 mm above the
pad centre and spans ±100 mm along the closing axis and ±32 mm along x; the fingertips reach 13 mm below the pad centre.
Hence every pad-centre height is within 22 mm of the highest geom under the palm and at least 20 mm above the table.
"""
import numpy as np

FAMILIES = ("tool", "bottle", "tray", "mug")


def _tool(sc):
    geoms = [("handle", "body", (0.0, 0, 0.020), (0.100 * sc, 0.015, 0.020)),
             ("head", "body", (0.100 * sc, 0, 0.020), (0.020, 0.032, 0.020)),
             ("tip", "fragile:tip", (-0.112 * sc, 0, 0.022), (0.012 * sc, 0.011, 0.012))]
    grasps = [(x * sc, 0.022, 0.030) for x in (-0.06, -0.03, 0.0, 0.03, 0.06)]
    return geoms, grasps, (-0.06 * sc, 0.06 * sc)


def _bottle(sc):
    geoms = [("body", "body", (-0.020 * sc, 0, 0.0225), (0.070 * sc, 0.0225, 0.0225)),
             ("neck", "body", (0.080 * sc, 0, 0.0225), (0.030 * sc, 0.0125, 0.0125)),
             ("rim", "fragile:rim", (0.116 * sc, 0, 0.0225), (0.006 * sc, 0.016, 0.016))]
    grasps = [(x * sc, 0.0245, 0.045) for x in (-0.070, -0.040, -0.010, 0.020)] + [(0.080 * sc, 0.0225, 0.025)]
    return geoms, grasps, (-0.07 * sc, 0.03 * sc)


def _tray(sc):
    geoms = [("plate", "body", (0.0, 0, 0.006), (0.110 * sc, 0.070, 0.006)),
             ("ridge", "body", (0.0, 0, 0.034), (0.090 * sc, 0.012, 0.022)),
             ("lip_minus", "fragile:lip_minus", (-0.114 * sc, 0, 0.016), (0.004 * sc, 0.070, 0.012)),
             ("lip_plus", "fragile:lip_plus", (0.114 * sc, 0, 0.016), (0.004 * sc, 0.070, 0.012))]
    grasps = [(x * sc, 0.040, 0.024) for x in (-0.070, -0.035, 0.0, 0.035, 0.070)]
    return geoms, grasps, (-0.07 * sc, 0.07 * sc)


def _mug(sc):
    geoms = [("body", "body", (-0.020 * sc, 0, 0.038), (0.030 * sc, 0.030, 0.038)),
             ("handle", "fragile:handle", (0.031 * sc, 0, 0.050), (0.021 * sc, 0.006, 0.026)),
             ("rim", "fragile:rim", (-0.020 * sc, 0, 0.080), (0.030 * sc, 0.030, 0.004))]
    grasps = [(x * sc, 0.064, 0.060) for x in (-0.040, -0.020, 0.0)] + [(x * sc, 0.064, 0.012) for x in (0.026, 0.042)]
    return geoms, grasps, (-0.045 * sc, 0.0)


_BUILDERS = {"tool": _tool, "bottle": _bottle, "tray": _tray, "mug": _mug}


def build(family, scale=1.0):
    """Geometry of one object. Returns a dict with geoms and grasps re-expressed relative to the bounding-box centre."""
    geoms, grasps, com_span = _BUILDERS[family](float(scale))
    lo = np.min([np.array(c) - np.array(h) for _, _, c, h in geoms], axis=0)
    hi = np.max([np.array(c) + np.array(h) for _, _, c, h in geoms], axis=0)
    centre, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
    assert abs(lo[2]) < 1e-9, "the lowest geom must sit at z = 0"
    gx = [g[0] for g in grasps]
    return {
        "family": family, "scale": float(scale),
        "half": half.tolist(), "centre": centre.tolist(),
        "geoms": [{"name": n, "role": r, "pos": (np.array(c) - centre).tolist(), "half": list(map(float, h))} for n, r, c, h in geoms],
        # grasp points in the body frame (origin = bounding-box centre): x, y = 0, z
        "grasps": [{"pos": [x - centre[0], 0.0, z - centre[2]], "z_above_bottom": float(z), "width": float(w)} for x, z, w in grasps],
        "grasp_span": [min(gx), max(gx)],          # in builder coordinates (x measured from the family's reference origin)
        "com_span": list(com_span),                # builder coordinates; inside the resting support so the object does not tip
        "ref_x_in_body": float(-centre[0]),         # body-frame x of the family's reference origin
        "zones": sorted({r.split(":")[1] for _, r, _, _ in geoms if r.startswith("fragile:")}),
    }


def com_target_x(geom, com_frac):
    """Body-frame x of the true centre of mass: the middle of the family's COM span plus com_frac × its half length.
    The COM span is the graspable span, cut back where needed to stay inside the resting support (bottle, mug)."""
    lo, hi = geom["com_span"]
    return geom["ref_x_in_body"] + 0.5 * (lo + hi) + com_frac * 0.5 * (hi - lo)
