"""All Phase 0-C environment parameters in one place (plan_coupled_phase0.md §1, §3b).

Values are the owner decisions of 2026-11-11 (plan §3b; options and measurements in notes/coupled_design_options.md).
Once FROZEN is True nothing in this file, in families.py, in scene.py's sampling or in calibration/profiles_v1.npz
changes: thresholds, grids and generator ranges are never tuned after pilot or full-run results.
scene.py and sweep.py refuse to write pilot or full-run output while FROZEN is False (development runs need --dev and
a seed other than GENERATOR_SEED).
"""
from dataclasses import dataclass, field
from envs.feasibility_carry.env import CarryConfig

FROZEN = False
CONFIG_VERSION = "provisional-2026-11-11"
CALIBRATION_SHA256 = "d4a6ba58e55d393a7bab2c7a950239dfa4682ac1cfa27b2e637933f65b248bbb"   # content hash of calibration/profiles_v1.npz (calibrate.py)

# ------------------------------------------------------------------------------------------------- action grid (720)
GRASP_K = 5                                   # grasp points along the object (family-specific x positions, families.py)
WRIST_TILT_DEG = (0.0, 20.0, -20.0)           # rotation of the gripper about the closing axis (world y) at grasp
TRAJECTORIES = ("direct", "high_arc", "side_detour", "reorient")
S_LEVELS = (0.8, 1.2, 2.0)                    # time scaling of every carry segment
F_LEVELS = (12.0, 20.0, 35.0, 60.0)           # N, gripper force bound (Phase-1 mechanism)


@dataclass
class TrajLib:
    """Carry paths of the pad midpoint, relative to the pick pose. Durations are nominal (s = 1)."""
    z_low: float = 0.06                       # m, lift height of direct / side_detour
    z_high: float = 0.22                      # m, lift height of high_arc
    z_reorient: float = 0.12                  # m, lift height of reorient
    detour_dx: float = 0.12                   # m, lateral offset (+x, away from the robot) of the side_detour via point
    reorient_yaw_deg: float = 90.0            # yaw about the vertical through the pad midpoint, out and back
    reorient_split: tuple = (0.35, 0.65)      # path fractions where the yaw-out ends and the yaw-back starts
    t_lift_low: float = 0.4
    t_lift_high: float = 0.7
    t_lift_reorient: float = 0.5
    t_lateral: float = 0.75                   # direct and high_arc
    t_detour: tuple = (0.55, 0.55)            # the two legs of side_detour
    t_reorient: tuple = (1.5, 0.4, 1.5)       # yaw out, straight, yaw back
    place_clearance: float = 0.004            # m above the pick height at the end of lowering


# ---------------------------------------------------------------------------------------------- hidden properties
# continuous bands inside coarse bins, separated by gaps (same construction as Phase 1, envs/feasibility_carry/objects.py)
BANDS = {
    "mass":     {"light": (0.20, 0.35), "medium": (0.45, 0.70), "heavy": (0.85, 1.20)},      # kg
    "friction": {"slippery": (0.15, 0.25), "normal": (0.35, 0.45)},                          # μ
    "com":      {"minus": (-0.80, -0.35), "centred": (-0.15, 0.15), "plus": (0.35, 0.80)},   # COM position in the family's COM span (−1 … 1)
}
PAYLOAD_FRACTION = 0.5                        # share of the total mass carried by the hidden payload body

# ------------------------------------------------------------------------------------------------- fragile zones
# local contact-force threshold per fragile zone [N]; damage = Σ_zones ∫ max(0, f_zone − f_frag) dt  > D_TOL
F_FRAG = {"tool": {"tip": 25.0}, "bottle": {"rim": 25.0}, "tray": {"lip_minus": 25.0, "lip_plus": 25.0},
          "mug": {"handle": 25.0, "rim": 25.0}}        # owner D3: 25 N on every zone (between F levels 20 and 35)
D_TOL = 0.05                                  # N·s

# ------------------------------------------------------------------------------------------------ scene generator
GENERATOR_SEED = 20261111                     # pilot + full run; development uses other seeds (--dev)
SCENE_RANGES = {
    "pick_xy": ((-0.02, 0.02), (-0.17, -0.13)),
    "goal_xy": ((-0.04, 0.04), (0.14, 0.18)),
    "scale": (0.9, 1.1),                       # isotropic scale of the object's length (x) only
    "p_shelf": 0.6,
    "shelf_edge_x": (0.00, 0.10),              # the shelf board covers x ≥ edge
    "shelf_min_dist": 0.13,                    # owner D7: the board stays ≥ 13 cm from pick and goal along the path (y)
    "shelf_half_y": 0.02,                      # max half width; shrunk to (goal_y − pick_y − 0.26) / 2 when the path is short
    "shelf_bottom_z": (0.10, 0.22),            # above the table
    "n_neighbors": (0, 1, 2, 3),
    "neighbor_x": (-0.16, 0.16), "neighbor_y": (-0.05, 0.07),
    "neighbor_half_xy": (0.015, 0.03), "neighbor_height": (0.04, 0.16),
    "slot_clear_x": (0.004, 0.015),            # clearance between each object end and its end stop
    "slot_block_height": 0.03,
}

# -------------------------------------------------------------------------------------------------- label thresholds
LABELS = {
    "delta_trans": 0.005,        # m, displacement of the grasped material point in the pad plane
    "delta_rot_deg": 8.0,        # rotation of the object relative to the gripper about the closing axis
    "drop_dist": 0.08,           # m, grasped point farther than this from the pad midpoint
    "lost_contact_t": 0.05,      # s, both pads out of contact before the scheduled release
    "f_col": 3.0,                # N, contact-force threshold for held-object and arm collisions
    "t_col": 0.010,              # s, the force must stay above f_col this long
    "place_xy_tol": 0.020,       # m (owner D8)
    "place_tilt_deg": 8.0,
    "place_v_tol": 0.01,         # m/s over the last settle_window
    "place_w_tol": 0.2,          # rad/s
    "settle_window": 0.2,        # s
}


@dataclass
class CoupledConfig(CarryConfig):
    traj: TrajLib = field(default_factory=TrajLib)
    approach_hover: float = 0.12
    approach_durations: tuple = (1.5, 1.5)
    grip_hold: float = 1.0
    post_release_settle: float = 0.6          # s after the fingers have opened (object must be at rest by then)
    release_settle: float = 0.4
    site_to_padmid: float = 0.0036            # m, grip-site offset from the pad midpoint along the approach axis (measured)
    pad_z_min: float = 0.020                  # m, lowest pad-centre height above the table (fingertips reach 14 mm below)
