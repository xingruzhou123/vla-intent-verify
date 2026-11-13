"""CoupledCarry environment (plan_coupled_phase0.md §1). Built on the Phase-1 FeasibilityCarry env, which is imported,
not modified: the force-limited gripper (actuator `forcerange` = F with the finger target ramped past the joint range),
the per-substep contact-force record, and the full-state save / restore at the pre-contact branch point are reused.

What is new:
- Object: one rigid body of box geoms from families.py (tool, bottle, tray, mug), long axis along world x, with a hidden
  payload: total mass, centre of mass shifted along x and the matching inertia tensor are written as an explicit
  <inertial> element before compilation (equivalent to a point payload rigidly fixed inside a uniform shell). Fragile zones are separate geoms.
- Scene: static obstacles (shelf board, neighbour boxes) and the two end stops of the placement slot.
- Action = (grasp point k, wrist tilt, trajectory, s, F). The branch point is the pre-contact state after the approach
  for one (k, tilt); every (trajectory, s, F) branch restores it.
- Pose targets are given for the pad midpoint; orientation changes (tilt, yaw reorientation) rotate about it.
- Extra record columns: force on each fragile zone, object–obstacle, object–table, robot–obstacle, robot–table contact
  forces, object linear and angular velocity.
"""
from dataclasses import asdict
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as Rot, Slerp
from robosuite.models.arenas import TableArena
from robosuite.models.objects import CompositeObject
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.mjcf_utils import new_geom, array_to_string
import robosuite.utils.transform_utils as T
from envs.feasibility_carry.env import FeasibilityCarry, GRASP_MAT, PH, _minjerk
from . import config as C
from . import families

EXTRA_COLS = ["f_frag0", "f_frag1", "f_obj_obs", "f_obj_table", "f_arm_obs", "f_arm_table",
              "obj_vx", "obj_vy", "obj_vz", "obj_wx", "obj_wy", "obj_wz",
              # diagnostics added 2026-11-13 (owner requirement 6); no label reads them:
              "f_fragpad0", "f_fragpad1",      # zone load from the finger geom that loads it most (pinch)
              "f_fragoth0", "f_fragoth1",      # zone load from the non-finger geom that loads it most (impact)
              "pen_obj_pad", "pen_obj_env", "pen_arm_env"]   # largest penetration depth [m]: object–finger, object–obstacle/table, robot–obstacle/table


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def payload_inertial(geoms, mass, com_x, payload_fraction):
    """Inertial parameters of the object with its hidden payload, in the body frame.
    Shell: the box geoms with one uniform density (overlaps counted twice, as MuJoCo does), rescaled to (1 − ρ)·mass.
    Payload: a point mass ρ·mass on the line through the shell COM along body x, placed so that the total COM is at
    x = com_x. Returns (mass, com, full inertia about the COM as a 3×3 matrix, payload position, shell COM)."""
    vol = np.array([8.0 * np.prod(g["half"]) for g in geoms])
    cen = np.array([g["pos"] for g in geoms])
    ms, mp = (1.0 - payload_fraction) * mass, payload_fraction * mass
    mi = ms * vol / vol.sum()
    p0 = (mi[:, None] * cen).sum(axis=0) / ms
    p = np.array([com_x, p0[1], p0[2]])
    xp = p0 + (p - p0) * mass / mp
    I = np.zeros((3, 3))
    for m_i, c, g in zip(mi, cen, geoms):
        hx, hy, hz = g["half"]
        I += np.diag([hy * hy + hz * hz, hx * hx + hz * hz, hx * hx + hy * hy]) * m_i / 3.0
        r = c - p
        I += m_i * (float(r @ r) * np.eye(3) - np.outer(r, r))
    r = xp - p
    I += mp * (float(r @ r) * np.eye(3) - np.outer(r, r))
    return float(mass), p, I, xp, p0


class CoupledCarry(FeasibilityCarry):
    SAMPLE_COLS = FeasibilityCarry.SAMPLE_COLS + EXTRA_COLS

    def __init__(self, scene, cfg: C.CoupledConfig = None, seed: int = 0):
        self.scene = scene
        self.geom = families.build(scene["family"], scene["scale"])
        self._v6b = np.zeros(6)
        self.cmd_log = None            # optional list: (time at command, commanded pad midpoint xyz, commanded quaternion wxyz)
        super().__init__(cfg or C.CoupledConfig(), seed=seed)

    # ------------------------------------------------------------------ model
    def _load_model(self):
        # SingleArmEnv._load_model (skipping FeasibilityCarry's box object)
        super(FeasibilityCarry, self)._load_model()
        xpos = self.robots[0].robot_model.base_xpos_offset["table"](self.table_full_size[0])
        self.robots[0].robot_model.set_base_xpos(xpos)
        arena = TableArena(table_full_size=self.table_full_size, table_friction=(1, 0.005, 0.0001), table_offset=self.table_offset)
        arena.set_origin([0, 0, 0])
        zt = float(self.table_offset[2])
        colors = {"slot": "0.3 0.3 0.3 1", "shelf": "0.55 0.4 0.25 1", "neighbor": "0.3 0.6 0.3 1"}
        for o in self.scene["obstacles"]:
            arena.worldbody.append(new_geom(name=f"obs_{o['name']}", type="box", size=list(o["half"]),
                                            pos=[o["pos"][0], o["pos"][1], zt + o["pos"][2]], rgba=colors[o["kind"]],
                                            friction="1 0.005 0.0001", group=0))
        g = self.geom
        mu = self.scene["hidden"]["mu"]
        n = len(g["geoms"])
        self.obj = CompositeObject(
            name="obj", total_size=g["half"], geom_types=["box"] * n, geom_sizes=[x["half"] for x in g["geoms"]],
            geom_locations=[x["pos"] for x in g["geoms"]], geom_names=[x["name"] for x in g["geoms"]],
            geom_rgbas=[[0.85, 0.2, 0.2, 1] if x["role"].startswith("fragile") else [0.2, 0.5, 0.9, 1] for x in g["geoms"]],
            geom_frictions=[[mu, 0.005, 0.0001]] * n, density=500.0, solref=tuple(self.cfg.obj_solref),
            locations_relative_to_center=True, obj_types="all")
        # hidden payload: explicit inertial element, written before compilation. (Editing body_ipos / body_iquat after
        # compilation — the Phase-1 method — misplaces MuJoCo's per-body bounding-volume tree for a multi-geom body:
        # the pads then pass through one end of the object without contact. Found 2026-11-11.)
        h = self.scene["hidden"]
        self.com_x = families.com_target_x(g, h["com_frac"])
        self._inertial = payload_inertial(g["geoms"], h["mass"], self.com_x, C.PAYLOAD_FRACTION)
        mass, com, I, _, _ = self._inertial
        root = self.obj.get_obj()
        for el in root.findall("inertial"):
            root.remove(el)
        root.insert(0, ET.Element("inertial", {
            "pos": array_to_string(com), "mass": repr(mass),
            "fullinertia": array_to_string([I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]])}))
        self.model = ManipulationTask(mujoco_arena=arena, mujoco_robots=[r.robot_model for r in self.robots], mujoco_objects=self.obj)

    def _setup_references(self):
        super(FeasibilityCarry, self)._setup_references()
        m = self.sim.model
        mm = m._model
        self.obj_bid = m.body_name2id(self.obj.root_body)
        self.obj_gids = [m.geom_name2id(gn) for gn in self.obj.contact_geoms]
        r = self.robots[0]
        gi = r.gripper.important_geoms
        self.left_gids = [m.geom_name2id(nm) for nm in gi["left_finger"]]
        self.right_gids = [m.geom_name2id(nm) for nm in gi["right_finger"]]
        self.pad_gids = [m.geom_name2id(r.gripper.naming_prefix + "finger1_pad_collision"),
                         m.geom_name2id(r.gripper.naming_prefix + "finger2_pad_collision")]
        self.table_gid = m.geom_name2id("table_collision")
        self.finger_qpos_idx = list(r._ref_gripper_joint_pos_indexes)
        self.grip_act_idx = list(r._ref_joint_gripper_actuator_indexes)
        self.eef_sid = m.site_name2id(r.gripper.important_sites["grip_site"])
        self._obj_gids_set = set(self.obj_gids)
        self._left_set, self._right_set = set(self.left_gids), set(self.right_gids)
        names = [mm.geom(i).name for i in range(mm.ngeom)]
        self._obs_set = {i for i, nm in enumerate(names) if nm.startswith("obs_")}
        self.obs_names = {i: names[i][4:] for i in self._obs_set}
        self._robot_set = {i for i, nm in enumerate(names)
                           if (nm.startswith("robot0_") or nm.startswith("gripper0_")) and mm.geom_contype[i] != 0}
        zone_of = {x["name"]: x["role"].split(":")[1] for x in self.geom["geoms"] if x["role"].startswith("fragile:")}
        self.zones = list(self.geom["zones"])
        assert len(self.zones) <= 2
        self._zone_idx = {}
        for gid in self.obj_gids:
            short = names[gid].replace(self.obj.naming_prefix, "").replace("_col", "")
            for gname, z in zone_of.items():
                if short == gname or names[gid].endswith(gname):
                    self._zone_idx[gid] = self.zones.index(z)
        assert len(set(self._zone_idx.values())) == len(self.zones), f"fragile geoms not found: {names} {self._zone_idx}"
        self._apply_model_params()

    def _apply_model_params(self):
        m = self.sim.model
        mu = self.scene["hidden"]["mu"] * self._perturb["mu_scale"]
        for gid in self.obj_gids:
            m.geom_priority[gid] = 1
            m.geom_friction[gid, 0] = mu
            m.geom_solref[gid] = list(self.cfg.obj_solref)
        for a in self.grip_act_idx:
            m.actuator_ctrlrange[a] = [-0.3, 0.3]
        self.set_grip_force(self._grip_F)

    def _reset_internal(self):
        super(FeasibilityCarry, self)._reset_internal()
        x, y = self.scene["pick_xy"]
        dx, dy = self._perturb["dxy"]
        pos = [self.table_offset[0] + x + dx, self.table_offset[1] + y + dy, self.table_offset[2] + self.geom["half"][2] + 0.001]
        quat = T.convert_quat(T.mat2quat(rot_z(self._perturb["dyaw"])), to="wxyz")
        self.sim.data.set_joint_qpos(self.obj.joints[0], np.concatenate([pos, quat]))
        self._grip_mode = "open"
        self._grip_F = self.cfg.grip_open_force
        self._phase = PH["approach"]
        self._apply_model_params()

    # ------------------------------------------------------------ measurement
    def contact_extras(self):
        """Fragile-zone loads and collision forces, from constraint forces (normal component).
        Zone load = the largest total normal force that any single other geom exerts on the zone's geoms (a pinch with
        F per pad loads the zone with F, not 2F)."""
        d, m = self.sim.data._data, self.sim.model._model
        frag = [{}, {}]
        f_oo = f_ot = f_ao = f_at = 0.0
        pen = [0.0, 0.0, 0.0]
        f6 = self._f6
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = c.geom1, c.geom2
            o1, o2 = g1 in self._obj_gids_set, g2 in self._obj_gids_set
            r1, r2 = g1 in self._robot_set, g2 in self._robot_set
            if not (o1 or o2 or r1 or r2):
                continue
            env_other = (g1 in self._obs_set or g2 in self._obs_set or g1 == self.table_gid or g2 == self.table_gid)
            j = (0 if (r1 or r2) else 1 if env_other else None) if (o1 or o2) else (2 if env_other else None)
            if j is not None:
                pen[j] = max(pen[j], -float(c.dist))
            mujoco.mj_contactForce(m, d, i, f6)
            fn = abs(float(f6[0]))
            if o1 or o2:
                og, other = (g1, g2) if o1 else (g2, g1)
                z = self._zone_idx.get(og)
                if z is not None:
                    frag[z][other] = frag[z].get(other, 0.0) + fn
                if other in self._obs_set:
                    f_oo += fn
                elif other == self.table_gid:
                    f_ot += fn
            else:
                other = g2 if r1 else g1
                if other in self._obs_set:
                    f_ao += fn
                elif other == self.table_gid:
                    f_at += fn
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, self.obj_bid, self._v6b, 0)
        zl = [max(f.values()) if f else 0.0 for f in frag]
        fing = self._left_set | self._right_set
        zp = [max([v for g, v in f.items() if g in fing], default=0.0) for f in frag]
        zo = [max([v for g, v in f.items() if g not in fing], default=0.0) for f in frag]
        return [zl[0], zl[1], f_oo, f_ot, f_ao, f_at, *self._v6b[3:], *self._v6b[:3], *zp, *zo, *pen]

    def sample(self):
        return np.concatenate([super().sample(), self.contact_extras()])

    # --------------------------------------------------------------- motion
    def site_pos(self, padmid, mat):
        return np.asarray(padmid) + mat @ np.array([0.0, 0.0, self.cfg.site_to_padmid])

    def move_pose(self, p_from, p_to, m_from, m_to, duration, rec=None):
        """Min-jerk move of the pad midpoint from p_from to p_to with the orientation slerped from m_from to m_to."""
        n = max(1, int(round(duration * self.cfg.control_freq)))
        same = np.allclose(m_from, m_to)
        sl = None if same else Slerp([0.0, 1.0], Rot.from_matrix(np.stack([m_from, m_to])))
        for k in range(1, n + 1):
            a = float(_minjerk(k / self.cfg.control_freq, duration))
            mat = m_to if same else sl([a]).as_matrix()[0]
            if self.cmd_log is not None:
                self.cmd_log.append((self.sim.data.time, *(p_from + (p_to - p_from) * a), *T.convert_quat(T.mat2quat(mat), to="wxyz")))
            self.run_step(self.site_pos(p_from + (p_to - p_from) * a, mat), mat, rec)

    def hold_pose(self, padmid, mat, duration, rec=None):
        self.hold(self.site_pos(padmid, mat), mat, duration, rec)

    def grasp_mat(self, tilt_deg):
        return rot_y(np.radians(tilt_deg)) @ GRASP_MAT

    def grasp_point_world(self, k):
        op, oq = self.obj_pose()
        Ro = Rot.from_quat([oq[1], oq[2], oq[3], oq[0]]).as_matrix()
        gp = self.geom["grasps"][k]
        p = op + Ro @ np.array(gp["pos"])
        zmin = self.table_offset[2] + self.cfg.pad_z_min
        p[2] = max(p[2], zmin)
        return p

    def approach(self, k, tilt_deg, rec=None):
        """Home → hover above grasp point k along the tilted approach axis → descend → settle. Ends at the branch point.
        Returns (pad-midpoint target, orientation)."""
        self._grip_mode = "open"
        self._phase = PH["approach"]
        self.set_grip_force(self.cfg.grip_open_force)
        p0s, m0 = self.eef_pose()
        p0 = p0s - m0 @ np.array([0.0, 0.0, self.cfg.site_to_padmid])
        mat = self.grasp_mat(tilt_deg)
        gp = self.grasp_point_world(k)
        hover = gp - mat[:, 2] * self.cfg.approach_hover            # back off along the approach axis (eef z)
        self.move_pose(p0, hover, m0, mat, self.cfg.approach_durations[0], rec)
        self.move_pose(hover, gp, mat, mat, self.cfg.approach_durations[1], rec)
        self.hold_pose(gp, mat, self.cfg.approach_settle, rec)
        return gp, mat

    def grasp(self, F, rec):
        out = super().grasp(F, rec)
        return out

    def carry_segments(self, traj, p0, mat, goal_delta):
        """List of (phase, p_from, p_to, m_from, m_to, nominal duration) for the pad midpoint."""
        L = self.cfg.traj
        g = p0 + np.array([goal_delta[0], goal_delta[1], L.place_clearance])
        if traj in ("direct", "high_arc"):
            z, tl = (L.z_low, L.t_lift_low) if traj == "direct" else (L.z_high, L.t_lift_high)
            a, b = p0 + [0, 0, z], np.array([g[0], g[1], p0[2] + z])
            return [("lift", p0, a, mat, mat, tl), ("lateral", a, b, mat, mat, L.t_lateral), ("lower", b, g, mat, mat, tl)]
        if traj == "side_detour":
            a, b = p0 + [0, 0, L.z_low], np.array([g[0], g[1], p0[2] + L.z_low])
            via = 0.5 * (a + b) + [L.detour_dx, 0, 0]
            return [("lift", p0, a, mat, mat, L.t_lift_low), ("lateral", a, via, mat, mat, L.t_detour[0]),
                    ("lateral", via, b, mat, mat, L.t_detour[1]), ("lower", b, g, mat, mat, L.t_lift_low)]
        if traj == "reorient":
            a, b = p0 + [0, 0, L.z_reorient], np.array([g[0], g[1], p0[2] + L.z_reorient])
            m1, m2 = a + (b - a) * L.reorient_split[0], a + (b - a) * L.reorient_split[1]
            yawed = rot_z(np.radians(L.reorient_yaw_deg)) @ mat
            return [("lift", p0, a, mat, mat, L.t_lift_reorient), ("lateral", a, m1, mat, yawed, L.t_reorient[0]),
                    ("lateral", m1, m2, yawed, yawed, L.t_reorient[1]), ("lateral", m2, b, yawed, mat, L.t_reorient[2]),
                    ("lower", b, g, mat, mat, L.t_lift_reorient)]
        raise ValueError(traj)

    def T_carry_nominal(self, traj):
        z = np.zeros(3)
        return float(sum(seg[5] for seg in self.carry_segments(traj, z, GRASP_MAT, (0.0, 0.3))))

    def carry(self, traj, s, p0, mat, rec):
        """Execute one library trajectory with every segment duration multiplied by s. Returns the final pad-midpoint target."""
        goal_delta = np.array(self.scene["goal_xy"]) - np.array(self.scene["pick_xy"])
        segs = self.carry_segments(traj, np.asarray(p0, float), mat, goal_delta)
        for ph, a, b, ma, mb, dur in segs:
            self._phase = PH[ph]
            self.move_pose(np.asarray(a, float), np.asarray(b, float), ma, mb, dur * s, rec)
        self._phase = PH["settle"]
        self.hold_pose(segs[-1][2], mat, self.cfg.lower_settle, rec)
        return np.asarray(segs[-1][2], float)

    def release(self, padmid, mat, rec):
        self._grip_mode = "open"
        self._phase = PH["release"]
        self.set_grip_force(self.cfg.grip_open_force)
        self.hold_pose(padmid, mat, self.cfg.release_settle + self.cfg.post_release_settle, rec)

    def goal_pos(self):
        """Goal position of the body origin (bounding-box centre) at rest in the slot."""
        gx, gy = self.scene["goal_xy"]
        return np.array([self.table_offset[0] + gx, self.table_offset[1] + gy, self.table_offset[2] + self.geom["half"][2]])

    def config_dict(self):
        return asdict(self.cfg)
