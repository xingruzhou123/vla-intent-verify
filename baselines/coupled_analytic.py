"""Analytic / quasi-static evaluators for the coupled grasp–trajectory grid (plan_coupled_phase0.md §3, §3a, §3b).

No simulator rollout is used. Inputs: the observable scene (object geometry, grasp points, obstacles, pick, goal), the
gripper geometry, the frozen reference-payload motion profiles (realized.py) or the commanded paths, and a set of
candidate hidden-property values (mass, μ, COM x). Specification: notes/coupled_policies_spec.md.

Per scene, `SceneModel` computes once (property-independent):
  patch[k, tilt]        pad contact patch on the object's side face: centroid, extent, share on each fragile zone
  clear_grasp[k, tilt]  hand box vs object at the grasp pose
  clear_app[k, tilt]    hand, link 6 and open pads vs obstacles and table along the commanded approach
  clear_arm[k, tilt, traj, s], clear_obj[k, tilt, traj, s]   gripper / attached object vs obstacles and table in the carry
and, for property samples, `loads(props)`:
  u[c_r, S, k, tilt, traj, s, F]   limit-surface use  sqrt((f_t / μN)² + (M_grasp-axis / (μ N c_r r_patch))²), max over time
  v[S, k, tilt, traj, s, F]        moment about the pad-plane axes / (2F · patch extent), max over time
  nx[S, k, tilt, traj, s]          peak |force along the closing axis|
  b5a[S, tilt, traj, s]            translational Coulomb requirement  max_t ( m f_t / 2μ + m |a_closing| / 2 )  (no COM, no rotation)
  fstat[c_r, S, k, tilt]           static force requirement with the gravity torque about the grasp axis
Clearances are separating-axis gaps [m] (negative = overlap).
"""
import itertools
import numpy as np
from scipy.spatial.transform import Rotation as Rot, Slerp
from envs.coupled_carry import config as C, families
from envs.coupled_carry.env import payload_inertial, rot_y, rot_z
from envs.coupled_carry.realized import scene_motion

G = 9.81
GRASP_MAT = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
# gripper geometry in the gripper frame, origin at the pad midpoint (x closing, z = approach direction): the collision
# meshes of the Panda hand and of link 6, each cut into slabs and boxed (baselines/panda_hand_boxes.json, measured on the
# robosuite model at a top-down grasp pose, 2026-11-13). Link 6 is treated as rigid with the gripper; links ≤ 5 are not modelled.
import json as _json, pathlib as _pl
_B = _json.loads((_pl.Path(__file__).parent / "panda_hand_boxes.json").read_text())
HAND_BOXES = [(np.array(lo), np.array(hi)) for lo, hi in _B["gripper0_hand_collision"]]
LINK6_BOXES = [(np.array(lo), np.array(hi)) for lo, hi in _B["robot0_link6_collision"]]
PAD_HALF = np.array([0.004, 0.008, 0.008])
PAD_OPEN_X = 0.043
HOME_P = np.array([-0.10277, 0.0, 0.21104])                 # pad midpoint at reset, relative to the table-top centre
HOME_M = np.array([[-5e-4, 0.9919, 0.1269], [1.0, 5e-4, 0.0], [-1e-4, 0.1269, -0.9919]])
CR_GRID = (1.0, 0.5, 0.75, 1.5, 2.5)
TRAJ_ORDER = (0, 2, 3, 1)                                    # by commanded path length: direct, side_detour, reorient, high_arc
CFG = C.CoupledConfig()


def _minjerk(x):
    return 10 * x ** 3 - 15 * x ** 4 + 6 * x ** 5


def sat_gap(c, R, h, cb, hb):
    """Separating-axis gap between oriented boxes (centres c [T,3], axes = columns of R [T,3,3], half sizes h) and one
    axis-aligned box (cb, hb). Returns [T]: > 0 separated (lower bound of the distance), < 0 overlapping."""
    d = cb - c                                                           # [T,3]
    best = np.full(len(c), -np.inf)
    absR = np.abs(R)
    # world axes
    g = np.abs(d) - hb - (absR * h).sum(axis=2)                          # [T,3]
    best = np.maximum(best, g.max(axis=1))
    # box axes
    g = np.abs(np.einsum("tij,ti->tj", R, d)) - h - np.einsum("tij,i->tj", absR, hb)
    best = np.maximum(best, g.max(axis=1))
    # cross products
    for i in range(3):
        e = np.zeros(3); e[i] = 1.0
        for j in range(3):
            ax = np.cross(e, R[:, :, j])                                 # [T,3]
            n = np.linalg.norm(ax, axis=1)
            ok = n > 1e-6
            axn = ax / np.where(ok, n, 1.0)[:, None]
            ra = np.abs(axn) @ hb
            rb = (np.abs(np.einsum("ti,tik->tk", axn, R)) * h).sum(axis=1)
            g = np.abs((axn * d).sum(axis=1)) - ra - rb
            best = np.where(ok, np.maximum(best, g), best)
    return best


def box_min_z(c, R, h):
    return c[:, 2] - (np.abs(R[:, 2, :]) * h).sum(axis=1)


class SceneModel:
    def __init__(self, scene, profiles, commanded=False, stride=2):
        self.scene, self.commanded = scene, commanded
        g = self.geom = families.build(scene["family"], scene["scale"])
        self.pick = np.array([scene["pick_xy"][0], scene["pick_xy"][1], g["half"][2] + 0.001])     # body origin at rest
        self.goal_delta = np.array(scene["goal_xy"]) - np.array(scene["pick_xy"])
        self.obst = [(np.array(o["pos"], float), np.array(o["half"], float)) for o in scene["obstacles"]]
        self.gc = np.array([x["pos"] for x in g["geoms"]]); self.gh = np.array([x["half"] for x in g["geoms"]])
        self.zone_of = [g["zones"].index(x["role"].split(":")[1]) if x["role"].startswith("fragile:") else -1 for x in g["geoms"]]
        self.f_frag = np.array([scene["f_frag"][z] for z in g["zones"]])
        vol = self.gh.prod(axis=1)
        self.centroid_x = float((vol * self.gc[:, 0]).sum() / vol.sum())                           # uniform-density estimate
        self.shell_com = payload_inertial(g["geoms"], 1.0, 0.0, C.PAYLOAD_FRACTION)[4]
        nk, nw, nt, ns = C.GRASP_K, len(C.WRIST_TILT_DEG), len(C.TRAJECTORIES), len(C.S_LEVELS)
        self.shape = (nk, nw, nt, ns, len(C.F_LEVELS))
        self.motion = {(tj, si, ti): self._sub(scene_motion(profiles[f"t{tj}_s{si}_w{ti}"], self.goal_delta, commanded), stride)
                       for tj in range(nt) for si in range(ns) for ti in range(nw)}
        self.patch = [[self._patch(k, ti) for ti in range(nw)] for k in range(nk)]
        self.clear_grasp, self.clear_app = np.zeros((nk, nw)), np.zeros((nk, nw))
        self.clear_arm, self.clear_obj = np.zeros((nk, nw, nt, ns)), np.zeros((nk, nw, nt, ns))
        for k, ti in itertools.product(range(nk), range(nw)):
            self._static_clear(k, ti)
            for tj, si in itertools.product(range(nt), range(ns)):
                self._carry_clear(k, ti, tj, si)

    @staticmethod
    def _sub(m, stride):
        return {k: v[::stride] for k, v in m.items()}

    # ------------------------------------------------------------------ grasp geometry
    def grasp_point(self, k):
        gp = self.pick + np.array(self.geom["grasps"][k]["pos"])
        gp[2] = max(gp[2], CFG.pad_z_min)
        return gp

    def _patch(self, k, ti, n=13):
        """Pad face (16 × 16 mm, rotated by the wrist tilt) against the object's side faces, in body x–z coordinates."""
        tilt = np.radians(C.WRIST_TILT_DEG[ti])
        g0 = self.grasp_point(k) - self.pick                                   # body coordinates of the pad centre
        ey, ez = np.array([np.cos(tilt), -np.sin(tilt)]), np.array([-np.sin(tilt), -np.cos(tilt)])   # gripper y, z in body (x, z)
        uu = np.linspace(-PAD_HALF[1], PAD_HALF[1], n)
        pts = np.array([[g0[0], g0[2]] + u * ey + v * ez for u in uu for v in uu])
        inside = (np.abs(pts[:, None, 0] - self.gc[None, :, 0]) <= self.gh[None, :, 0]) & (np.abs(pts[:, None, 1] - self.gc[None, :, 2]) <= self.gh[None, :, 2])
        hy = np.where(inside, self.gh[None, :, 1], -1.0)
        if not inside.any():
            return {"ok": False, "half_w": 0.02, "cx": g0[0], "cz": g0[2], "r_ext": 1e-3, "rho": np.zeros(len(self.f_frag))}
        w = hy.max()
        sel = hy >= w - 5e-4                                                    # [points, geoms] touching the pad
        on = sel.any(axis=1)
        P = pts[on]
        cen = P.mean(axis=0)
        rho = np.zeros(len(self.f_frag))
        owner = np.argmax(sel[on], axis=1)
        for z in range(len(rho)):
            rho[z] = np.mean([self.zone_of[o] == z for o in owner])
        return {"ok": True, "half_w": float(w), "cx": float(cen[0]), "cz": float(cen[1]), "frac": float(on.mean()),
                "r_ext": float(max(np.linalg.norm(P - cen, axis=1).max(), 1e-3)), "rho": rho}

    def grasp_mat(self, ti):
        return rot_y(np.radians(C.WRIST_TILT_DEG[ti])) @ GRASP_MAT

    def _arm_boxes(self, half_w, opened):
        out = [(0.5 * (lo + hi), 0.5 * (hi - lo)) for lo, hi in HAND_BOXES + LINK6_BOXES]
        x = PAD_OPEN_X if opened else half_w + PAD_HALF[0]
        return out + [(np.array([sx * x, 0.0, 0.0]), PAD_HALF) for sx in (-1, 1)]

    def _env_gap(self, c, R, h, table=True):
        g = np.full(len(c), np.inf)
        for cb, hb in self.obst:
            g = np.minimum(g, sat_gap(c, R, h, cb, hb))
        if table:
            g = np.minimum(g, box_min_z(c, R, h))
        return g

    def _static_clear(self, k, ti):
        gp, mat, pa = self.grasp_point(k), self.grasp_mat(ti), self.patch[k][ti]
        # hand box vs the object's geoms at the grasp pose
        self.clear_grasp[k, ti] = min(float(sat_gap((gp + mat @ (0.5 * (lo + hi)))[None], mat[None], 0.5 * (hi - lo), self.pick + gc, gh)[0])
                                      for lo, hi in HAND_BOXES for gc, gh in zip(self.gc, self.gh))
        # commanded approach: home → hover → grasp point (20 Hz command points)
        hover = gp - mat[:, 2] * CFG.approach_hover
        n = int(round(CFG.approach_durations[0] * CFG.control_freq))
        a = _minjerk(np.arange(1, n + 1) / n)
        sl = Slerp([0.0, 1.0], Rot.from_matrix(np.stack([HOME_M, mat])))
        P = np.concatenate([HOME_P + np.outer(a, hover - HOME_P), hover + np.outer(a, gp - hover)])
        Rm = np.concatenate([sl(a).as_matrix(), np.repeat(mat[None], n, axis=0)])
        gmin = np.inf
        for bc, bh in self._arm_boxes(pa["half_w"], True):
            gmin = min(gmin, float(self._env_gap(P + np.einsum("tij,j->ti", Rm, bc), Rm, bh).min()))
        self.clear_app[k, ti] = gmin

    def _poses(self, k, ti, tj, si):
        m = self.motion[(tj, si, ti)]
        Rg = Rot.from_quat(m["quat"][:, [1, 2, 3, 0]]).as_matrix()            # gripper orientation, world
        Ro = np.einsum("tij,kj->tik", Rg, Rg[0])                              # object rotation since the lift start
        pm = self.grasp_point(k) + m["p"]
        return m, Rg, Ro, pm

    def _carry_clear(self, k, ti, tj, si):
        m, Rg, Ro, pm = self._poses(k, ti, tj, si)
        pa = self.patch[k][ti]
        g_arm = np.inf
        for bc, bh in self._arm_boxes(pa["half_w"], False):
            g_arm = min(g_arm, float(self._env_gap(pm + np.einsum("tij,j->ti", Rg, bc), Rg, bh).min()))
        self.clear_arm[k, ti, tj, si] = g_arm
        off = self.pick - self.grasp_point(k)                                  # body origin relative to the pad midpoint at lift start
        lat = m["phase"] == 4
        g_obj = np.inf
        for gc, gh in zip(self.gc, self.gh):
            c = pm + np.einsum("tij,j->ti", Ro, off + gc)
            g_obj = min(g_obj, float(self._env_gap(c, Ro, gh, table=False).min()))
            if lat.any():
                g_obj = min(g_obj, float(box_min_z(c[lat], Ro[lat], gh).min()))
        self.clear_obj[k, ti, tj, si] = g_obj

    # ------------------------------------------------------------------ loads
    def loads(self, props):
        """props: array [S, 3] of (mass, μ, COM x in the body frame)."""
        props = np.atleast_2d(np.asarray(props, float))
        S = len(props)
        nk, nw, nt, ns, nf = self.shape
        F = np.array(C.F_LEVELS)
        m_, mu_, cx_ = props[:, 0], props[:, 1], props[:, 2]
        Ib = np.array([payload_inertial(self.geom["geoms"], m, cx, C.PAYLOAD_FRACTION)[2] for m, _, cx in props])   # [S,3,3] body frame
        u = np.zeros((len(CR_GRID), S, nk, nw, nt, ns, nf)); v = np.zeros((S, nk, nw, nt, ns, nf))
        nx = np.zeros((S, nk, nw, nt, ns)); b5a = np.zeros((S, nw, nt, ns)); fstat = np.zeros((len(CR_GRID), S, nk, nw))
        gz = np.array([0.0, 0.0, G])
        for ti, tj, si in itertools.product(range(nw), range(nt), range(ns)):
            m = self.motion[(tj, si, ti)]
            Rg = Rot.from_quat(m["quat"][:, [1, 2, 3, 0]]).as_matrix()
            Ro = np.einsum("tij,kj->tik", Rg, Rg[0])
            a, w, al = m["a"], m["w"], m["alpha"]
            fg = np.einsum("tji,tj->ti", Rg, a + gz)                           # specific force in the gripper frame (pad acceleration only)
            ft, fx = np.linalg.norm(fg[:, 1:], axis=1), np.abs(fg[:, 0])
            b5a[:, ti, tj, si] = (m_[:, None] * ft[None] / (2 * mu_[:, None]) + m_[:, None] * fx[None] / 2).max(axis=1)
            Iw_al = np.einsum("tij,sjk,tlk,tl->sti", Ro, Ib, Ro, al)           # I_world · α  [S,T,3]
            for k in range(nk):
                pa = self.patch[k][ti]
                rb = np.stack([cx_ - pa["cx"], np.full(S, self.shell_com[1]), np.full(S, self.shell_com[2] - pa["cz"])], axis=1)   # COM − patch centroid, body [S,3]
                r = np.einsum("tij,sj->sti", Ro, rb)                           # [S,T,3] world
                acom = a[None] + np.cross(al[None], r) + np.cross(w[None], np.cross(w[None], r))
                Freq = m_[:, None, None] * (acom + gz)                         # force the pads must supply
                Mreq = np.cross(r, Freq) + Iw_al
                Fg = np.einsum("tji,stj->sti", Rg, Freq); Mg = np.einsum("tji,stj->sti", Rg, Mreq)
                ftan = np.linalg.norm(Fg[:, :, 1:], axis=2); fn = np.abs(Fg[:, :, 0])
                nx[:, k, ti, tj, si] = fn.max(axis=1)
                N = np.maximum(2 * F[None, None, :] - fn[:, :, None], 1e-6)   # [S,T,F]
                A = ftan[:, :, None] / (mu_[:, None, None] * N)
                B = np.abs(Mg[:, :, 0])[:, :, None] / (mu_[:, None, None] * N * pa["r_ext"])
                for ci, cr in enumerate(CR_GRID):
                    u[ci, :, k, ti, tj, si, :] = np.sqrt(A ** 2 + (B / cr) ** 2).max(axis=1)
                v[:, k, ti, tj, si, :] = (np.linalg.norm(Mg[:, :, 1:], axis=2)[:, :, None] / (2 * F[None, None, :] * pa["r_ext"])).max(axis=1)
        for k, ti in itertools.product(range(nk), range(nw)):
            pa = self.patch[k][ti]
            d = np.abs(cx_ - pa["cx"])
            for ci, cr in enumerate(CR_GRID):
                fstat[ci, :, k, ti] = np.sqrt((m_ * G) ** 2 + (m_ * G * d / (cr * pa["r_ext"])) ** 2) / (2 * mu_)
        return {"u": u, "v": v, "nx": nx, "b5a": b5a, "fstat": fstat}

    # ------------------------------------------------------------------ shared pieces
    def frag_cap(self):
        """[k, tilt]: largest pad force that keeps every touched fragile zone below its threshold (inf if none touched)."""
        cap = np.full(self.shape[:2], np.inf)
        for k, ti in itertools.product(range(self.shape[0]), range(self.shape[1])):
            rho = self.patch[k][ti]["rho"]
            for z, r in enumerate(rho):
                if r > 0:
                    cap[k, ti] = min(cap[k, ti], self.f_frag[z] / r)
        return cap

    def patch_ok(self):
        return np.array([[self.patch[k][ti]["ok"] for ti in range(self.shape[1])] for k in range(self.shape[0])])
