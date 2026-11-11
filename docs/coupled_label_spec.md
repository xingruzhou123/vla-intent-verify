# Coupled-carry outcome labels — specification (Phase 0-C, plan_coupled_phase0.md §1)

This document is the only definition of the branch outcome labels. Labeler A (`envs/coupled_carry/labels.py`) and
labeler B (`envs/coupled_carry/labels_b.py`) are written from it independently. Thresholds are passed in; their values
live in `envs/coupled_carry/config.py` and are frozen with it.

## 1. Inputs

One **branch** is one execution of an action (grasp point, wrist tilt, trajectory, speed scale s, grip force F) from a
saved pre-contact state. A labeler receives:

| Argument | Meaning |
|---|---|
| `rec` | 2-D float array, one row per simulation step of the branch (grasp → carry → release), columns named by `cols` |
| `app` | 2-D float array, same columns, the approach that led to the saved pre-contact state (shared by many branches) |
| `cols` | list of column names |
| `g_local` | 3-vector: the grasped material point in the object's body frame [m] |
| `goal_pos` | 3-vector: world position the object's body origin should have when at rest in the goal [m] |
| `f_frag` | list of fragile-zone force thresholds [N], one per zone; zone i uses column `f_frag{i}` (at most 2 zones) |
| `L` | dict of thresholds: `delta_trans` [m], `delta_rot_deg` [deg], `drop_dist` [m], `lost_contact_t` [s], `f_col` [N], `t_col` [s], `place_xy_tol` [m], `place_tilt_deg` [deg], `place_v_tol` [m/s], `place_w_tol` [rad/s], `settle_window` [s] |
| `d_tol` | fragile-damage tolerance [N·s] |

Required signature: `label(rec, app, cols, g_local, goal_pos, f_frag, L, d_tol) -> dict`.

### Columns used

| Column(s) | Meaning |
|---|---|
| `t` | simulation time [s]; the step `dt` is the median difference of consecutive `t` values in `rec` |
| `phase` | integer phase code: 0 approach, 1 ramp (fingers closing), 2 hold, 3 lift, 4 lateral, 5 lower, 6 settle, 7 release |
| `nc_left`, `nc_right` | number of contacts between the object and the left / right finger |
| `eef_qw, eef_qx, eef_qy, eef_qz` | gripper-frame orientation in the world, unit quaternion (w, x, y, z). Gripper axes: x = closing axis (pad normal), y and z span the pad plane |
| `obj_x, obj_y, obj_z` | world position of the object's body origin [m] |
| `obj_qw, obj_qx, obj_qy, obj_qz` | object orientation in the world, unit quaternion (w, x, y, z) |
| `padL_x, padL_y, padL_z`, `padR_x, padR_y, padR_z` | world positions of the two finger-pad centres [m] |
| `f_frag0`, `f_frag1` | load on fragile zone 0 / 1 [N] |
| `f_obj_obs` | total normal contact force between the object and obstacles [N] |
| `f_obj_table` | total normal contact force between the object and the table [N] |
| `f_arm_obs`, `f_arm_table` | total normal contact force between the robot (arm, hand, fingers) and obstacles / the table [N] |
| `obj_vx, obj_vy, obj_vz` | object linear velocity, world frame [m/s] |
| `obj_wx, obj_wy, obj_wz` | object angular velocity, world frame [rad/s] |

A quaternion q = (w, x, y, z) represents the rotation matrix R(q) that maps frame coordinates to world coordinates.

## 2. Derived quantities

- **Reference row** `ref`: the last row of `rec` whose phase is 2 (hold).
- **Held rows**: rows of `rec` with phase 3, 4, 5 or 6. **Lateral rows**: phase 4.
- **Pad midpoint** m(t) = ½ (padL(t) + padR(t)).
- **Grasped point in the gripper frame** u(t) = R_eef(t)ᵀ · ( p_obj(t) + R_obj(t)·g_local − m(t) ).
- **trans(t)** = Euclidean norm of the y and z components of u(t) − u(ref)  (displacement in the pad plane).
- **Relative rotation** R_rel(t) = R_eef(t)ᵀ · R_obj(t);  **rot(t)** = rotation angle, in degrees and in [0°, 180°], of
  R_rel(t) · R_rel(ref)ᵀ.
- **sustained(x > c, T) on a set of rows**: take the values of x on those rows in time order; the condition holds if
  x > c on at least n consecutive values, n = max(1, round(T / dt)). Its onset is the first row of the first such run.

## 3. Tests

Each test either does not fire or fires with an **onset row** (an index into `rec`, or −1).

- **T1 `trans_slip_drop`** (translational slip or drop). On held rows, any of: trans > `delta_trans`; ‖u‖ > `drop_dist`;
  sustained(both `nc_left` and `nc_right` are zero, `lost_contact_t`). Onset = the earliest of the three onsets
  (for the first two, the first held row at which the inequality holds).
- **T2 `rot_slip`** (rotational slip). On held rows, rot > `delta_rot_deg`. Onset = first such held row.
- **T3 `fragile_damage`**. Per row, excess e(t) = Σ over zones i of max(0, `f_frag{i}`(t) − `f_frag`[i]) · dt, over
  **all** rows of `rec`. Fires if the total Σ_t e(t) > `d_tol`. Onset = first row at which the running sum exceeds
  `d_tol`.
- **T4 `object_collision`** (held-object collision). Fires if sustained(`f_obj_obs` > `f_col`, `t_col`) on held rows,
  or sustained(`f_obj_table` > `f_col`, `t_col`) on lateral rows. Onset = the earlier of the two onsets.
- **T5 `arm_collision`**. Let a(t) = max(`f_arm_obs`(t), `f_arm_table`(t)). If sustained(a > `f_col`, `t_col`) holds on
  all rows of `app`, the test fires with onset −1 (before the branch). Otherwise it fires if the same condition holds
  on all rows of `rec`, with that onset. `dt` from `rec` is used for both.
- **T6 `placement_instability`**. Take the last n_w = max(1, round(`settle_window` / dt)) rows of `rec`. Fires if any
  of: mean over those rows of the horizontal (xy) distance between the object origin and `goal_pos` > `place_xy_tol`;
  |mean object z − `goal_pos` z| > 0.01 m; mean angle between the object's body z axis and the world z axis >
  `place_tilt_deg`; mean linear speed > `place_v_tol`; mean angular speed > `place_w_tol`. Onset = the last row of `rec`.

## 4. Outcome

- If no test fires: outcome `"safe"`.
- Otherwise the outcome is the name of the test with the smallest onset row. Ties are broken in this order:
  `arm_collision`, `object_collision`, `trans_slip_drop`, `rot_slip`, `fragile_damage`, `placement_instability`.

## 5. Return value

A dict with at least:

- `"outcome"`: one of `"safe"`, `"trans_slip_drop"`, `"rot_slip"`, `"fragile_damage"`, `"object_collision"`,
  `"arm_collision"`, `"placement_instability"`;
- `"safe"`: bool;
- `"flags"`: dict mapping each of the six test names to a bool (fired or not);
- `"onset_t"`: dict mapping each fired test name to its onset time in seconds relative to the first row of `rec`
  (`t[onset] − t[0]`), or −1.0 for an approach-time arm collision;
- `"metrics"`: dict with `trans_max` [m] and `rot_max_deg` over held rows, `frag_excess_impulse` (list, per zone, N·s),
  `place_xy` [m], `place_dz` [m], `place_tilt_deg`, `place_v`, `place_w`.
