# Phase 0-C §3 — policies, gates and diagnostics as implemented (written 2026-11-13, before the full run)

This note fixes every implementation choice that `plan_coupled_phase0.md` §3–§3b leaves open. It is committed before
any full-run scene is simulated. Nothing in it is changed after test-scene results exist. Development used only the
8 development scenes (generator seed 1, `data/coupled/dev2`) and the 6 pilot scenes.

## 1. Full run (owner decisions of 2026-11-13)

- Scenes: the 60 scenes after the 6 pilot scenes in the frozen generator stream (`scene.py --n 60 --skip 6`, ids
  s006–s065). Train/test split drawn over these 60 only (43 train, 17 test, stratified by family).
- Repeats: the 12 scenes at positions 0, 5, 10, … of the 60 get repeats r1 and r2 (Phase-1 perturbations: pose 2 mm,
  yaw 2°, μ 3 %); with r0 that is 3 repeats on 20 % of the scenes. Records are stored for r0 only.
- Every policy is scored on the r0 branch of the action it selects.

## 2. Analytic evaluators (`baselines/coupled_analytic.py`)

Inputs: observable geometry (object boxes, grasp points, fragile-zone locations and their 25 N threshold, obstacles,
pick, goal), the gripper geometry, property values (mass, μ, COM x), and a motion model. No rollout.

- Motion model. Calibrated: the frozen reference-payload profile of (trajectory, s, tilt), mapped to the scene's
  pick → goal displacement by linear superposition (`envs/coupled_carry/realized.py`). Commanded: the commanded path.
  The approach (before the branch point) has no profile and always uses the commanded path.
- Pad patch: the 16 × 16 mm pad face, rotated by the wrist tilt, against the object's side faces; gives the closing
  width, the patch centroid, its extent r_patch (largest distance from the centroid) and the share ρ of the patch on each fragile zone.
- Collision (requirement 4): separating-axis gaps between oriented boxes and the obstacle boxes / the table plane.
  Gripper = slab boxes of the hand and link-6 collision meshes + the two pads; links ≤ 5 are not modelled.
  Attached object = its box geoms moving rigidly with the gripper. Object–table is checked in the lateral phase only,
  as in the label. Hand–object interference is checked at the grasp pose.
- Wrench: along the motion, the force and moment the pads must supply for the object's COM acceleration
  (pad acceleration + α × r + ω × (ω × r)) and gravity; limit surface
  u = sqrt((f_t / μN)² + (M_grasp-axis / (μ N c_r r_patch))²), N = 2F − |closing-axis force|; moment about the pad-plane
  axes against 2F · r_patch.
- Fragile-zone force prediction: ρ · (F + |closing-axis force| / 2) against the zone threshold.
- B5a (as Phase 1): F_min(s) = c_f · max_t (m f_t / 2μ + m |a_closing| / 2) from the pad acceleration only (no COM, no
  rotation); F_max from the fragile cap; interval centre and Phase-1 margin rule for (F, s).

## 3. Policies (`baselines/coupled_policies.py`)

- **Sep-naive** (commanded motion model everywhere): grasps whose approach and grasp pose are free and that touch no
  fragile zone → the one nearest the uniform-density centroid; shortest trajectory (direct, side detour, reorient, high
  arc) whose commanded gripper path is free; (F, s) by B5a. Reported with oracle properties and with bin centres. Enters no gate.
- **Sep-strong**: grasp with the smallest static force requirement including the gravity torque about the grasp axis,
  relative to its force cap (fragile cap or 60 N); shortest trajectory for which gripper and attached object are free
  for at least one s (realized profile), the (F, s) stage being restricted to those s; (F, s) by B5a.
- **Joint-analytic**: all 720 actions; normalised margins (slip, pad-plane moment, fragile, clearance / 2 cm);
  selects the action with the largest smallest margin.
- **Oracle**: safe if the scene has any safe grid action.
- Variants (§3a): (a) bin centre; (b) centre + 8 corners, all must pass; (c) 200 uniform samples, ε = 0.10, seed
  20261113 (kept in the policy module because `config.py` is frozen). In Sep-strong the variant applies to the grasp
  score and to the B5a stage.
- Regime (iii) probe: the Phase-1 sensor model (`analysis/active_probe_gates.py`), not a new simulation: one
  lift-and-hold at the middle grasp point gives m̂ = m + N(0, 0.05 kg) + N(0, 0.02 kg) and the torque about the grasp
  axis τ̂ = m g (x_COM − x_grasp) + N(0, 0.02 N·m); one seeded draw per scene. Calibrated error = 95th percentile of
  |error| of m̂ and τ̂ over training scenes. The property box is the coarse bin ∩ [estimate ± error]; an empty
  intersection collapses to the nearest bin edge. μ stays coarse.
- Calibration (training scenes only): c_f, c_r, the required clearance m_c and the required hand–object clearance m_g
  are fitted per (policy, regime, variant, motion model) on the grids in `coupled_policies.GRID` to maximise the number
  of training scenes with a safe selection; ties keep the earlier grid point (nominal first). Sep-naive fits c_f only.
- Coarse-information upper bound: coarse cell = (mass bin, μ bin, COM bin), 18 cells (the 72 cells that include the
  family hold one scene each, so a per-family cell has no training scene). Per cell, the grid action with the most safe
  training scenes (ties: more safe training scenes overall, then lowest index); a test scene whose cell has no training
  scene uses the best action over all training scenes.

## 4. Gates (`analysis/coupled_gates.py`)

- C0: A/B outcome agreement over all branches (r0 and repeats) ≥ 99 %. Repeatability "as Phase-1 P6": for the binary
  safe label and each of the six failure flags, a cell (scene, action) passes if its three repeats agree (agreement
  ≥ 0.9); cells at a boundary are excluded and reported separately, a boundary cell being one whose r0 value of that
  label differs from the r0 value at the next lower or higher F level (same scene, grasp, tilt, trajectory, s) — the
  grid analogue of Phase 1's bisection bracket. C0 passes if agreement ≥ 99 % and no non-boundary cell disagrees.
- C1, C2, C3: as in the plan, on the 17 test scenes. Infeasible-selection rate = share of test scenes whose selected
  action is not safe; Oracle rate = share with no safe action. CIs: 10 000 bootstrap resamples of test scenes, paired,
  percentile, seed 0. C2 uses the calibrated motion model. C3 uses, for Joint-analytic (coarse + probe), the variant
  with the highest training safe success (ties c, b, a).

## 5. Diagnostics (not gates)

- (a) Per-branch deviation of the realized gripper path from the mapped reference profile; C2 gap on the test scenes
  below / above the median deviation of the Joint-analytic selection.
- (b) C1 with arm-collision-only failures excluded, two ways: such scenes dropped; such selections counted as safe.
  "Arm-collision-only" = the selected branch's only fired flag is arm_collision.
- (c) C1–C3 with label thresholds × 0.8 and × 1.2 (`envs/coupled_carry/diag.py`: every entry of `config.LABELS` except
  the averaging window, and D_TOL; not the 25 N zone threshold, not the 1 cm height tolerance). Selections are unchanged;
  Oracle and the coarse upper bound are recomputed.
- Fragile-zone damage is split into pinch-by-pads and impact-by-other-geoms in every table.
