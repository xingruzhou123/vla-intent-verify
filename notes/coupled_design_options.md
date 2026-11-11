# Phase 0-C §1 — design options for the owner before the pilot (2026-11-11)

**Decided 2026-11-11.** The owner's choices (D1 a, D2 a, D3 a at 25 N, D4 a, D5 a, D6 a, D7 a, D8 a; all four deviations
approved) are recorded in plan_coupled_phase0.md §3b and implemented in `envs/coupled_carry/config.py`. The text below is
the options note as written before the decision; "provisional" values in it are the pre-decision ones.

`envs/coupled_carry/` is built and runs. Nothing in it is frozen: every number that the plan leaves open sits in
`envs/coupled_carry/config.py` with `FROZEN = False`, and `scene.py` / `sweep.py` refuse to produce pilot or full-run
output until that flag is set by an owner-approved commit. The pilot (§2) has not been run.

All measurements below come from **development scenes** (generator seed 1, never the frozen seed 20261111) under the
provisional config. They are there to make the options concrete. They are not pilot results and say nothing about
C1–C3.

## 1. What was measured while building

**Gripper clearances (robosuite Panda hand).** The palm's collision mesh starts 27 mm above the pad centre and is
200 mm wide along the closing axis and 64 mm along the object's long axis; fingertips reach 13 mm below the pad centre.
So a pad can sit at most ~22 mm below the highest part under the palm and at least 20 mm above the table. This fixes
where each family can be grasped.

**Wrist reachability with the Phase-1 controller (OSC, kp = 600).**

| Motion | Result |
|---|---|
| Tilt about the closing axis, +20° / −20°, slow approach (1.5 s) | tracked when nothing is hit: pad-midpoint error ≤ 0.7 mm, ≤ 0.06° |
| Tilt −25° / −40° during a fast move | 8–34 mm error, wrist joints reconfigure |
| Pitch 90° about the closing axis (object long axis to vertical), either direction | not achievable: joints 5 and 7 reach their limits, 37–92 mm and 10–29° error |
| Pitch 60° toward the robot, 2 s | 6 mm error, only at x ≤ table centre |
| Yaw 90° about the vertical, 3 s | tracked (0.1 mm, 0.0°), joint 7 only |
| Yaw 45° in 0.5 s | 20° lag and 49 mm position excursion |

Consequence: the plan's "carry-with-90°-reorientation" cannot be a pitch about the grasp axis on this arm, and any
reorientation has to be slow relative to the other trajectories.

**MuJoCo pitfall.** Shifting `body_ipos` / `body_iquat` after compilation (the Phase-1 way of setting the COM offset)
misplaces the per-body bounding-volume tree of a multi-geom body: the pads passed through one end of the tool with no
contact. The payload inertia is now written as an explicit `<inertial>` element before compilation. The Phase-1 box is
a single geom; I re-ran its grasp with a 0.3 w offset and it shows full 4-point contact at the commanded force. I did
not audit Phase-1 results beyond that.

**Development sweep, 4 scenes × 720 branches** (`data/coupled/dev/report.md`, not committed):

| Quantity | Value |
|---|---|
| Wall time | 1.06 s per branch including approaches, single process |
| Projected full run (60 scenes, 3 repeats on 20 %) | 17.8 CPU-hours; 1.5 h wall on 12 processes |
| Stored records | 1.3 GB for 4 scenes, so about 27 GB for the full run (76 GB free on /home) |
| Labeler A vs B | identical outcome on 2880 / 2880 branches (both written by me; see §4) |
| Safe branches | 116 / 2880 (4.0 %); per scene 5, 60, 45, 6 of 720 |
| First failure | arm collision 36.8 %, rotational slip 31.9 %, fragile damage 12.7 %, translational slip/drop 11.2 %, held-object collision 3.3 %, placement instability 0 % |

What stands behind those shares:

- Arm collisions are mostly the **approach** hitting the shelf or a neighbour: 6 of 15 (grasp point, tilt) cells in one
  shelf scene and 13 of 15 in the other. The hand is 20 cm wide and the provisional shelf range reaches the pick zone.
- F = 8 N produced no safe branch, and s = 0.6 produced 1 of the 116. Two grid levels are close to dead.
- Mug handle grasps (2 of the 5 mug grasp points) were never safe: the provisional handle threshold (12 N) admits only
  F = 8 N, which never holds the mug.
- Where a scene has safe actions they are confined jointly, e.g. dev scene s000: grasp points 3–4, tilt −20° only,
  high arc only, F ≥ 32 N, s ≥ 1. Four scenes; this is an existence check, not a prevalence estimate.
- Clean placements land 1.5–11 mm (median per scene) from the goal, up to 14 mm, against a provisional 15 mm
  tolerance. The offset is the finger-drift effect documented in Phase 1 and is largest for the heavy tool.

## 2. Decisions needed (recommendation first in each)

### D1. Object families — how literal should "bottle" and "mug" be?

Built: every object is one rigid body of box geoms **lying with its long axis horizontal**, grasped top-down across its
width at 5 points along the long axis. Tool = handle + head + fragile tip. Bottle = square-section flask + neck +
fragile rim, lying on its side. Tray = plate with a central ridge handle + two fragile end lips. Mug = box body +
fragile bar handle + fragile rim; 3 grasp points on the body, 2 on the handle.

- **(a) Accept as built (recommended).** One grasp mechanism for all families, box contacts are well-behaved in MuJoCo,
  and the off-COM torque about the grasp axis — the main coupling source — is present in all four.
- (b) Upright bottle and mug with side grasps. Closer to the names, but needs a horizontal approach that I have not
  tested for reachability, and an upright object has no gravity torque about the grasp axis until it is tilted.
- (c) Keep only tool and tray, with more instances per family.

### D2. Hidden-property ranges

- **(a) As in config (recommended):** mass 0.20–0.35 / 0.45–0.70 / 0.85–1.20 kg; μ 0.15–0.25 / 0.35–0.45 (Phase-1
  bands); COM at −0.80…−0.35 / −0.15…0.15 / 0.35…0.80 of a per-family COM span that keeps the object from tipping at
  rest (found the hard way: a mug with the COM under its handle tips over). Payload = half the total mass.
- (b) Phase-1 mass bands (0.35–0.65 / 0.80–1.20 / 1.30–1.70 kg). With F ≤ 64 N the heavy band would be infeasible for
  most off-COM grasps.
- (c) (a) with the heavy band cut to 0.70–0.95 kg. The two heavy-tool dev scenes had 5 and 6 safe actions, but that was
  driven by approach collisions, not by mass, so I do not see evidence for this yet.

### D3. Fragile-zone thresholds

Zone load is defined as the largest total normal force any single other geom puts on the zone, so a pinch with F per
pad loads it with F. Damage = Σ over zones of ∫ max(0, load − threshold) dt > 0.05 N·s.

- **(a) 20 N on every fragile zone (recommended).** Sits between grid levels, so two force levels are admissible on a
  graspable fragile zone and the handle grasp is a real option rather than a dead one.
- (b) As in config: 12 N (bottle rim, mug handle and rim), 15 N (tool tip, tray lips). Only the lowest force level is
  admissible on a fragile zone; in the dev sweep that level never held anything.
- (c) Two fragility levels applied post hoc as label parameters (as in Phase 1), with one named primary for the gates.
  No extra simulation, but doubles every table.

### D4. Trajectory library

Built (pad-midpoint paths, durations at s = 1): direct = lift 6 cm, straight, lower (1.55 s); high arc = lift 22 cm
(2.15 s); side detour = lift 6 cm, via a point 12 cm to the far side (+x) (1.9 s); reorient = lift 12 cm, yaw 90° about
the vertical during the first 35 % of the path and back during the last 35 % (4.4 s).

- **(a) As built, with reorientation = yaw out-and-back (recommended).** It is the only 90° reorientation the arm
  tracks. It changes what the plan's wording probably meant: the object passes obstacles lengthwise (smaller swept
  width) and, while yawed, the travel acceleration is tangential to the pads instead of normal. It does not change the
  gravity torque about the grasp axis.
- (b) Reorientation = pitch about the grasp axis limited to 40° toward the robot. Does change the gravity torque, but
  only 40°, only in part of the workspace, and tracking degrades when fast.
- (c) Drop reorientation and use a fourth translational path (e.g. detour to the near side). Keeps 720 branches but
  removes orientation from the trajectory factor.

### D5. Wrist orientations

- **(a) Tilt about the closing axis: 0°, +20°, −20° (recommended, as built).** All three track at approach. Tilt moves
  the palm relative to obstacles and to tall parts of the object; it does not change pad contact mechanics. In the dev
  sweep the safe set differed by tilt in the two shelf scenes.
- (b) 0°, +20°, +40° (one-sided; +40° tracked in the reachability test, −40° did not).
- (c) 0°, ±10°. Safer tracking, weaker effect.

### D6. Force and speed levels

- **(a) F = 12, 20, 35, 60 N and s = 0.8, 1.2, 2.0 (recommended).** Removes the two near-dead levels seen in the dev
  sweep so that the grid is effectively 4 × 3 rather than 3 × 2. If D3(a) is taken, the 20 N threshold should then move
  to 25 N to stay between levels. Evidence is 4 dev scenes, two of them heavy tools.
- (b) As built: F = 8, 16, 32, 64 N and s = 0.6, 1.0, 1.8. Dead levels are still valid traps for a policy, but they
  cost a third of the simulation budget.
- (c) Keep F as built, change only s.

### D7. Scene generator

Built: pick and goal jittered ±2–4 cm, 30 cm apart along the closing axis; slot = two 3 cm end stops along the long
axis with 4–15 mm clearance per side; shelf board (probability 0.6) over the far side with its edge at x 0–10 cm,
underside 10–22 cm above the table, centred −3…+5 cm along the path; 0–3 static neighbour boxes, 4–16 cm tall. Scenes
cycle through the 72 cells family × mass × friction × COM bin; split by object instance, 30 % test, stratified by family.

- **(a) As built, but keep the shelf at least 13 cm from the pick and goal along the path (recommended).** The shelf
  then constrains the transit and the held object, not the approach of a 20 cm-wide hand; otherwise arm collision on
  approach swamps the other failure types in shelf scenes.
- (b) As built. Arm collision stays the largest first-failure class.
- (c) (a) plus movable neighbour objects with a displacement label. More realistic, but adds a seventh failure type
  that the plan does not list.

### D8. Label thresholds (frozen with the config)

Provisional values: translational slip 5 mm of the grasped material point in the pad plane; rotational slip 8° of
relative rotation; drop = grasped point > 8 cm from the pads or both pads out of contact for 50 ms; collision =
contact force above 3 N for 10 ms; placement = within 15 mm, tilt < 8°, at rest within 0.6 s of release.

- **(a) As listed, with the placement tolerance raised to 20 mm (recommended).** Clean placements already sit up to
  14 mm off because of finger drift; 15 mm would turn part of that into label noise.
- (b) As listed.
- (c) Tell me the values you want.

## 3. Deviations from the plan text that need your sign-off regardless of the options

1. **Branch point.** The plan says "full-state save/restore at the pre-contact branch point". Grasp point and wrist tilt
   change the approach, so there are 15 pre-contact branch states per scene (one per grasp point × tilt), each shared
   by 48 branches (F × trajectory × s). An arm collision during an approach is inherited by all 48.
2. **Reorientation = yaw**, see D4.
3. **Obstacles are static geoms** and the slot is two end stops, not a walled recess (side walls would sit where the
   fingers open).
4. **Object scale** stretches the long axis only (0.9–1.1).

## 4. Risks I can already see for the gates

- **C0.** A and B agree on all 2880 dev branches, but both are mine and written the same afternoon from one
  specification; agreement shows the code paths match, not that the specification is right. The 10 video clips in the
  pilot are the real check.
- **C2.** The analytic evaluators assume the commanded path. The controller lags on fast moves and on rotations, so
  part of any Joint-analytic gap could be tracking error rather than contact physics. Phase 1 handled this by feeding
  the rules realized accelerations; the same should be decided for §3 before the full run.
- **Feasibility rate.** 4 % safe branches in the dev scenes. If the frozen config lands in the same place, C1's
  "≥ 20 % of scenes have Sep-strong unsafe while a safe action exists" will hinge on how many scenes have any safe
  action at all. D6 and D7 are the levers; they must be pulled now or not at all.

## 5. Environment note

This worktree has no `.venv/`, `third_party/`, `data/` or `results/`. The `python3` on PATH is the project venv located
under `~/vla-intent-verify/.venv` (MuJoCo 3.8.1, robosuite 1.4.0). I executed it and imported its site-packages; I did
not read or change any project file under `~/vla-intent-verify`. Dev outputs are in `data/coupled/` here (git-ignored).
