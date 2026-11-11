## 1. Setup (reuse Phase-1 infrastructure)

Reuse `envs/feasibility_carry/` components: force-limited gripper, full-state save/restore at the pre-contact branch point, damage functionals, labeler A/B cross-check. New env `envs/coupled_carry/`:

- **Objects** (rigid): elongated families — bottle, rod/tool, tray, mug with handle. Hidden properties: mass, internal COM offset (hidden payload body), μ. Fragile zones (rim, handle) with a local contact-force threshold; damage = excess impulse on fragile-zone geoms.
- **Action grid per scene:** grasp point K = 5 along the object × wrist orientation 3 × trajectory library 4 (direct, high arc, side detour, carry-with-90°-reorientation) × s 3 × F 4 = 720 branches.
- **Scenes:** obstacles (shelf edge, neighbor objects) and a constrained placement slot. Drawn from a **generator with fixed seed and fixed parameter ranges**, frozen in the plan commit. No hand-picking or filtering of scenes after simulation. Split train/test by object instance.
- **Outcome labels per branch:** safe-complete, or failure type ∈ {translational slip/drop, rotational slip, fragile-zone damage, held-object collision, arm collision, placement instability}. Labeler A and B independent as in Phase 1 (G7/G8).

## 2. Pilot (stop and report)

Run 6 scenes. Report: seconds per branch, projected wall time for the full run, label agreement A vs B, distribution of failure types, and 10 video clips of distinct failure types for my review. If projected full run > 24 h of wall time, propose a reduced grid and stop.

## 3. Frozen gates (full run: ≥ 60 scenes, ≥ 3 repeats on a 20% subset for repeatability)

Policies compared, all selecting one action from the grid per scene:

- **Sep-naive:** best static grasp score → shortest arm-collision-free trajectory → (F, s) by calibrated B5a.
- **Sep-strong:** grasp score includes static torque margin about the grasp axis; trajectory planner treats the held object as an attached collision body; then B5a.
- **Joint-analytic:** exhaustive joint search using only analytic/quasi-static evaluators (wrench & torque margins incl. inertial terms along the trajectory, attached-object swept-volume collision, fragile-zone force prediction) — no simulator rollouts.
- **Oracle:** best grid action by simulator ground truth.

Information regimes for Sep-strong and Joint-analytic: (i) oracle properties, (ii) coarse properties (same coarse bins as Phase 1, COM offset binned into 3), (iii) coarse + lift-and-hold probe (reuse the Phase-1 probe; it may estimate mass and COM torque).

Coarse-information upper bound: for each coarse cell, the single joint grid action maximizing safe success over training scenes, evaluated on test scenes (no new simulation).

| Gate | Question | Pass criterion (held-out test scenes) |
|---|---|---|
| C0 | Labels trustworthy | A/B agreement ≥ 99%; repeatability as Phase-1 P6 |
| C1 | Coupling prevalent | Sep-strong (oracle info) infeasible-selection rate − Oracle ≥ 0.15 absolute, 95% bootstrap CI lower bound > 0.05; AND ≥ 20% of scenes have Sep-strong unsafe while a safe grid action exists |
| C2 | Analytic models break in coupled regime (P4 analog) | Joint-analytic (oracle info) safe-success gap to Oracle ≥ 0.10, CI lower bound > 0.03 |
| C3 | Room for learning under realistic info | max(coarse-info upper bound, Oracle-info Joint-analytic) − Joint-analytic(coarse + probe) ≥ 0.10 |

Report every number per failure type as well as overall. Leave cells empty for anything not measured.

## 4. Decision rule (apply mechanically in `notes/decision_phase0c.md`)

- C0 fails → fix labels, rerun; no other verdict.
- C1 fails → coupling is not prevalent; close this line.
- C1 passes, C2 and C3 fail → coupling is real but classical joint optimization with probing is sufficient; no learning paper. Write that; do not re-scope.
- C1 passes and (C2 or C3) passes → candidate for Phase 1-C (data + learned model). Do not start it; the owner decides.

## 5. Rules

- Simulator ground truth only for labels, Oracle and reference baselines.
- No π0.5 training, no data pipeline, no VLA work in this phase.
- Do not tune thresholds, grids or generator ranges after seeing test results.
- When a design choice is genuinely mine (object ranges, fragile thresholds, trajectory library details), give 2–3 options with a recommendation and stop.
- Final report: one-sentence conclusion, gate table with numbers, figure paths, status.md update.
