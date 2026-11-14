# Phase 0-C decision (2026-11-13)

**Conclusion: gate C0 fails on repeatability, so the plan §4 rule gives "fix labels, rerun; no other verdict" — Phase 0-C
has no verdict on the coupled-safety question yet.**

Source of every number: `results/coupled/full/report.md` (written by `analysis/coupled_gates.py`, commit 9fd2b56,
committed before any full-run result was read). Run: 60 scenes s006–s065 (43 train, 17 test), 43 200 r0 branches,
repeats r1, r2 on 12 scenes, config `frozen-2026-11-11`. Definitions: `plan_coupled_phase0.md` §3–§3b and
`notes/coupled_policies_spec.md` (committed before the run, 6fd00d8).

## Gates

| gate | measured | frozen criterion | result |
|---|---|---|---|
| C0 | A/B outcome agreement 60 480 / 60 480 = 1.0000. Repeatability: 105 of 7 915 (scene, action) cells outside the F-boundaries have disagreeing repeats on the safe label (1.33 %); over the safe label and the six flags, 1 715 disagreeing cell-labels | A/B ≥ 99 %; repeatability as Phase-1 P6 (every cell outside the boundaries agrees) | **FAIL** (A/B part passes, repeatability part fails) |
| C1 | Sep-strong (oracle info) infeasible-selection rate 0.294 − Oracle 0.059 = 0.235, CI [0.059, 0.471]; Sep-strong unsafe while a safe action exists on 0.235 of test scenes | ≥ 0.15, CI lower > 0.05; ≥ 0.20 | pass |
| C2 | Oracle 0.941 − Joint-analytic (oracle info, calibrated motion) 0.941 = 0.000, CI [0.000, 0.000] | ≥ 0.10, CI lower > 0.03 | fail |
| C3 | max(coarse upper bound 0.706, Joint-analytic oracle info 0.941) − Joint-analytic (coarse + probe, variant c) 0.941 = 0.000 | ≥ 0.10 | fail |

Decision rule, applied mechanically: **C0 fails → fix labels, rerun; no other verdict.** The C1–C3 rows are measured
numbers on labels that did not pass C0; they are not a verdict.

## What the C0 failure consists of

- The repeatability criterion was fixed before the run as the strict reading of Phase-1 P6 (spec §4): with 3 repeats,
  one disagreeing repeat fails a cell, and one failing cell outside the boundaries fails C0. Phase-1 P6 itself failed
  on 22 of 10 700 entries under the same reading.
- A/B agreement is exact, so the two label implementations compute the same thing. The disagreement is between
  repeats, which perturb the scene (pose 2 mm, yaw 2°, μ 3 %).
- Safe label, 105 disagreeing cells: all 12 repeat scenes have at least one (1 to 27 per scene). The dissenting repeat
  is most often an object collision (37 cells), a repeat that is safe where the others fail (38), rotational slip (13)
  or placement instability (9).
- "Boundary" in the criterion means a label change along F only. 90 of the 105 cells sit next to a label change along
  another grid dimension (grasp point, tilt, trajectory or s). Excluding cells next to a label change in any dimension
  leaves 15 disagreeing cells of 5 749. That still fails the strict criterion; it is reported for information and was
  not pre-registered.
- For 12 of the 105 cells the r0 safe label changes under the × 0.8 or × 1.2 threshold scaling.
- Flags other than the first failure disagree more often (fragile damage 6.7 %, object collision 5.2 % of
  non-boundary cells): they are decided after the first failure, where the motion is chaotic (pilot contact check).

## Other measured results (information only)

- Sweep: 13.1 % of branches safe; first failures rotational slip 42.6 %, arm collision 16.2 %, translational slip /
  drop 10.6 %, fragile-zone damage 8.9 % (2 557 pinch by pads, 1 277 impact by other geoms), held-object collision
  8.6 %, placement 0.1 %. 56 of 60 scenes have a safe action (test: 16 of 17).
- Test safe success: Oracle 0.941; Joint-analytic 0.941 in every information regime with the calibrated motion model
  (0.882–0.941 with commanded paths); Sep-strong 0.706 (oracle info), 0.706–0.882 (coarse variants); Sep-naive 0.294;
  coarse-information upper bound 0.706.
- The one test scene where Joint-analytic (oracle info) fails (s013) has no safe grid action, which is why the C2
  interval is [0.000, 0.000].
- On the 3 test scenes with repeats, the Joint-analytic (oracle info) selection is safe in all 3 repeats; the
  Sep-strong selection on s051 is safe in r0, r1 and fragile damage in r2. On the 9 training repeat scenes the
  Joint-analytic selection changes outcome across repeats on 3 (s016, s041, s061; scenes with 0–9 safe actions).
- Diagnostic (a): realized-path deviation from the reference profile on safe branches: median 2.4 mm, max 131.7 mm.
  C2 gap 0.000 on the 9 test scenes at or below the median deviation of the selection (1.3 mm) and 0.000 on the 8 above.
- Diagnostic (b): no Sep-strong test selection fails by arm collision only; C1 is unchanged (0.235, CI [0.059, 0.471]).
- Diagnostic (c): with label thresholds × 0.8 and × 1.2 the three gate readings are unchanged (C1 0.235 pass, C2 0.000
  fail, C3 0.000 fail); share of safe branches 12.6 % / 13.5 %.
- Joint-analytic evaluator as a classifier on test scenes (oracle info): precision 0.820, recall 0.918.

## Caveats

- 17 test scenes: one scene is 0.059; all intervals are wide.
- Pilot contact check (`results/coupled/pilot/contact_sanity*.md`): contact forces above 800 N, penetrations up to
  25 mm and velocity jumps occur only after a branch's first failure; before it, none. 14 of 622 safe pilot branches
  contain a robot–environment force spike above 300 N shorter than the 10 ms the arm-collision label requires.
- Implementation choices made where the plan was silent (spec §3–§4): coarse upper bound over 18 (mass, μ, COM) cells;
  probe = Phase-1 sensor model, not a simulated lift; Sep-naive given oracle properties; arm links ≤ 5 not modelled in
  the analytic collision check; the approach uses the commanded path.

## Owner decision needed: what "fix labels, rerun" means here

The rule does not say what to fix, and the disagreement comes from perturbing the scene, not from the label code.

1. **Keep C0 as failed and stop (recommended as the record).** Report the frozen check as failed, as Phase 1 did
   for P6, with the conditioned count (15 of 5 749) shown separately and never as a pass. Whether a rerun is worth it is
   then the owner's call, knowing that C2 and C3 read 0.000 and do not move under × 0.8 / × 1.2.
2. **Fix and rerun.** Candidate fixes: make the label a majority over 3 perturbed repeats for every scene (≈ 3× the
   sweep, ≈ 5 h wall), or add a clearance/slip margin band to the labels. Either changes frozen label definitions and
   needs a new freeze; the 17 test scenes have now been seen, so a rerun should draw new scenes.
3. **Rule that the P6 analogue was mis-specified** (boundary cells in all grid dimensions, or a share threshold in
   place of "every cell"). This is a criterion change after results and would have to be recorded as such.

Nothing beyond Phase 0-C has been started.

Figures: `results/coupled/full/policies_test_safe.png`, `outcome_shares.png`, `safe_actions_per_scene.png`.
