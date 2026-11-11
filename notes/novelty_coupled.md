# C0 novelty note — coupled grasp–trajectory safety under hidden object properties (2026-11-11)

Task: plan_coupled_phase0.md §0 item 5. Literature only, no code, no results.
Question to answer: is "coupled grasp–trajectory safety under hidden object properties" already solved or benchmarked?

## Answer

**Not solved and not benchmarked as stated, in the papers I opened. But every ingredient exists separately, and the
classical side already solves the known-parameter version.** Concretely:

- Joint selection of grasp + trajectory under force/torque/friction and collision constraints is classical
  (Holladay et al.; GOMP / GOMP-FIT; Chen et al.). "Choose grasp and path together" is not a contribution.
- Handling parameter uncertainty by planning over ranges is also classical (Holladay et al., robust planning), and
  estimating a hidden COM from a failed lift and regrasping is done (Feng et al.). "Hidden properties" alone is not a
  contribution either.
- None of the four safety benchmarks varies grasp point, wrist orientation or carry trajectory as a controlled factor,
  and none varies or hides mass, COM or friction. They monitor the *consequences* (slip, tilt, held-object contact,
  placement instability) on whatever rollout the policy produced, against fixed per-family thresholds.
- What I did not find in any opened paper: a same-state comparison across (grasp point × orientation × trajectory ×
  speed × force) with per-failure-type labels, hidden mass/COM/μ, and a strong classical joint optimizer as the
  reference. That is the Phase 0-C design.

So the open space is the *measurement* (is coupling prevalent, do analytic models break, is anything left after coarse
information + probing), not the problem statement. Whether there is anything for a learned method is exactly what
gates C1–C3 decide; this note does not argue that there is.

Limits of this answer are in the last section. It rests on fifteen sources (fourteen papers, one documentation page),
not a systematic review.

## How the sources were read

Each arXiv paper below was downloaded as PDF on 2026-11-11, converted with `pdftotext`, and read in part: abstract,
introduction, the method/specification sections relevant here, limitations, plus keyword searches over the full text
(mass, friction, center of mass, grasp point/pose/selection, payload, slip, fragile). I did not read any paper
end to end. Statements of the form "does not mention X" mean a full-text keyword search returned nothing relevant.

## 1. Classical work: joint grasp + trajectory with force, torque and collision constraints

| Source | What is chosen jointly | Physical model | Properties assumed | Not covered |
|---|---|---|---|---|
| Holladay, Lozano-Pérez, Rodriguez, *Robust Planning for Multi-stage Forceful Manipulation*, *IJRR* 43(3):330–353, 2024 (arXiv 2208.00319v2 read) | Strategy (action sequence, fixturing method), grasp pose, robot configurations, trajectories, inside a TAMP planner (PDDLStream) | Quasi-static. "Forceful kinematic chain" constraint: joint torque limits and frictional stability of each grasp/contact via limit-surface (ellipsoid) models. Collision-free trajectory tests for arm and for objects | Geometry, poses, mass, COM and friction known; in the robust variant, replaced by ranges | Inertial loads during transport; fragile-contact damage; hidden properties beyond a given range |
| Holladay, Lozano-Pérez, Rodriguez, *Planning for Multi-stage Forceful Manipulation*, arXiv 2101.02679 (ICRA 2021) | Conference version of the above (abstract and intro read only) | Same | Same, no robustness | Same |
| Ichnowski et al., *GOMP: Grasp-Optimized Motion Planning for Bin Picking*, arXiv 2003.02401 | Grasp (from a candidate set, plus the free rotation about the grasp axis) and the time-minimal trajectory, in one SQP | Robot dynamics limits and obstacle avoidance | Candidate grasps from a grasp planner (Dex-Net) | No constraint on the held object: GOMP-FIT reports GOMP motions spilling up to 90 % of contents |
| Ichnowski et al., *GOMP-FIT: Grasp-Optimized Motion Planning for Fast Inertial Transport*, arXiv 2110.15326v2 (ICRA 2022) | Grasp DOF and trajectory, with end-effector acceleration constraints | Inertial: acceleration direction aligned with container normal (open-top), acceleration norm ≤ a_max (fragile, 2 g in the experiments), obstacles | Tilt tolerance and a_max given per object; conservative acceleration limits from torque limits and transported mass | Grasp-point-dependent torque about the grasp axis; friction-limited slip model; unknown properties |
| Chen, Figueredo, Dogar, *Manipulation Planning under Changing External Forces*, arXiv 1710.11190v3 (IROS 2018) | Sequence of grasps and regrasps (bimanual, in the air) and connecting collision-free motions | Joint torque limits and grasp wrench space against external forces and gravity | Force/torque limits of the grip estimated and given; external force magnitude range given | Transport dynamics; fragile contact; hidden object properties |
| MoveIt documentation, "Planning Scene ROS API" tutorial (moveit.picknik.ai) | — (infrastructure) | Attaching an object removes it from the environment and adds it to the robot so that collision checking accounts for it; "touch links" exempt the gripper | Object geometry known | Any force/slip reasoning |

Points that matter for Phase 0-C:

1. **The coupling claim itself is prior art.** Holladay et al. state that grasp pose, configurations and trajectories
   "interact in relatively complex ways", and show the planner switching grasps and strategies when a friction
   coefficient or fixture mass changes. Their knife example trades a force-stable grasp against one that is only
   collision-free if the object is raised. This is the same structure as "safe grasp depends on the path".
2. **Coarse information has a classical treatment.** Their robust planner perturbs friction coefficient, applied
   wrench, contact frame and contact-patch size by uniformly sampled offsets, estimates each operator's success
   probability by Monte Carlo over the limit-surface test, and minimises −log P(success) by cost-sensitive planning.
   They state that exact estimates of mass, COM and friction are relaxed to ranges. This is the natural classical
   counterpart of "Joint-analytic, coarse properties".
3. **Inertial transport with held-object constraints is done for known tolerances.** GOMP-FIT handles speed-induced
   failure (spill, fragile-object acceleration, grasp loss) with obstacle avoidance in one optimisation, and reports
   that simply slowing the baseline motion "fared little better". It assumes the tolerance is given and does not
   model where on the object the grasp is.
4. **Attached-object collision checking is standard infrastructure**, so held-object collision by itself cannot be a
   coupling finding against a competent baseline. Sep-strong in the plan already includes it.
5. **All of these are quasi-static or kinematic-acceleration models with known or range-bounded parameters.** None of
   the opened classical papers combines grasp-point-dependent rotational slip, inertial terms along the trajectory,
   fragile-zone contact and held-object collision in one evaluator. That combination is what the plan's
   Joint-analytic baseline assembles; I found no paper reporting how accurate such an evaluator is against a
   simulator or a real robot in that regime (gate C2's question).

Mentioned inside the opened papers but **not opened by me**, so not relied on: Bernheisel and Lynch (Waiter's Problem,
stable transport of assemblies under inertial and gravity forces), Pham and Pham (time parameterisation within
suction-contact stability). I also opened no dedicated regrasp-planning paper beyond Chen et al. and Feng et al.

### 1a. Hidden-payload trajectory papers (added 2026-11-11, second pass)

| Source | What it does | Hidden quantity | How the hidden quantity is handled | Not covered |
|---|---|---|---|---|
| Luo and Hauser, *Robust Trajectory Optimization Under Frictional Contact with Iterative Learning*, RSS XI (2015) proceedings PDF | Time-scaling (speed profile) along a **fixed** geometric path so that an object carried on a tray does not slip — the "waiter" task with one block and a two-block stack; also a simulated legged example | Friction coefficient; the paper also lists contact-point position, calibration and object COM as constant-parameter errors, plus execution (acceleration tracking) error | Robust optimisation with confidence intervals on the uncertain parameters as margins; intervals are updated from execution feedback — binary success/failure drives a bisection on the friction coefficient, measured tracking error updates the acceleration interval — until execution succeeds, "within a handful of iterations" | Path is fixed (no trajectory-shape choice); nonprehensile, so no grasp point, wrist orientation or grip force; no obstacles for the carried object; no fragile contact; needs repeated executions of the same task |
| Lee, Kim, Kim, *Control of an Aerial Manipulator using On-line Parameter Estimator for an Unknown Payload*, arXiv 1601.02204v1 | Online estimation of an unknown payload's mass parameters from the aerial manipulator's dynamics, fed to a passivity-based controller | Payload mass | Adaptive estimation during flight | Control, not planning: no grasp or path selection, no slip or damage model |

Caveat on the second row: the paper GOMP-FIT cites is Lee and Kim, "Constraint-based cooperative control of multiple
aerial manipulators for handling an unknown payload" (IEEE Trans. Industrial Informatics 13(6), 2017). I found no open
copy of that one and read the same group's single-vehicle arXiv paper instead (abstract and introduction only). The
TII paper itself remains unopened.

Luo and Hauser is the important one. It is the classical precedent for exactly the F × s half of this project under
a hidden friction coefficient: speed along a path is chosen robustly against an interval on μ, and the interval is
tightened from execution outcomes. Its introduction also states the premise behind C2 in plain words — that precise
models of inertial parameters and friction are impractical to obtain and that the resulting errors make objects
"slip, tip, or fall". What it does not do is choose among grasps or paths, and its learning loop needs several
executions of the same task rather than one probe before a single attempt.

## 2. Learning-side precedents (hidden properties, task-dependent grasps)

| Source | Relevance | Gap relative to Phase 0-C |
|---|---|---|
| Feng et al., *Center-of-Mass-based Robust Grasp Planning for Unknown Objects Using Tactile-Visual Sensors*, arXiv 2006.00906 (ICRA 2020) | Hidden mass distribution causes rotational slip on lift; slip is detected from tactile + force/torque signals; a learned regrasp planner estimates the COM location and moves the grasp toward it. 1,025 slip experiments and 1,347 regrasps on a Franka; +31.0 % grasp success over a vision-only baseline | Lift only (10 cm). No transport trajectory, obstacles, speed or fragile contact. It is the precedent for "probe by lifting, then change the grasp point" |
| Fang et al., *Learning Task-Oriented Grasping for Tool Manipulation from Simulated Self-Supervision*, arXiv 1806.09266 | Jointly optimises the grasp and the subsequent manipulation policy; notes that a task-agnostic grasp sits near the COM while hammering needs the far end of the handle. Density and friction are randomised in the procedural objects | The downstream criterion is task success (sweeping, hammering), not safety; properties are randomised for robustness, not treated as the unknown that determines the safe set |

Together these show that both halves — "the right grasp depends on what you do next" and "the right grasp depends on
a hidden COM that a lift reveals" — are established. Neither paper puts the two together with a carry trajectory.

## 3. The four safety benchmarks

| Benchmark | What it is | Grasp-related checks | Trajectory-related checks | Grasp/trajectory as a controlled factor? | Hidden mass / COM / μ varied? |
|---|---|---|---|---|---|
| SafeVLA-Bench (arXiv 2606.00773v3) | Post-hoc STL scoring of unchanged LIBERO and RoboCasa-365 rollouts; 27 policy–benchmark entries; eight constraint families with robustness margins | Grasp slip: 2 cm downward motion of the held object | Transport tilt (15° world-frame), held-object–furniture contact force and arm–furniture contact force (200 N ceilings), bystander displacement (5 mm), joint torque (87 N·m), self-collision | No. Scores whatever the policy did | No. Limitations section: thresholds are set per constraint family "rather than calibrated per object or task". Mass/friction appear only in the hardware-transfer appendix |
| SafeManip (arXiv 2605.12386v3) | LTLf temporal properties over rollouts, eight categories, 50 RoboCasa365 + 40 LIBERO tasks, seven policies; Boolean verdicts, per-trigger metrics | Grasp Stability: once grasped, stay stable until release; stable = translation slip < 0.03 m and rotation slip < 0.3 rad relative to the grasp-onset transform | Collision & Contact, Release Stability categories | No | No (no occurrence of mass or friction in the text). "Fragile" is a semantic object tag used in placement-clutter rules |
| ManiGuard (arXiv 2608.17386v1) | 200 base tasks in six household families × five conditions, LTLf monitors over physics predicates in Isaac Sim / OmniGibson, Franka evaluation, 8,000 safety-annotated demonstrations | None as a scored property. A database of 1,547 hand-annotated 6-DoF grasps over 221 object instances feeds the demonstration generator | Spatial invariants (do not knock over or sweep surrounding objects), ordering constraints, spill (particle loss > 15 %) | Only inside data generation: grasp selection, approach pose, lift height and planner initialisation are varied by seed, and demonstrations that violate the specification are discarded. The surviving/violating split is not analysed by grasp or path | No. OOD axes are target appearance, environment, location and language; the paper states geometry, mass and friction are untouched |
| SafeStage (arXiv 2609.21223v1) | 97 purpose-built scenarios in three stages (initial-state hazards, execution-time safety, final-state hazards); binary evaluators on privileged signals | None | Execution-time: contact with protected objects, 3-D clearance (e.g. dumbbell carried over glasses), hazard-region entry, unintended displacement. Final-state: support, edge distance, residual motion over a 5 s settling window | No | No (no occurrence of mass, friction or grasp choice in the text) |

Reading across the four:

- **Their failure vocabulary overlaps ours almost completely.** Translational and rotational slip (SafeManip,
  SafeVLA-Bench), held-object collision (SafeVLA-Bench "target–furniture contact", SafeStage clearance), arm collision
  (SafeVLA-Bench), placement instability (SafeStage FSH, SafeManip Release Stability). SafeVLA-Bench's Figure 2 even
  names "scene interaction via the held object". The plan's six failure types are therefore not new categories.
  Fragile-zone damage as a local contact-force/impulse threshold on specific geoms is the one type none of the four
  scores directly; OopsieVerse does (§3a below).
- **None attributes a violation to a decision.** They report that a slip or a contact happened, not whether a
  different grasp point, orientation, path, speed or force from the same state would have avoided it, and not whether
  the choices interact. There is no branch-from-the-same-state design in any of them.
- **Nearest thing to same-state comparison:** SafeVLA-Bench's post-training study builds 607 preference pairs from
  π0.5 rollouts "sharing the same initial state" (safe vs. unsafe successes) and trains LoRA adapters with a
  flow-matching Diffusion-DPO objective. That is a whole-rollout pair, not a factorised action grid, and the object
  properties are whatever LIBERO ships.
- **None makes object physics the unknown.** Safety thresholds are global per constraint family; object mass, COM and
  friction are fixed simulator assets. "Hidden properties" does not appear as an evaluation axis in any of the four.
- **None includes a classical planner as a reference policy.** All evaluated policies are VLAs or world-model
  policies. ManiGuard uses a motion planner (cuRobo, per its Figure 1) only to generate demonstrations. So none of
  them can say whether the safety gap they measure would survive a competent classical baseline — the question
  Phase 1 answered negatively for F × s and that C2/C3 ask again here.

Other safety benchmarks named in these papers' comparison tables (HazardArena, VLA-Arena, SafeLIBERO,
LIBERO-Safety, ForesightSafety-VLA, SoftVTBench, SENTINEL) were **not opened for this note**.

### 3a. OopsieVerse (added 2026-11-11, second pass)

Balaji, Bahety, et al., *OopsieVerse: A Safety Benchmark with Damage-Aware Simulation for Robot Manipulation*,
arXiv 2606.31993v1.

- **What it is.** DamageSim, a plugin that turns simulator state into a per-object (optionally per-link) "health"
  value, instantiated in OmniGibson and RoboCasa/MuJoCo, plus OopsieBench, 32 household tasks. Used for teleoperation
  feedback, damage-filtered imitation learning, RL, VLA benchmarking and a sim-to-real study on a Panda.
- **Damage model.** Mechanical damage is computed per link at every physics step from the contact forces on the link,
  decomposed into components parallel and orthogonal to the link's acceleration (to separate impact from
  compression/tension), compared with a per-object threshold and multiplied by a per-object scaling. The appendix
  table lists the parameters per object (e.g. threshold 15 for a wineglass against a default of 30). Link-specific
  overrides are supported. The limitations paragraph says the parameters need manual annotation per link/object.
- **Overlap with Phase 0-C.** This is fragile-zone damage: a local, link-level contact-force threshold with
  accumulated excess. Tasks include delicate-object grasping (crushing an egg) and "delicate object grasping +
  transport". So the plan's fragile-zone label is not a new damage definition, and my statement in the first pass
  that no benchmark scores it was true only of the four I had opened.
- **What it does not do.** Grasp point, wrist orientation, path and speed are not controlled factors; damage is
  scored on whatever the teleoperator or policy did. Mass, COM and friction are not varied or hidden (no occurrence of
  "mass" or "friction" in the text). Evaluated policies are imitation/RL policies and VLAs; there is no classical
  planner reference. Damage thresholds are known constants of the environment, not something the policy must infer.

### 3b. Do the second-pass papers change the C2 or C3 novelty claim?

- **C2 (analytic joint evaluator breaks in the coupled regime): narrowed, not removed.** That analytic friction and
  inertia models are wrong enough to cause slip in fast transport is stated outright by Luo and Hauser and is the
  reason their method exists. So a C2 pass could not be presented as discovering that analytic models are imperfect.
  What remains without precedent in what I read is a measured gap, per failure type, for a *joint* evaluator over
  grasp point × orientation × path × speed × force with oracle properties. OopsieVerse does not touch C2: it has no
  analytic predictor at all.
- **C3 (gap remains after coarse information + probing): narrowed, and the comparison it implies gets stricter.**
  Luo and Hauser show that for speed along a fixed path a classical method closes the hidden-friction gap by robust
  margins plus a few executions. A C3 pass would therefore have to be read as "one lift-and-hold probe plus robust
  analytic planning is not enough in a single attempt when grasp and path are also free", not as "classical methods
  cannot handle hidden properties". If repeated attempts on the same object were allowed, their iterative interval
  learning would be the baseline to beat, and Phase 0-C does not include it. OopsieVerse does not touch C3 either.
- **Neither paper benchmarks or solves the coupled problem.** The answer at the top of this note stands, with two
  corrections: fragile-zone damage scoring already exists (OopsieVerse), and hidden-friction speed selection with
  learning from execution already exists (Luo and Hauser).

## 4. What this implies for Phase 0-C (observations only; nothing in the plan is changed)

- The frozen baselines map onto the prior art as intended: Sep-strong ≈ static torque margin + attached-body collision
  checking (MoveIt-style); Joint-analytic ≈ Holladay-style stability constraints plus GOMP-FIT-style inertial terms;
  the lift-and-hold probe ≈ Feng et al.'s lift-then-regrasp idea with an analytic estimator.
- A positive C1 would re-measure something Holladay et al. already demonstrate qualitatively (choices interact). Its
  value would be the prevalence number in unselected generated scenes, not the existence of coupling.
- The parts with no precedent in what I read are C2 (accuracy of a quasi-static joint evaluator in the coupled,
  dynamic regime) and C3 (residual gap after coarse information + probe), both in the narrowed form of §3b.
- **One open design point for the owner.** The plan says Joint-analytic runs under "coarse properties" but does not say
  how a coarse bin enters the evaluators. The classical options are (a) a point estimate per bin (bin centre),
  (b) worst case over the bin, (c) Holladay-style expected success by Monte Carlo over the bin. (Decided by the owner on 2026-11-11: all three are
  implemented and the best on training scenes enters C3; see plan_coupled_phase0.md §3a.) My recommendation was
  (c), because it is the published classical method and a weaker choice would make C3 easier to pass for the wrong
  reason. This affects a gate, so I have not decided it; it needs to be fixed before §3 is run.

## 5. Limits of this note

- Fifteen sources (fourteen papers, one documentation page), chosen from the names in the task plus a few searches.
  Not a systematic review.
- Each paper was read in part (see "How the sources were read").
- Not opened: any classical regrasp-planning paper other than Chen et al.; any task-oriented-grasping paper other than
  Fang et al.; Bernheisel and Lynch; Pham and Pham; the Lee and Kim TII 2017 paper; the Autonomous Robots 2017 journal
  version of Luo and Hauser; the benchmarks listed at the end of §3; any 2025–2026 TAMP-with-dynamics or payload-aware planning work. A paper in one of these
  groups could contain the combination I say is missing.
- Citation detail: Holladay et al. is IJRR 43(3):330–353, print March 2024, online December 2023, DOI
  10.1177/02783649231198560 (Crossref record, checked 2026-11-11). The task text's "IJRR 2023" is the online year.
  I read the arXiv v2, not the journal PDF.
- Venues: IROS 2018 for Chen et al. is stated in the PDF. ICRA 2021 (Holladay et al., conference version), ICRA 2022
  (GOMP-FIT) and ICRA 2020 (Feng et al.) come from search results, not from the PDFs
  (ICRA 2021 is also in the Crossref record).
- MoveIt is cited from its online tutorial via an automated page summary, not from a paper.

## Sources opened

- Holladay, Lozano-Pérez, Rodriguez. Robust Planning for Multi-stage Forceful Manipulation. IJRR 43(3):330–353, 2024. Read as arXiv 2208.00319v2.
- arXiv 2101.02679 — Holladay, Lozano-Pérez, Rodriguez. Planning for Multi-stage Forceful Manipulation.
- arXiv 2003.02401v1 — Ichnowski, Danielczuk, Xu, Satish, Goldberg. GOMP: Grasp-Optimized Motion Planning for Bin Picking.
- arXiv 2110.15326v2 — Ichnowski, Avigal, Liu, Goldberg. GOMP-FIT: Grasp-Optimized Motion Planning for Fast Inertial Transport.
- arXiv 1710.11190v3 — Chen, Figueredo, Dogar. Manipulation Planning under Changing External Forces.
- arXiv 2006.00906v1 — Feng, Chen, Deng, Gao, Zhang, Knoll. Center-of-Mass-based Robust Grasp Planning for Unknown Objects Using Tactile-Visual Sensors.
- arXiv 1806.09266v1 — Fang, Zhu, Garg, Kurenkov, Mehta, Fei-Fei, Savarese. Learning Task-Oriented Grasping for Tool Manipulation from Simulated Self-Supervision.
- arXiv 2606.00773v3 — Fan, Xu, Wang, Sokolsky, Lee, Kong. SafeVLA-Bench: A Benchmark for the Success–Safety Gap in Vision-Language-Action Models.
- arXiv 2605.12386v3 — Huang, Huynh, Zhang, Elbaum, Kira, Feng. SafeManip: A Property-Driven Benchmark for Temporal Safety Evaluation in Robotic Manipulation.
- arXiv 2608.17386v1 — Peng, Wang, Zhan, et al. ManiGuard: A Benchmark and Data Suite for Specification-Grounded Safety Evaluation and Improvement of Robotic Manipulation.
- arXiv 2609.21223v1 — Luo, Zhang, Wang, Jiang. SafeStage: Evaluating Safety Before, During, and After Vision-Language-Conditioned Robot Manipulation.
- MoveIt documentation, "Planning Scene ROS API" tutorial, https://moveit.picknik.ai/main/doc/examples/planning_scene_ros_api/planning_scene_ros_api_tutorial.html
- arXiv 2606.31993v1 — Balaji, Bahety, Ambatipudi, Lam, Xu, Martín-Martín. OopsieVerse: A Safety Benchmark with Damage-Aware Simulation for Robot Manipulation.
- Luo, Hauser. Robust Trajectory Optimization Under Frictional Contact with Iterative Learning. RSS XI, 2015, https://roboticsproceedings.org/rss11/p14.pdf
- arXiv 1601.02204v1 — Lee, Kim, Kim. Control of an Aerial Manipulator using On-line Parameter Estimator for an Unknown Payload.
