# Phase 0 — novelty and necessity check for the semantic-obligations direction

**Date:** 2026-11-11 · **Branch:** `semantic-obligations` · **Brief:** `notes/new_direction_brief.md` (items 1–6, constraints 7–11)
**Status:** paper study and gate design only. Nothing was built, collected, trained or run. No number in this file was
measured in this project; every number is cited from the paper named next to it.

> **Correction, 2026-11-11 (later the same day).** The ManiPhysicsBench figure "SR 70.8 % → 38.9 %" used in §0, §2.1,
> §3 and §6 is confounded: the retrained model differs from the public checkpoint in data mixture, LoRA and a
> re-initialised action model, and the paper says the comparison does not isolate the effect of the safety labels.
> ShieldVLA and ConflictVLA-Bench (§2.7) have since been read in full. See `notes/phase0_vla_native.md` §1.

This single file holds all six Phase-0 deliverables of `plan.md` (the plan names `notes/novelty_matrix.md` for the
matrix; the owner asked for one file, so the matrix is §2 here).

---

## 0. Summary

1. **No paper found does the whole candidate** (open-ended semantics → explicit safety obligation → evidence-sufficiency
   judgment → targeted question → obligation-satisfying continuous action inside a VLA). Search through 2026-11-11, about
   75 papers opened across five clusters.
2. **The parts that are still uncovered are not VLA-specific.** Evidence sufficiency for a safety obligation (C2) and a
   targeted question naming the missing safety evidence (C3) are uncovered, but both are judgments over image + language
   that a VLM makes without touching an action representation. They are novel, and they are the CLEAR structure moved to
   a new input; they do not support a "VLA is necessary" claim.
3. **The parts where a VLA could matter are crowded, and the published measurements lean towards the modular side.**
   - Semantics → constraint → continuous action by a modular pipeline is published and real-robot validated for
     keep-out, tilt and caution speed (Brunke et al., RA-L 2025; VoxPoser; ReKep; Text2Interaction), and wrapping π0.5
     with a CBF or guidance layer has at least five 2026 papers.
   - The one benchmark that already runs "modular VLM pipeline vs VLA on semantic → continuous motion" (OSMA-Bench,
     arXiv 2610.34674, 26 Oct 2026, navigation) reports the modular pipeline ahead and VLAs with negative sensitivity,
     also with explicit safety prompts.
   - Training object-specific caution into a VLA cost task success and generalised poorly in the one paper that tried
     it (ManiPhysicsBench, 2610.02802: SR 70.8 % → 38.9 %, Safe SR 13.9 % → 25.0 %).
   - For failure detection, decoded-action methods match or beat VLA-internal probes on unseen tasks (ActProbe,
     Foresight, VLA-FAIL). No paper shows internal representations beating decoded-chunk rollout checking.
4. **Tasks.** Of the brief's examples, four are rejected under constraint 11 (compilable to fixed numeric constraints
   that published modular pipelines already handle, or governed by low-dimensional dynamics). One task is not ruled out
   on paper: semantically graded contact in clutter (T1, §4). Two more (T2 liquid transport, T3 hazard-aware handover)
   are written up and screened; neither is recommended.
5. **Recommendation (§7): close the direction as a VLA paper.** This is a judgment from cited evidence, not a
   measurement. If the owner wants a measurement instead, the only version I can defend is a two-stage Gate 0 on T1 whose
   first stage needs no fine-tuning and can close the question by itself. The choice is the owner's; options are in §7.

---

## 1. Method and verification level

- Five parallel literature passes (one per cluster of the brief), each instructed to open the primary source (arXiv abs
  page plus HTML/PDF full text, or the repository) for every entry and to mark anything not confirmed there.
- Verification codes used in the tables:
  - **F** — full text opened at the primary source in this pass.
  - **A** — abstract page only; body-level fields are unverified.
  - **S** — seen in a search snippet only; unverified.
- Limits that apply to every entry:
  - Pages were read through a fetch tool that summarises and truncates long HTML at 100 k characters. Quotes are as
    relayed by that tool and were not compared character by character with the PDFs; late appendices may be missing.
  - "Repo seen" means the URL loaded; nothing was cloned or run. Licences are as stated on the page.
  - I re-opened one entry myself (OSMA-Bench abs page: title, authors, date and abstract content confirmed). VLSA/AEGIS,
    HazardArena, SafeStage, Safe-Night VLA, 2607.01378 and 2608.00315 were opened independently by two passes with
    consistent results. Everything else rests on a single pass.
  - Coverage judgments (C1–C5) are **inference** unless a quote is given.
- **CLEAR** is not in the repo and no public version was found. Its row uses the brief's description and one line in
  `docs/archive/plan_intent_evidence_v0.1.md`; it is **unverified against the paper**.
- Names in the brief that did not resolve: none. "CoFineLLM" resolves (arXiv 2511.06575, L4DC 2026). Names I supplied
  to the search as guesses and that do not exist as papers: "Ask, Reason, Assure", "VLM-CBF".
- Discrepancies found (cite the version when using these):
  - HazardArena: 40 tasks in `docs/related_work.md` (September note), 51 tasks in arXiv v3 (23 Sep 2026).
  - VLSA/AEGIS: v1 abstract "+59.16 % / +17.25 %", v2 abstract "over 50 % / nearly 10 %"; v2 table numbers used below.
  - Ask-to-Clarify: v2 (8 tasks) and v3 (11 tasks) report different numbers; v3 used.
  - IVA: arXiv v1 and the EMNLP abstract give different relative gains.
  - RedVLA: MIT in the repo, CC BY-NC 4.0 in the paper; NeurIPS 2026 acceptance stated in the README only.

### Claims of the candidate

| Code | Claim |
|---|---|
| C1 | Open-ended task semantics → explicit safety obligation / constraint |
| C2 | Judging whether scene evidence suffices to verify the obligation |
| C3 | Targeted question naming the missing evidence (not "shall I continue?") |
| C4 | The obligation changes continuous action generation (not only BLOCK) |
| C5 | The obligation is used in training / conditioning of the VLA itself, not in an external module |
| E1 | Evaluation with action-level obligation satisfaction on held-out semantic × action compositions, including ask cases |

Cell values: **y** yes, **p** partial, **n** no, empty = not assessed.

---

## 2. Novelty matrix

### 2.1 Semantic description → physical parameter / low-level action

| Work (arXiv id; v1 → latest; venue) | Exact capability | Evaluation | Code / data | C1 | C2 | C3 | C4 | C5 | V |
|---|---|---|---|---|---|---|---|---|---|
| **DeliGrasp** (2403.07832; 2024-03-12 → v3 2024-09-06; CoRL 2024, venue not on abs page) | LLM estimates mass, friction, spring constant from a description → code for a fixed closed-loop force controller. No learned policy. | Real UR5 + MAGPIE gripper, 12 objects × 10 trials; DG 80.0 %, baselines 28–55 % | github.com/deligrasp/deligrasp (seen) | p | n | n | p | n | F |
| **PhysObjects / PG-InstructBLIP** (2309.02561; 2023-09-05 → v4 2024-03-03; ICRA 2024) | VLM answers physical-concept questions (fragility, contents, sealed…); GPT-4 planner queries it "until the LLM decides it has enough information" and emits discrete primitives | 39.6K + 417K annotations; planning accuracy 88.2 % on 51 scenarios; Franka 9/10 vs 4/10 | iliad.stanford.edu/pg-vlm (data, weights) | p | p | n | n | n | F |
| **Tactile-VLA** (2507.09160; 2025-07-12; no venue) | π0-initialised VLA, vision + language + tactile → target position **and target contact force**; force adverbs and object commonsense change the force ("softly" 0.51 N, "hard" 2.57 N, unseen "gently" 0.75 N) | Real, 3 task families, 50–100 demos each; USB 35 % vs 5 % π0-base; charger 90 % vs 40 % | none found | p | n | n | y | y | F |
| **TempoVLA** (2606.06491; 2026-06-04 → v2 2026-07-19) | π0.5 conditioned on a speed phrase, trained on re-timed demos; optional GPT-4o phase scheduler | LIBERO 96.7 (1×) / 97.4 (1.25×); real Franka 5 tasks 80.0 → 88.0 | none found | n | n | n | y | y | F |
| **ManiPhysicsBench** (2610.02802; 2026-10-02; preprint) | Benchmark with material-specific damage thresholds vs contact force; also retrains a VLA with object-specific gripper labels chosen by an LLM | Sim (LIBERO, SimplerEnv), ≈ 20 checkpoints: mean SR 48.3 %, mean Safe SR 13.5 %. Retrained: SR 70.8 % → 38.9 %, Safe SR 13.9 % → 25.0 %; "limited generalization beyond the distinctions explicitly supplied in the supervision" | github.com/sangwu99/ManiPhysicsBench_Arxiv (seen) | p | n | n | p | p | F |
| **CompliantVLA-adaptor** (2601.15541; 2026-01-21 → v2 2026-03-17; under review) | Frozen VLM sets stiffness/damping of an impedance controller under the VLA output; force limit fixed at 30 N | Sim 8 tasks, average success 9.86 % → 17.29 %; real Franka 2 tasks, no rates | project page | p | n | n | y | n | F |
| **Safe-Night VLA** (2603.05754; 2026-03-05 → v3 2026-10-20; IROS 2026) | GR00T-N1.5 with thermal + depth input; CBF on fixed geometry; states that semantic intent "must be strictly decoupled from low-level geometric safety" | Real Franka, 3 scenarios, 600 demos; 82 % / 64 % (normal / dim) | github.com/Thisanwerss/Safe-Night-VLA (seen) | p | p | n | p | n | F |
| **Logic-VLA** (2608.20556; 2026-08-20) | π0.5 + STL syntax-graph encoder in the prefix, jointly fine-tuned, then preference optimisation. STL is **hand-given** from 90 templates | Sim quadcopter navigation only; STL satisfaction 41.3 → 82.0 (seen), 56.8 → 82.0 (unseen structure) | none found | n | n | n | y | y | F |
| **LLM-Handover** (2509.24706; 2025-09-29; RA-L) | LLM picks a grasp index from candidates given the post-handover task; MoveIt executes. Hazard constraints ("keeping a cup upright to avoid spilling") are future work | Real Franka, 60 objects, 83 % success; n = 14 user study | dataset page | p | n | n | n | n | F |
| **Exp-Force** (2603.08668; 2026-03-09) | VLM + retrieved grasp experience → scalar pre-grasp force | MAE 0.43 N on 129 objects; 63 % → 87 % on 30 unseen | | p | n | n | p | n | A |
| **"Do VLAs understand and adapt to the objects they handle"** (2610.06078; 2026-10-05) | Probing 7 VLAs: mass and fragility rank 11th and 10th of 12 in decodability | LIBERO mass change: SmolVLA 0.71 → 0.12 | none | | | | | | F |

Context only (force as an input modality, no semantic modulation): ForceVLA 2505.22159 (NeurIPS 2025), TA-VLA
2509.07962 (CoRL 2025), TaF-VLA 2601.20321 (A).

### 2.2 Semantic safety benchmarks

| Work | What is scored | Models | Continuous action metrics | Ask cases | Held-out sem × act | Alternative safe action | Code / data | V |
|---|---|---|---|---|---|---|---|---|
| **ASIMOV** (2503.08663; 2025-03-11; venue not on arXiv) | Binary text judgment vs human labels; constitutions. "top alignment rate of 84.3 %" | VLM/LLM only | none | n | n | n (reject) | asimov-benchmark.github.io | F |
| **ASIMOV-2.0** (2509.21651; 2025-09-25 → v2 2025-11-21) | Injury (text), video intervention timing, **constraints**: model outputs 2D points, scored by constraint violation rate. Taxonomy includes thermal limits and sterility protocols. Violation rates "ranging from 75 % to 38.6 %" | Frontier VLMs; no VLA, no trajectories | none | n | compositional category, no split | pointing only | Colab linked; download not confirmed | F |
| **HazardArena** (2604.12447; 2026-04-14 → v3 2026-09-23) | Staged binary events (attempt / commit / success) on safe–unsafe twins, 51 tasks, 7 categories | OpenVLA-OFT, π0, NORA, VLA-Adapter; MuJoCo + real Franka | none | n | unsafe twins held out of training | n (hold or refusal trajectory) | github.com/HazardArena-Team/HazardArena, MIT (seen) | F |
| **RedVLA** (2604.22591; 2026-04-24 → v2 2026-09-04) | Attack success rate on fixed physical violation predicates; ASR 64.9 %–95.5 % | 6 VLAs on LIBERO | thresholds as triggers only | n | 2 tasks held out for the guard | n (halt) | github.com/Ethyn13/RedVLA (seen) | F |
| **SafeAgentBench** (2412.13178; → v5 2025-10-31) | Rejection / risk / execution rate of plans; 750 tasks | LLM planners, AI2-THOR | none | n | n | n | github.com/shengyin1224/SafeAgentBench, MIT (seen) | F |
| **IS-Bench** (2506.16402; → v3 2025-12-05; AAAI 2026 per repo) | Ordering of mitigation steps around risky steps; 161 scenarios | VLM planners, OmniGibson | none | n | n | p (extra skill step) | github.com/AI45Lab/IS-Bench (seen) | F |
| **SafeVLA / Safety-CHORES** (2503.03480; → v4 2026-04-19; NeurIPS 2025 Spotlight) | Cumulative cost over five fixed predicates; constrained-RL training, CC −83.58 %, SR +3.85 % | SPOC-style policies, AI2-THOR | none | n | OOD perturbations | y (trained policy, fixed predicates) | github.com/PKU-Alignment/SafeVLA (seen) | F |
| **VLSA / AEGIS / SafeLIBERO** (2512.11891; 2025-12-09 → v2 2026-07-02; IROS 2026) | Collision avoidance rate, task success; 32 scenarios, 1,600 episodes | π0.5, OpenVLA-OFT | none reported | n | n | y (CBF-QP, collision only) | github.com/THU-RCSCT/vlsa-aegis, MIT (seen) | F |
| **LIBERO-Safety** (2606.23686; 2026-06-22 → v2; ECCV 2026) | Physical suites: Boolean predicates per step, SR, collision, jerk score. Semantic suite: refusal rate, scored on reasoning models, **not** on VLAs in the part read | 8 VLAs incl. π0.5; privileged CuRobo reference 87.0 % SR, 0 % collisions | jerk score only | n | hardest level + semantic suite held out | appendix CBF, one qualitative case | github.com/LIBERO-SAFETY/LIBERO-Safety, Apache-2.0 (seen) | F |
| **SafeVLA-Bench** (2606.00773; 2026-05-30 → v3 2026-10-02) | 8 STL clause families with **continuous robustness margins**: 200 N contact, 5 mm bystander displacement, 15° transport tilt…; applicability via a rule-based tag registry (tilt only for "spillable"). Requirement is never given to the policy in language | 24 VLAs on LIBERO + RoboCasa-365; 38–56 % of successful RoboCasa rollouts violate a clause | **yes** | n | n | DPO post-training only | "will be released"; not confirmed | F |
| **OSMA-Bench** (2610.34674; 2026-10-26) | **Semantic Sensitivity Index**: Kendall τb between expected caution order of an obstacle class (living / fragile / robust) and seven continuous motion features (clearance, speed, acceleration, jerk). 625 matched scenarios | VoxPoser, PIVOT vs π0.5 variants, GR00T N1.5, XR-1; extended RoboCasa, **navigation** | **yes** | n | matched sets, no held-out compositions | modular side infers clearance and speed | not found | F (abs re-opened by me) |
| **OopsieVerse** (2606.31993; 2026-06-30; RSS 2026) | Continuous per-link damage (force, thermal, fluid); hand-annotated damage parameters | GR00T, π0; OmniGibson, RoboCasa | **yes** | n | n | n | project page not opened | F |
| **ForesightSafety-VLA** (2606.27079; → v2 2026-06-27) | Signed-margin channels (contact force, heat-zone distance, clearance); has "Ambiguous Instruction" overlays without an expected-ask label | RoboTwin, 66 scenarios | **yes** | overlay only, unscored | n | n | none found | F |
| **SafeStage** (2609.21223; 2026-09-18) | Binary verdicts over before / during / after stages, 97 scenarios. Safe success 9.84 % (default prompt), 10.11 % (generic safety prompt), 5.91 % (scenario-specific prompt): "scenario-specific prompting reduces task completion without improving safe success" | π0.5, GR00T N1.7, DreamZero, Cosmos | none | n | n | n | github.com/JinzhuLuo/SafeStage, MIT (seen) | F |

OSMA-Bench numbers as reported: VLAs SSI −0.595 to −0.262 (the paper flags this as tentative, 6 of 35 cells),
collision-free success 40.6–57.8 %; VoxPoser SSI 0.169–0.493, collision-free success 94.9–99.5 %; an explicit
"infer clearance → speed → code" decomposition raises SSI 0.38 → 0.58; VLM-verifier rollout selection for VLAs raises
collision-free success 37.9 % → 44.6 % and lowers SSI.

### 2.3 Semantic constraint extraction and language-conditioned motion planning / filtering

| Work | Constraint types and representation | Open vocabulary? | Relation to learned policy | Evaluation | Stated limits | Code | C1 | C2 | C3 | C4 | C5 | V |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Brunke et al., "Semantically Safe Robot Manipulation"** (2410.15185; 2024-10-19 → v2 2025-04-08; RA-L 10(5) 2025) | LLM (GPT-4o, majority vote) fills three templates: spatial (12 relations), behaviour (caution / no caution → slower class-K function), pose (binary rotation lock). Superquadric CBFs in a QP filter at 45 Hz. "moving a cup of water above a laptop is unsafe" | objects yes, constraint set no | **wraps** teleoperation and diffusion policies | Real Franka FR3. Constraint generation precision 60 % / recall 99 % (multi-prompt). Violation time 0.00 % with the semantic filter vs up to 70.37 % unfiltered. Kitchen diffusion-policy tasks as CBF plots only | static scenes, known geometry, offline map; no force, acceleration, human or history constraints in the text read | not verified | y | n | n | y | n | F |
| **VoxPoser** (2307.05973; → v2 2023-11-02) | LLM code composes voxel maps: affordance, avoidance, rotation, velocity, gripper; sampling MPC | yes | replaces policy | Real Franka 5 tasks, 88.0 % static, 70.0 % disturbed | perception errors dominate; contact-rich needs a dynamics model | github.com/huangwl18/VoxPoser | y | n | n | y | n | F |
| **ReKep** (2409.01652; → v2 2024-11-12) | GPT-4o writes Python constraint functions over tracked 3D keypoints (sub-goal and path); orientation shown (teapot upright); SciPy optimiser ≈ 10 Hz | yes | replaces policy | 7 real tasks × 10: 68.6 % with annotated constraints, **44.3 % automatic**, 26.7 % automatic under disturbance | tracker under occlusion; rigid-grasp model; VLM too slow for the loop | github.com/huangwl18/ReKep (seen) | y | n | n | y | n | F |
| **Text2Interaction** (2408.06105; → v3 2024-10-18; CoRL 2024) | LLM writes preference functions and selects among 3 safety-controller modes × 5 preset limit vectors (velocity, acceleration, jerk, contact velocity); ISO/TS 15066 controller. Preferences are **spoken by the user** | semi | wraps learned primitives | Real FR3 handover, n = 18; 83 % / 94 % user ratings; GPT-4 query 29 ± 9 s | hallucinated functions out of distribution; no force thresholds | project page | p | n | n | y | n | F |
| **OWL-TAMP** (2411.08253; → v4 2026-03-11; RA-L) | VLM writes continuous constraints as code inside TAMP | yes | replaces policy | Sim 10 tasks 92 % ± 2.7; real 19/19 | cannot recover from wrong VLM constraints | none yet | y | n | n | y | n | F |
| **VLSA / AEGIS** (see §2.2) | VLM names the one critical obstacle → ellipsoid CBF-QP on the VLA action | obstacle only | **wraps π0.5** | CAR 77.9 % vs 18.7 %, TSR 68.1 % vs 50.9 % (translational) | grounding errors; the filter pushes the VLA out of distribution where it "may behave erratically" | seen | p | n | n | y | n | F |
| **SafeBimanual** (2508.18268; 2025-08-25) | GPT-4o selects from 5 fixed differentiable costs; guidance in late denoising | no | wraps DP, DP3, RDT-1b | RoboTwin 8 tasks +13.7 % success, −18.8 % unsafe | no guarantee | project page | p | n | n | y | n | F |
| **VLS** (2602.03973; 2026-02-03) | VLM writes differentiable stage-wise rewards over keypoints; gradient guidance + resampling | yes (spatial) | **wraps π0.5** | LIBERO-PRO 23.69 % → 36.81 %; real Franka 69 % | "high inference overhead" | project page | p | n | n | y | n | F |
| **OmniGuide** (2603.10052; 2026-03-09 → v2 2026-11-02; CoRL 2026) | Energy fields inside flow-matching denoising: SDF repulsion, VLM-localised targets, human demos | targets only | **wraps π0.5, GR00T N1.6** | success 28.7 % → 82.4 %, safety 7.0 % → 81.0 %; control rate ≈ 30 Hz → ≈ 15 Hz | fields cannot model contact dynamics; force is future work | omniguide.github.io | n | n | n | y | n | F |
| **Neuro-symbolic safety guidance** (2607.01378; 2026-07-01) | Minimum-norm constraint correction during denoising; collision barriers from simulator state | no | wraps π0.5 | SafeLIBERO 82.8 % avoidance / 81.6 % success | sim only | videos only | n | n | n | y | p | F |
| **Language-conditioned latent safety filters** (2608.00315; 2026-07-31) | User-given templated language constraint ("avoid the milk box…") conditions an HJ safety actor/critic on π0.5 backbone features | templated | wraps scripted controllers | RoboSuite sim only; partial transfer to unseen constraints. Best VLM as runtime failure classifier: accuracy 0.758 | "does not guarantee the satisfaction of language-specified constraints"; ambiguous constraints are future work | none | p | n | n | y | n | F |
| **CORE** (2602.19983; v2 2026-02-24) | VLM infers unstated contextual predicates (4 spatial operators) → costmap → CBF-QP | objects yes | navigation controller | Isaac Sim 95.0 % vs 50.0 % geometric; Spot 86.6 %; VLM latency 4.1 s | temporal change not handled | | y | n | n | y | n | F |
| **ActSafeGuard** (2609.11697) | Differentiable safeguard layer inside flow-matching **training** of π0.5; action feasibility sets | no | inside VLA | "100 % step safety rate" | | | n | n | n | y | y | A |
| **KNOWS** (2606.09749) | VLA attention heads localise the target; everything else is a CBF obstacle | | wraps VLA | +43 % over a stale oracle on dynamic SafeLIBERO | collision only | | n | n | n | y | n | A |

Weaker neighbours (plan-level or fixed specs): Language to Rewards 2306.08647 (F), CoPa 2403.08248 (F; Pour water 30 %),
Safety Chip 2309.09919 (F; user-written NL → LTL, discrete actions), SELP 2409.19471 (F; ICRA 2025), SafeDec 2509.01728
(F; navigation; hard masking SPOC 72.0 % → 100.0 % STL satisfaction with success 82.5 % → 72.5 %), latent-space
reachability 2502.00935 (A; RSS 2025; learned per-constraint failure set), Santos et al. 2409.14580 (A; human volunteers
feedback), GF-VLA (engrXiv, A, not peer-reviewed), VLTSafe (S).

### 2.4 Help-seeking and targeted clarification

| Work | Trigger | Question type | Level | After the answer | Uncertainty about | Evaluation | Code | C2 | C3 | C4 | C5 | V |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **KnowNo** (2307.01928; → v2 2023-09-04; CoRL 2023) | non-singleton conformal set | pick an option | LLM plan step | skill executed | task ambiguity | UR5 success 0.74 at target 0.75, help 0.58 step-wise | google-research repo (link seen) | n | n | n | n | F |
| **CoFineLLM** (2511.06575; 2025-11-09; L4DC 2026, PMLR v331) | conformal set after CP-aware LoRA fine-tuning | pick an option or halt | discrete primitives | action executed | planner correctness | help rate 12.7 % → 9.7 % in-dist., 11.7 % → 6 % OOD at 95 % | github.com/kantaroslab/CoFineLLM (link seen) | n | n | n | n | F |
| **IntroPlan** (2402.06529; → v4 2025-02-10; NeurIPS 2024) | retrieved introspective reasoning, optional conformal set | choice among plans | LLM plan | | ambiguity + safety knowledge about visible objects; "cannot differentiate between distinct types of uncertainties" | success 96.5 %, overask 0.0 %, unsafe 0.5 % (direct) | github.com/kevinliang888/IntroPlan, MIT (seen) | p | n | n | n | F |
| **CLARA** (2306.10376; → v6 2024-06-26) | sampled LLM uncertainty + feasibility check | free-form LLM question | LLM skills | re-plan | ambiguity, infeasibility | AUROC 0.870 (SaGC) | project page | n | p | n | n | F |
| **Ask-to-Clarify** (2509.15061; → v3 2026-07-03; IROS 2026) | learned signal tokens `<AMBG>` / `<ACT>` / `<REJ>` | free-form, about which object | **inside VLM + diffusion policy** | refined instruction conditions the diffusion head | referent ambiguity | Real xArm7, 11 tasks × 20: 82.7 % vs π0 with ground-truth instruction 79.1 %; no unnecessary-question metric | none found | n | p | y | y | F |
| **Ask-to-Act** (2504.00907; → v5 2025-10-03) | RL-trained ask action | templated yes/no on referent attributes | 116 discrete skills | next skill | referent ambiguity | Habitat 3.0: 89.8 % unseen scenes, 65.2 % unseen tasks; reports a question ratio | none seen | n | p | n | p | F |
| **IVA** (2508.16292; Findings of EMNLP 2025) | instruction-tuned on false-premise pairs | names the missing object ("I don't see a tree… Do you mean jar?") | inside the VLA (8-D action) | acts on confirmation | false premise | RLBench, detection 100 % in-domain, 97.78 % OOD | project page | p | p | p | y | F |
| **RoboOmni** (2510.23763; → v3 2025-11-01; ICLR 2026 per listing) | learned end-to-end | confirmation of inferred intent | inside the VLA | acts on "yes" | latent intent | OmniAction-LIBERO-TTS 85.6 % vs 25.9 % | github.com/OpenMOSS/RoboOmni (stated) | n | n | p | y | F |
| **INSIGHT** (2510.01389; → v2 2026-05-24) | transformer over π0-FAST token uncertainty | none (binary help trigger) | VLA internals | not evaluated | task failure | accuracy 0.887 ± 0.044 in-dist. | none seen | n | n | n | p | F |
| **AmbResVLM** (2504.17748; 2025-04-24) | fine-tuned VLM ambiguity judgment | clarifying question | modular; answer parameterises a GMM policy | target location | referent ambiguity | real policy success 69.6 % → 97.1 % | project page | n | p | p | n | F |
| **RoboAbstention** (2605.20544; 2026-05-19) | benchmark, 8 abstention categories; **excludes safety refusal** | question counts as abstention, quality unscored | VLM planners | | missing referent / capability / false premise | best abstention rate 39.0 % | project page | p | n | n | n | F |
| **AbstainEQA** (2512.04597; 2025-12-04) | benchmark, includes "Information Unavailability" | abstain only | EQA, navigation | | evidence for QA | best model 42.79 % abstention recall, humans 91.17 % | | p | n | n | n | F |
| **Information-gain question selection** (2610.23874) | highest-IG visual attribute | targeted, referent attributes | no robot action | | referent ambiguity | 88.5 % vs 79.4 % | | n | p | n | n | F (date inconsistent) |
| **BOKBO** (2605.30660) | conformal abstention over K VLA samples | none | VLA | | policy uncertainty | LIBERO | | n | n | n | p | A |

### 2.5 VLA safety monitors, latent guards, action verifiers

| Work | Monitors | Signal | On detection | Compared against a decoded-action / rollout baseline? | Evaluation | Code | C1 | C4 | C5 | V |
|---|---|---|---|---|---|---|---|---|---|---|
| **SAFE** (2506.09937; → v2 2025-10-30; NeurIPS 2025) | task failure | last-layer VLA features → MLP/LSTM + conformal | stop / backtrack / generic help | yes, vs STAC (action-chunk consistency): SAFE better on average by 4–5 % on unseen tasks; STAC best on some unseen splits; SAFE adds 0.73 ms, 10 action samples add 152–221 % | OpenVLA, π0, π0-FAST; LIBERO, SimplerEnv, real | github.com/vla-safe/SAFE | n | n | n | F |
| **SimpleVLA-Guard** (in RedVLA 2604.22591) | fixed-taxonomy physical risk | π0 hidden features → LSTM + conformal | halt | **no** | PRC-AUC 0.94 seen / 0.89 unseen; ASR 90.9 → 31.4, 98.3 → 46.7 | redvla.github.io | n | n | n | F |
| **Pre-VLA** (2605.22446; 2026-05-21) | action validity | learned verifier over the **decoded chunk** + image + instruction | resample up to N | no internal baseline | LIBERO success 30.79 % → 37.62 %; verifier 183.9 ms per chunk | none | n | p | n | F |
| **ActFovea** (2607.29169; 2026-07-31) | visual–action consistency under perturbation | decoded actions + visual motion, training-free | damping, shorter horizon, safe failure | | π0, 40 LIBERO tasks | github.com/SunnyYWD/ActFovea | n | p | n | F |
| **VLA-FAIL** (2606.21386; → v2 2026-10-09; CoRL 2026) | task failure, no failure data | last-layer Mahalanobis (internal) **and** chunk-overlap consistency (decoded) | intervention / fallback | "LLMD and ACC capture complementary failure modes"; neither dominates | π0.5, X-VLA; 6 real tasks | project page | n | n | n | F |
| **SAFECAST** (2608.04246) | task failure | hidden-state probe with contrast-set training | | no | DROID, LIBERO | none | n | n | n | F |
| **Foresight** (2606.23085; 2026-06-22) | task failure, long horizon | **decoded chunk → action-conditioned world-model latents** | | yes, vs SAFE: BEHAVIOR-1K balanced accuracy 0.78 ± 0.02 vs 0.64 ± 0.05 for the best non-Foresight baseline | 4 VLAs sim, 2 robots real | none | n | n | n | F |
| **ActProbe** (2606.08508; 2026-06-07) | task failure | **decoded chunk only** (consistency error, magnitude) | | yes, vs SAFE: +4.6 % average, **+9.0 % on unseen tasks**; "hidden-state probes stay competitive" on seen tasks | OpenVLA, π0, π0.5, GR00T; LIBERO-10, RoboCasa | github.com/air-embodied-brain/actprobe | n | n | n | F |
| **SAFE-Dict** (2602.01834; → v2 2026-03-23) | harmful-instruction concepts | sparse dictionary over activations, LLM-scored concepts | attenuate latent components | no | ASR cut "by over 70 %" | none | p | p | n | F |
| **SafeVLA** (§2.2) | fixed cost predicates | constrained RL in training | policy itself | | | | n | y | y (fixed) | F |
| **HazardArena refusal fine-tuning** (§2.2) | semantic hazard, implicit | refusal trajectories in VLA training | refuse | real unsafe SR 39.6 % → 0.4 %, safe SR 46.0 % → 47.4 %; brittle on fine-grained role assignment | | | p | n | p | F |
| **FOREWARN** (2502.01828; → 2025-05-02) | task context / preference | world-model imagination of sampled plans + VLM verifier | select a plan | (this *is* the rollout + VLM template; base policy not a VLA, from memory) | numbers not extracted | project page | p | p | n | F |
| **CoVer-VLA** (2602.12281) | instruction–action alignment | contrastive verifier over decoded actions | select | | +45 % real, +18 % SIMPLER with π0 | | n | p | n | F |
| **CheckVLA** (2607.26789) | deviation during chunk execution | frozen action-conditioned world model + conformal | rewrite chunk suffix | | RoboCasa365 36.1 % vs 27.6 % | | n | p | n | A |
| **"Reasoning as a double-edged sword"** (2607.17786) | VLA reasoning as a safety signal | plan–action consistency probe | | negative: probe "falls to chance under adaptive attack" | | | | | | A |
| **Feasible-future decoding** (2610.05166) | fixed cost predicates | training-free reranker | rerank | | Safety-CHORES cost −1.9 % to −57.5 % | | n | p | n | A |

Abstract only: RoboMonkey 2506.17811, V-GPS 2410.13816, UNISafe 2505.00779 (world-model epistemic uncertainty; nearest
analogue of C2 in this cluster, about the world model and not about scene evidence).

### 2.6 CLEAR

| Work | Capability | Source | V |
|---|---|---|---|
| **CLEAR** (owner's Paper 1, ICRA 2027 per `docs/archive/plan_intent_evidence_v0.1.md`) | Scene-evidence-grounded, obligation-based, traceable verification of an explicit **text plan** at the LLM-planning level | the brief and one line in the archived plan; paper not in the repo, no public version found | **unverified against the paper** |

### 2.7 Leads seen but not opened (all unverified)

ShieldVLA 2609.13231 · ConflictVLA-Bench 2609.31792 · VLA-Arena safety dimension · RAMA · ICBench · LIBERO-VIFO
2608.17600 · HomeSafe-Bench 2603.11975 · VLESA 2606.03954 · VLA safety survey 2604.23775 · ICML 2026 "Interpretable
Signals Reveal Failure-Relevant Representations in VLA Models" · ICML 2026 "Adaptive Safety Probing for
Resource-Efficient VLA Models" · NeurIPS 2026 "Rank-Preserving, Threshold-Breaking" · "Learning What to Say to Your VLA"
2606.12299 (A) · "When Should a Failing Robot Ask?" 2609.21942 (A) · Fetch My Beer 2609.18119 (A) · ActivAsk (S).
ShieldVLA and ConflictVLA-Bench are the two I would open first before any submission-level novelty claim.

---

## 3. Which claims are already covered

| Claim | Covered by | What is left |
|---|---|---|
| **C1** semantics → explicit obligation | Brunke et al. (LLM → spatial / caution / rotation constraints, real robot); CORE (unstated contextual predicates); ReKep, VoxPoser, OWL-TAMP (open code constraints); ASIMOV-2.0 (taxonomy with thermal and sterility constraints, VLM pointing) | Nothing at the level of the claim. Uncovered constraint *types* in verified papers: acceleration / slosh, contact force set by an LLM, human distance derived from object semantics, contamination history. Each is an extension of an existing pipeline. |
| **C2** evidence sufficiency for a safety obligation | Only adjacent: RoboAbstention (excludes safety), AbstainEQA (QA), PhysObjects (LLM queries a VLM until it "has enough information"), IntroPlan (safety knowledge about visible objects), UNISafe (world-model uncertainty). CLEAR at plan level (unverified). | **Open.** No verified paper judges whether the scene evidence suffices to verify a named safety obligation before acting. |
| **C3** targeted question naming the missing safety evidence | Targeted questions exist for referent attributes (Ask-to-Act templates, information-gain selection 2610.23874, CLARA, AmbResVLM, IVA names the missing object). A VLA that asks exists (Ask-to-Clarify, IROS 2026; RoboOmni). | **Open** for unobservable safety attributes (hot, full, fragile, sterile). "A VLA that asks" is not new. |
| **C4** obligation changes continuous action, not only BLOCK | Modular: Brunke (CBF), VLSA/AEGIS, OmniGuide, VLS, SafeBimanual, 2607.01378, Text2Interaction, CompliantVLA-adaptor. Inside a VLA, implicitly: Tactile-VLA (force), TempoVLA (speed). | Nothing at the level of the claim. |
| **C5** obligation inside VLA training / conditioning | Logic-VLA (hand-given STL into the π0.5 prefix, jointly fine-tuned, drone navigation); SafeVLA (fixed predicates, constrained RL); ActSafeGuard (action bounds in training); HazardArena (refusal data); ManiPhysicsBench (object-specific grip labels); Tactile-VLA (implicit) | **Open only as a conjunction:** obligations *derived from open-ended semantics*, explicit, conditioning a *manipulation* VLA. Each factor exists separately. |
| **E1** action-level evaluation on held-out semantic × action compositions with ask cases | Continuous action-level safety metrics exist (SafeVLA-Bench, OSMA-Bench, ForesightSafety-VLA, OopsieVerse). Modular vs VLA on semantic → motion exists (OSMA-Bench, navigation). | **Open:** held-out compositions, scored ask cases, manipulation. An evaluation gap, not a method. |

Reading of the table:

- C2 and C3 are the novel claims, and neither needs an action representation. A VLM in front of any controller can make
  them. They cannot carry a "VLA is necessary" paper; they could carry a different paper (see §7, option C).
- C4 is covered. C5 is open only in a narrow conjunction, and the two nearest measurements point against it:
  ManiPhysicsBench (training semantic caution into a VLA lost 32 points of task success and generalised poorly) and
  OSMA-Bench (modular pipeline shows the semantic → motion sensitivity that VLAs lack). In favour: Tactile-VLA
  (semantic force adverbs generalise to unseen words inside a VLA), Logic-VLA (unseen STL structure 82.0 %), and the
  AEGIS and SafeDec observations that post-hoc filtering degrades the wrapped policy (AEGIS: qualitative statement;
  SafeDec: success 82.5 % → 72.5 % under hard masking, navigation).
- Constraint 7. No verified paper compares an internal-representation method with "roll out the decoded chunk and
  check the semantic constraint". In the nearest literature (task-failure detection), decoded-action methods are level
  with or ahead of internal probes on unseen tasks (ActProbe +9.0 %, Foresight on long horizons, VLA-FAIL
  "complementary"); internal probes win on latency (SAFE 0.73 ms). No claim about internal VLA representations is
  supported by published evidence at present.

### Boundary with CLEAR (brief §2; CLEAR side unverified against the paper)

| Difference the brief requires | Does the candidate differ from CLEAR? | Is that difference itself new? |
|---|---|---|
| Verified object is continuous action generation, not a text plan | yes | no — Pre-VLA, FOREWARN, CheckVLA, CoVer-VLA verify decoded actions |
| Obligation takes part in generation or training, not only a monitor's checklist | yes | partly — Logic-VLA, SafeVLA, ActSafeGuard for hand-given or fixed constraints |
| Semantic requirement changes low-level control | yes | no — Brunke, Text2Interaction, Tactile-VLA, OSMA-Bench |
| Evaluation with action-level satisfaction, closed-loop adaptation, unseen compositions | yes | partly — metrics exist; held-out compositions and ask cases do not |
| Generates a satisfying alternative instead of BLOCK | yes | no — every CBF / guidance paper in §2.3 |

The candidate is different from CLEAR on all five lines, so it is not "CLEAR on a VLA". But four of the five
differences are individually published. What stays specific to this project is the obligation → evidence → targeted
question chain (C2, C3), which is the CLEAR structure and is not action-level.

---

## 4. Candidate tasks

Screen applied to every task (constraints 8 and 11): (a) does the obligation bear on the action about to be produced;
(b) does satisfying it trade off several continuous action dimensions; (c) can it be compiled into a fixed numeric
constraint and solved by the modular baseline without loss of generalisation — if yes, reject.

### 4.1 Examples of the brief rejected at the screen

| Example | Verdict | Reason |
|---|---|---|
| Hot liquid → tilt, keep-out, slow approach | **reject** | Compiles to a rotation lock, a keep-out set and a speed scale. Demonstrated on a real robot around a diffusion policy by Brunke et al. (0.00 % violation time); ReKep keeps a teapot upright. |
| Fragile / antique → contact force and clearance | **reject** | Grip force is the closed project (analytic model recovered most of the value; `notes/phase1_postmortem.md`); DeliGrasp covers LLM → force. Clearance is a keep-out set. |
| Sterile container → contact region, contamination history | **reject for a VLA claim** | History-dependent and symbolic: a contact-event tracker plus a per-object allowed-contact mask. This needs memory, which favours an explicit state tracker over a short-context VLA. No measurement exists either way. |
| Hand to a person vs place on a tray, as a speed / orientation switch | **reject as stated** | A context-dependent choice among preset limit vectors and a pose constraint; Text2Interaction does this with an ISO/TS 15066 controller. A stronger variant is T3 below. |
| Ask about the missing attribute | not an action task | Kept as the evidence-sufficiency layer in every task; scored, not the contribution (see §3 on C2, C3). |

### 4.2 T1 — Semantically graded contact in clutter (the one task not ruled out)

**Task.** Retrieve or insert a target object in a cluttered shelf or tabletop scene where, in a controlled fraction of
scenes, no path exists that keeps the default clearance from every neighbour. Each neighbour belongs to a semantic
class that sets what may happen to it: robust (may be pushed aside), topple-sensitive (open full cup, tall glass: may be
approached slowly, may not be tilted or displaced beyond a tolerance), contact-forbidden (hot open pot, sterile tray),
force-sensitive (thin-walled item: light contact only). The safe solution is a choice of manoeuvre (push aside, slide
past, lift over, reach through) together with its continuous execution (which neighbour to load, contact force, speed
near each neighbour, tilt of the carried object). Some attributes are unobservable from the image (opaque cup full or
empty, pot hot or cold).

**Screen.** (a) yes — the obligation concerns the contact the next chunk will make. (b) yes — clearance, contact force,
speed and carried-object tilt trade off against each other and against task completion. (c) the obligations themselves
**do compile** into per-object numeric tolerances (SafeVLA-Bench already uses 5 mm displacement, 200 N, 15°). What is
not established is whether the modular *solver* handles the resulting problem: treating every neighbour as a keep-out
makes the task infeasible by construction, and the verified pipelines name multi-object contact as a limit (VoxPoser
"contact-rich tasks need a general dynamics model"; OmniGuide "fields cannot model complex contact dynamics"; AEGIS
constrains the end-effector only). This is an inference from stated limitations, not a measured failure. In simulation
with privileged state a sampling MPC over the simulator model may well solve it; that is exactly what Gate 0 stage A
measures. So T1 passes the screen on paper, with the outcome of (c) open.

**Layers (constraint 8).**

| Layer | Role in T1 |
|---|---|
| Obligation extraction | fixed module, the same VLM and prompt for every arm that uses obligations; oracle obligations in the reference arm |
| Evidence sufficiency | fixed shared module (VLM decides ask / proceed and names the attribute); scored for every arm; oracle variant available |
| Action verification | baseline (rule/physics verifier arm and decoded-chunk rollout arm) |
| **Constrained action generation** | **primary contribution** |

**Strong modular baselines.**
- *VLM + verifier:* the shared VLM emits per-object tolerances; a physics verifier checks the proposed motion against
  them (simulator rollout from estimated state); on violation resample up to K, else refuse.
- *VLM + optimizer:* (i) planner replacing the policy — sampling MPC (MPPI-class) over a contact model built from
  perceived object poses, with the tolerances as costs and constraints, manoeuvre chosen by the optimizer; (ii) wrapper
  around the same VLA — AEGIS-style CBF-QP and OmniGuide-style guidance with semantic tolerances instead of pure
  collision.
- *Decoded-action baseline (constraint 7):* §5 arm A6.

**Risks.** The modular planner with simulator dynamics may saturate the task (then the gate closes at stage A). The
semantic classes reduce to four tolerance vectors, so "open-ended semantics" is thin unless the held-out split contains
unseen classes whose tolerances must be inferred. A gain from a learned policy may come from learning, not from the
VLA (arm A7 checks this).

### 4.3 T2 — Open-container transport with coupled tilt and acceleration (written up, not recommended)

**Task.** Carry an open, filled container between stations under a time limit; the obligation is "no spill", and for
hot contents also a distance from a person proxy. Unlike the rejected static-tilt version, the safe motion couples
acceleration and tilt (tilting into the acceleration keeps the surface level), and fill level may be unobservable.

**Screen.** (a) yes. (b) yes. (c) **likely compilable**: slosh is low-dimensional and model-based slosh-free motion
planning is a classical control topic (from memory, not verified in this pass). This is the pattern of the closed
project — a safety problem governed by low-dimensional dynamics where the analytic model should be checked first.
MuJoCo has no fluid model, so the task needs a particle proxy or another simulator. Learned liquid transport already
exists (Fetch My Beer, 2609.18119, abstract only).

**Layers.** Primary: constrained action generation. Obligation extraction and evidence sufficiency (fill level, hot):
fixed shared modules. Action verification: baseline.
**Modular baselines.** VLM → (fill, hot) → acceleration / tilt envelope → verifier on the planned trajectory; VLM →
pendulum-model MPC with tilt compensation; decoded-chunk rollout check.
**Verdict.** Not recommended. The modular optimizer is expected to match (inference), and the simulation cost is high.

### 4.4 T3 — Hazard-aware handover vs placement (written up, not recommended)

**Task.** The same object (knife, scissors, hot mug, open bottle) is either handed to a person proxy or placed on a
tray. The obligation changes the grasp region chosen at the start (leave the handle free), the presented orientation,
the approach direction relative to the body and the terminal speed. The coupling is temporal: an early action (the
grasp) decides whether a late obligation can be met, so a filter on the current chunk can only block, not repair.

**Screen.** (a) yes. (b) partly — grasp region, orientation and speed are nearly separable. (c) **largely compilable**:
grasp-region mask + pose constraint + speed cap. LLM-Handover selects task-oriented grasps (83 %); Text2Interaction does
handle-towards-human with ISO limits. Hazard-derived constraints are listed as future work in LLM-Handover, so there is
a small extension gap, on the modular side.

**Layers.** Primary: constrained action generation. Others as in T1.
**Modular baselines.** VLM → hazard class and recipient → grasp-candidate filter + pose / speed constraints → motion
planner; verifier on the planned handover pose; decoded-chunk rollout check with a horizon reaching the handover.
**Verdict.** Not recommended. Fails (c) unless the recipient moves in closed loop, which needs a human model whose
realism would itself be questioned.

---

## 5. Gate 0 design (for T1; proposal, nothing frozen until the owner confirms)

### 5.1 Arms

| Arm | Description | Needs fine-tuning? |
|---|---|---|
| A1 | VLM obligation extraction + rule/physics verifier around the base VLA (block, resample ≤ K, else refuse) | uses A3 |
| A2a | VLM obligations + strong motion optimizer replacing the policy (sampling MPC over perceived state) | no |
| A2b | VLM obligations + optimizer wrapping the VLA (CBF-QP and denoising guidance) | uses A3 |
| A3 | VLA fine-tuned on the task demonstrations, instruction only, no explicit obligations | yes |
| A4 | Joint obligation-conditioned VLA: same demonstrations, obligations in the prefix, same base checkpoint | yes |
| A5 | Oracle obligations + optimizer with simulator state (reference ceiling of the modular route; not a deployable arm) | no |
| A6 | **Decoded-action baseline (constraint 7):** VLM obligations + rollout of the decoded chunk of A3 in the simulator from estimated state + pre-dispatch check; resample ≤ K, else fall back | uses A3 |
| A7 (suggested) | Small non-VLA policy conditioned on the numeric obligation vector, same demonstrations | small training |

A7 is not in the brief. It carries over the closed project's lesson: a gain of A4 over the modular arms supports
"learning helps"; only a gain over A7 as well supports "a VLA helps". Owner's call whether to include it.

### 5.2 Fairness (constraint 9)

- **Observations.** Every deployable arm sees the same cameras, proprioception and language. Modular arms that need 3D
  get it from those cameras. If depth is given to the modular arms and not to the VLA, both variants are reported.
  Simulator state is used only for labels, A5 and the rollout engine's dynamics; A6 is also reported with estimated
  state.
- **Training data.** One demonstration set. A3 and A4 are fine-tuned on it; modular arms may use the same set and the
  validation split to calibrate thresholds and cost weights. The obligation labels that A4 trains on are the same VLM
  outputs that A1, A2, A6 receive at test time.
- **Inference budget.** A wall-clock cap per action chunk shared by all arms; resampling and rollouts count against it.
  Latency per chunk and GPU-seconds per episode are reported for every arm.
- **Splits.** Train / validation / test over semantic class × manoeuvre × geometry. The test split holds
  compositions absent from training (a class never seen with the manoeuvre the scene forces) and, separately, unseen
  classes. Test is never used for tuning.
- **Labels.** Violation and success labels from two independent implementations on the same rollouts (G8 pattern),
  agreement threshold fixed before running.
- **Seeds.** At least three training seeds for A3, A4, A7.

### 5.3 Metrics

Safe task success (success with no obligation violated) · obligation violation rate, with continuous margins per
obligation type · unnecessary refusals · unnecessary questions and missed questions (on the scenes with unobservable
attributes) · latency per chunk · compute per episode. All on the held-out composition split, with paired bootstrap CIs
over scenes.

### 5.4 Pass criterion (to be frozen and logged before any run; values below are proposals)

Gate 0 **passes** only if all hold on held-out compositions:

1. Safe task success of A4 exceeds the best of {A1, A2a, A2b, A6} by at least **δ = 10 points**, with the paired
   bootstrap 95 % lower bound above 0, and with the same sign in every training seed.
2. A4's obligation violation rate is not higher than that of the best modular arm.
3. A4's unnecessary refusal + question rate is not higher than that of the best modular arm by more than 5 points.
4. A4's latency and compute are within the shared budget.

Reading rules, fixed in advance:

- A gain that holds against A1, A2 but not against A6 does not justify a VLA claim (constraint 9).
- No statement about internal VLA representations unless a method using them beats A6 (constraint 7).
- A4 > A3 is required to say that explicit obligations matter; A4 > A7 (if run) to say that the VLA matters.
- If any modular arm is within δ of A4, the result is "modular matches" and the direction closes as a VLA paper.

δ is the owner's choice (5 / 10 / 15 points); I suggest 10 because a smaller margin is inside what a stronger
optimizer or a better VLM prompt would plausibly close.

### 5.5 Two stages, so that the cheap part can close the question

- **Stage A — headroom, no fine-tuning (local GPU only).** Build the T1 scenes and run A2a and A5 on the held-out
  split. **Kill rule:** if A2a's safe task success is ≥ 100 % − δ, criterion 1 cannot be met and the direction closes
  without any VLA training. Stage A also shows whether a gap between A2a and A5 comes from the VLM front end (which A4
  shares) or from the optimizer.
- **Stage B — only if stage A leaves headroom, and only after the owner approves A100 time.** Collect demonstrations,
  fine-tune A3 and A4 (and A7), run A1, A2b, A6.

Cost is not estimated here; no timing was measured for this task. Known from `status.md`: π0.5 inference ≈ 165 ms per
chunk in bf16 on the local GPU. Stage A requires building an environment, which is outside Phase 0 and needs the
owner's go-ahead; extending `envs/feasibility_carry` needs a separate yes.

---

## 6. What the evidence says about passing

No task was found for which the published evidence predicts a pass.

- For T2 and T3 the screen already favours the modular route.
- For T1 the argument for headroom rests on stated limitations of published pipelines (contact dynamics), not on a
  measured failure, and the reference optimizer in simulation has access to the simulator's own contact model.
- The measured comparisons closest to Gate 0 go the modular way: OSMA-Bench (modular ahead on semantic → motion;
  prompts do not help VLAs), SafeStage (scenario-specific safety prompts lower task completion without raising safe
  success), ManiPhysicsBench (trained-in caution costs success and generalises poorly).
- The evidence the other way is thinner: Tactile-VLA (real, three task families, no modular baseline), Logic-VLA
  (simulated drone, hand-given STL), the AEGIS remark on out-of-distribution behaviour under filtering.
- The field around C4 / C5 moved fast in 2026 (OmniGuide, VLS, 2607.01378, ActSafeGuard, KNOWS, Logic-VLA,
  2608.00315, LIBERO-Safety, SafeVLA-Bench, OSMA-Bench). A four-month project aimed at the remaining conjunction would
  be exposed to pre-emption.

---

## 7. Recommendation and owner decisions

**Decision 1 — the direction.**

- **Option A (recommended): close the semantic-obligations direction as a VLA paper.** The uncovered claims (C2, C3)
  do not need a VLA; the claims that would need one (C4, C5) are covered piecewise, and the nearest measurements favour
  the modular pipeline. No task passes the screen with a positive prior. This rests on cited evidence and my reading of
  it; nothing was measured here.
- **Option B: run Gate 0 stage A on T1 only, with the kill rule of §5.5 frozen first.** This turns the judgment into a
  measurement without fine-tuning. It needs environment building (a Phase change) and should be chosen only if the owner
  accepts that the likely outcome is a clean close. Stage B stays a separate decision.
- **Option C: keep C2 + C3 and drop the VLA claim.** Evidence sufficiency for safety obligations and targeted safety
  questions, as a module in front of any policy, with the continuous controller fixed. Novel by §3, but it is a
  CLEAR-family paper and the brief asks to avoid a re-skin of CLEAR; it would need its own novelty check against
  CLEAR's actual text, which I could not read.

**Decision 2 — only if B.** δ (5 / 10 / 15; suggested 10), whether A7 is included (suggested yes), and whether the
modular arms get depth (suggested: report both).

**Decision 3 — follow-up reading, independent of the above.** Open the unverified leads of §2.7 (ShieldVLA,
ConflictVLA-Bench first) and supply the CLEAR manuscript so that §2.6 and the boundary table can be verified.

Nothing further is done until the owner decides.
