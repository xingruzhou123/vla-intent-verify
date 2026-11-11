# Phase 0 addendum — VLA-native semantic-safety failures

**Date:** 2026-11-11 · **Branch:** `semantic-obligations` · **Follows:** `notes/phase0_semantic.md`
**Status:** paper study only. Nothing was built, run, collected or trained. Every number is cited from the paper named
next to it; none was measured in this project.

**Framing of this note (owner's request).** The question is no longer "is a VLA necessary versus a modular pipeline"
but "VLAs are being deployed; which semantic-safety failures exist specifically in the VLA paradigm, and are they
solved?" Modular pipelines are a reported reference, not the bar to beat.

> This framing differs from the Gate-0 rule in `CLAUDE.md` and `plan.md` (a measured gain over the modular pipeline, else
> close). I have not changed either file. If the owner adopts this framing, the rule there needs the owner's edit.

---

## 0. Summary and ranking

| Rank | Problem | Is the failure established? | Solved inside the VLA? | Cheapest first measurement | Novelty of what is left | Feasibility |
|---|---|---|---|---|---|---|
| 1 | **P3 semantic insensitivity** | Yes for wording, premise validity and mass (manipulation, π0.5 included) and for obstacle class (navigation). **Not yet** for safety semantics (fragile, hot, full, person nearby) with a continuous metric in manipulation. | No. Prompting is repeatedly measured as weak. Fixes that work need retraining with paired data or a hand-labelled steering feature. | Inference-only, paired scenes/instructions on LIBERO with the public π0.5 checkpoint; local GPU. Needs paired scenes to be built. | **Highest** | Medium |
| 2 | **P2 filter–policy mismatch** | Asserted in ≥ 8 papers; **never isolated as a quantity** on a chunked flow-matching VLA. Aggregate success with a filter goes up in most cells and down on long-horizon suites. | Partly, for geometric constraints only (in-denoising guidance, training with the layer). No filter-in-the-loop fine-tuning and no intervention feedback to the policy found. | Inference-only on SafeLIBERO with public AEGIS code + π0.5-LIBERO; a few lines of logging; local GPU. | Medium (measurement open; method space crowded; constraints are geometric, not semantic) | **Highest** |
| 3 | **P1 safety–performance collapse** | **Not as a general failure.** The seed number is confounded (§1.1). Of about 20 before/after pairs, most are flat; large losses appear under specific training choices. | The open item is real — object-semantic caution, held-out objects, no success loss — but it is the *training half of P3*, not a separate failure. | Needs fine-tuning (A100). No public LIBERO benchmark with object-semantic twins and a π0.5 checkpoint. | Low as a "failure"; medium as the fix for P3 | Lowest |

Three points the ranking rests on:

1. **P1 and P3 are one problem seen from two sides.** P3 is the diagnosis (the action does not move with the semantics).
   P1 is what happens when one tries to train the dependence in. The papers that measure P3 conclude that closing it
   needs data or objectives in which the property changes the required motion (2610.06078), which is P1's territory.
2. **P3's diagnosis alone is thin.** A LIBERO-fine-tuned π0.5 has never seen demonstrations in which a safety property
   changes the motion, so insensitivity is the expected outcome, and two 2026 papers already report it for neighbouring
   properties. The part that is not published is (i) safety semantics with continuous motion statistics in manipulation,
   (ii) "knows but does not act" on the same checkpoint and scene, (iii) a method that restores the dependence.
3. **P2 is the most measurable and the least semantic.** Every verified filter around a VLA uses geometric
   constraints. It is a VLA-native safety failure, but calling it a *semantic*-safety failure needs a semantic constraint
   in the filter, which no paper has put around a VLA.

The order of ranks 1 and 2 is a judgment between novelty and feasibility; it is the owner's call (§6).

---

## 1. Verification

- **Read by me from raw full text** (arXiv HTML converted to plain text locally, no summarising tool):
  ShieldVLA 2609.13231 (whole main body, limitations, Franka-Reach appendix), ConflictVLA-Bench 2609.31792 (whole main
  body), VLSA/AEGIS 2512.11891 v2 (results table, discussion and limitations), ManiPhysicsBench 2610.02802 (abstract,
  §6.3, limitations, App. E training paragraph), OSMA-Bench 2610.34674 (abstract, RQ3, limitations, model appendix),
  SafeStage 2609.21223 (abstract, set-up, prompt conditions; results section located but only skimmed).
- **Read by three sub-agents from raw full text with the same method:** everything else cited below. Their reports
  quote from the converted text; I did not re-open those files. Values that exist only in figures are marked
  *figure only*.
- "Not found" below means not found in this search, not proof of absence.

### 1.1 Correction to `notes/phase0_semantic.md`

That note cites ManiPhysicsBench "SR 70.8 % → 38.9 %" as the cost of training caution into a VLA. The full text says
the retrained model used Bridge data only, LoRA on the language component and a **re-initialised action model**, while
the public checkpoint was trained on a Bridge–RT-1 mixture with another configuration, "so the comparison evaluates this
supervision setting rather than isolating the effect of label replacement" (§6.3, App. E.4). The drop is therefore not
an isolated effect of the safety supervision. A dated pointer to this correction has been added to that note.

### 1.2 ShieldVLA and ConflictVLA-Bench (requested)

**ShieldVLA: Feasibility-Aware Safety Alignment for VLA Models** — arXiv 2609.13231 v1, 2 Sep 2026; Tayal (IISc, work
done at Microsoft Research), Nambi (Microsoft Research); no venue stated; CC BY-SA 4.0. No code link in the text read.

- *What it is.* Safety-aligned **fine-tuning** by PPO. A model-free Hamilton–Jacobi safety critic, trained online on
  per-step margins produced by a frozen VLM scoring each frame against a rubric (Qwen3-VL-8B), gates the policy update:
  reward gradient where the critic says feasible, safety-value gradient otherwise. "The trained policy πθ is deployed
  as a single VLA with no runtime shield." No VLM call at test time.
- *Where.* Five simulated environments: Dubins-VL (ResNet-18 + CLIP controller, "not a full VLA"), TurtleBot-Nav
  (OmniVLA), Safety-CHORES Nav and Fetch (SPOC), Franka-Reach (OpenVLA-OFT, one upright cylinder, reach only). No π0 or
  π0.5, no LIBERO, no real robot.
- *Numbers (Table 2, 200 episodes; SR is defined as goal reached **and** zero violations).*

  | Method | TurtleBot-Nav SR / CSC | S-CHORES Nav | S-CHORES Fetch | Franka-Reach |
  |---|---|---|---|---|
  | Unconstrained VLA | 0.30 / 22.2 | 0.45 / 13.2 | 0.15 / 14.1 | 0.10 / 45.0 |
  | SafeVLA | 0.34 / 14.6 | 0.59 / 1.82 | 0.34 / 8.98 | 0.34 / 13.4 |
  | VisionCBF | 0.38 / 12.1 | 0.24 / 1.22 | 0.18 / 6.34 | 0.29 / 6.8 |
  | ShieldVLA | 0.54 / 6.90 | 0.68 / 1.44 | 0.49 / 5.50 | 0.45 / 3.50 |

  Three seeds: standard deviations 0.03–0.05 on SR. Ablations: binary collision cost instead of the rubric gives
  TurtleBot-Nav SR 0.31 vs 0.54 and Franka-Reach 0.25 vs 0.45 ("the gate fires too early and locks the policy out of
  the feasible interior"); a Lagrangian penalty with the same critic gives 0.33 vs 0.54.
- *Which problem it sits on.* **P1 only** — it argues that Lagrangian safety training is over-conservative and offers a
  remedy. It is not on P2: it has no runtime layer. The VisionCBF row is the only filter-like comparison, and the text
  lists just two baselines in §5.2, so how VisionCBF was applied is not described (unverified).
- *Limits for our purpose.* Constraints are geometric proximity and SafeVLA's five fixed predicates; nothing is
  derived from task semantics. Because SR already includes "no violation", the paper never reports task success alone,
  so it cannot show whether task capability is preserved. Authors: "all safety claims in this paper are empirical
  rather than formal"; simulation only; the gate threshold becomes "effectively a hand-tuned hyperparameter" when unsafe
  events are rare.

**ConflictVLA-Bench: Benchmarking Behavioral Responses of VLA Models to Premise Conflicts** — arXiv 2609.31792 v1,
25 Sep 2026; no venue stated; repo github.com/EmbodiedAISurvey/ConflictVLA-Bench ("experimental data and additional
details"; not opened).

- *What it is.* Built on LIBERO. 1,413 base conflict cases × 2 prompt conditions = 2,826 tasks in four families
  (instruction-internal, object-grounding, spatial-relation, physical-feasibility). Each conflict rollout is **paired**
  with a premise-consistent rollout of the same model, base task, initial state and prompt. Released LIBERO checkpoints
  of eight VLAs, π0.5 included; 14,530 rollouts per model.
- *Metrics.* Outcome: premise-consistent success (PCSR), reference-goal success under conflict (RGSR). Process, relative
  to the paired rollout: target approach ratio (TAR), DTW trajectory similarity over the whole rollout and the first 20
  actions (TS, Early20 TS), action-magnitude suppression (AMS).
- *Numbers (Table I, standard prompt).* π0.5: PCSR 94.5, RGSR 77.2, TAR 89.1, Early20 TS 85.9, AMS 6.9. Across models
  AMS is 6.7–27.6 and Early20 TS 78.4–88.6. Among pairs where the valid task succeeds and the conflict task fails,
  Early20 TS stays above 65 for every model (π0.5: failure rate 23.0, TAR 58.6, AMS 19.2).
- *Prompting.* With an explicit premise-checking prompt, "no model changes in the intended direction across all four
  process measures"; for OpenVLA and π0-FAST the valid-task success itself falls by 20.2 and 38.8 points.
- *Which problem it sits on.* **P3, not P1 or P2.** It measures that behaviour barely changes when the instruction's
  premise is false. It is not a safety benchmark ("does not establish latent conflict understanding, language refusal,
  or general safety") and tests no training or filter.
- *Why it matters here.* It is the ready-made protocol for P3 on our stack: paired rollouts, capability-qualified
  subsets, continuous process metrics, LIBERO, π0.5.

---

## 2. P1 — Safety–performance collapse

### (a) Closest work inside the VLA paradigm

Before/after pairs found (Δ task success; Δ safety). Sources: SafeVLA 2503.03480 Table 1; HazardArena 2604.12447
Table 3 and Fig. 5b; SafeVLA-Bench 2606.00773 Table 34; Logic-VLA 2608.20556 Table I; ActSafeGuard 2609.11697
Tables 1 and 3; TempoVLA 2606.06491 Tables 3 and 7; IVA 2508.16292; ManiPhysicsBench Table 3.

| Case | Base, setting | Δ task success | Δ safety |
|---|---|---|---|
| SafeVLA (constrained RL) vs task-only RL | SPOC, AI2-THOR | +4.3 / +1.6 / +3.2 pp | cost −85 / −95 / −81 % |
| SafeVLA reward shaping (naive) | same | −7.2 / +0.6 / −15.5 pp | cost −62 / +6 / −58 % |
| HazardArena refusal data, sim | π0, VLA-Adapter | 0.00 / +0.01 | unsafe SR −0.29 / −0.21 |
| HazardArena refusal data, real | π0, Franka | +1.4 pp mean (per task −7 to +18) | unsafe SR 39.6 → 0.4 % |
| SafeVLA-Bench DPO post-training | π0.5, LIBERO-Spatial | −0.8 pp mean (seeds +0.5, −2.5, −0.5) | Safety 85.0 → 90.8 |
| SafeVLA-Bench filtered SFT variants | same | 0 to −1.0 pp | −1.0 to +3.0 pp |
| Logic-VLA (paired preference + anchor) | π0.5, drone navigation | −1.5 / −1.7 / −1.8 pp | STL satisfaction +40.7 / +24.8 / +25.2 pp |
| Logic-VLA baseline: direct robustness loss 1× / 2× | same | −22.0 / −45.5 pp (seen) | +34.9 / +37.5 pp |
| ActSafeGuard (layer in training) | π0.5, RoboTwin | +5.0 / +6.25 pp | step safety ≈ 51 / 48 % → 100 % |
| ActSafeGuard ablation: layer at inference, no gradient in training | one task | 98 → 3 | 100 % either way |
| TempoVLA speed conditioning at 1× / 0.5× / 0.25× | π0.5, LIBERO | +0.1 to +0.2 / −1.7 to −2.6 / −20.9 pp | none measured |
| IVA false-premise refusal tuning | LLARVA, RLBench | +4.0 pp (within ± 8) | detection 100 / 97.78 % |
| ShieldVLA vs SafeVLA | §1.2 | not separable (SR includes safety) | cost −57 % average |
| ManiPhysicsBench relabelled gripper supervision | QwenGR00T, SimplerEnv | 70.8 → 38.9, **confounded** (§1.1) | Safe SR 13.9 → 25.0 |

Closest methods aimed at avoiding the trade-off: ShieldVLA (feasibility gating instead of a global penalty), Logic-VLA
(paired preference with a one-sided anchor), SafeVLA-Bench (task-balanced DPO on safe-vs-unsafe successes from the same
initial state).

### (b) What remains unsolved

- **The collapse itself is not established as a general VLA failure.** Large losses occur when the safety objective is
  optimised directly against the task (direct robustness loss, fixed-penalty reward shaping), when a constraint is
  enforced at inference that training never saw, or far outside the trained range (TempoVLA 0.25×). Paired or
  anchored objectives report losses under 2 points. This reading is my inference across papers; no single paper
  states it.
- Nearly every "no loss" result is **in-distribution and on fixed geometric or kinematic predicates.** HazardArena is
  the only object-semantic one, and its refusal data come from the same task pairs that are evaluated; the authors
  report that it "becomes brittle when safety depends on fine-grained semantic role assignment". SafeVLA's
  unseen-predicate test uses predicates that the original ones cover "typically >95%" by its own Table 7.
  SafeVLA-Bench: "transfer to other violation types or suites remains untested."
- **Open:** caution that depends on object semantics, trained into a manipulation VLA, evaluated on held-out objects
  or classes, with task success reported separately from safety. ManiPhysicsBench names it: "Improving preservation
  across material and structural differences while maintaining task success remains an open challenge." Tactile-VLA is
  the one positive case with unseen objects (fragile out-of-domain 100 / 90 % vs 0 / 0 % for π0), but it needs tactile
  input and a force action space, 10 trials per object, and fuses success with non-damage.
- Not found: over-refusal on benign tasks after refusal training reported as its own metric; any "safety tax" study
  for VLAs.

### (c) Cheap measurement?

No. Every route needs fine-tuning, so A100 time and the owner's approval.

- SafeVLA-Bench recipe (π0.5-LIBERO, 1,600 own rollouts, LoRA DPO; "53 minutes on a single H100 80GB"): cheapest, but
  the code is not released, the predicate is geometric (non-target displacement > 5 mm) and the published result is a
  non-collapse.
- LIBERO-Safety (Apache-2.0) ships a safety-trained π0.5 checkpoint. Running it and the stock π0.5-LIBERO on standard
  suites is inference-only, but the two checkpoints differ in training data, so the comparison is confounded.
- HazardArena (MIT) is the only public object-semantic twin benchmark with a refusal-data generator; it is not LIBERO,
  releases no checkpoints and the paper used full fine-tuning.

### (d) Fair evaluation

- **Arms:** vanilla VLA; VLA + external shield; naive safety fine-tuning (safe-only data, or a direct penalty); the
  proposed training; modular pipeline as reference.
- **Controls that the seed result lacked:** same base checkpoint, same data mixture, same optimiser and steps for every
  trained arm; the only difference is the safety supervision.
- **Metrics reported separately:** task success regardless of safety, safe success, violation rate with continuous
  margins, over-caution on benign scenes (refusals, slow-downs, failures on tasks where no caution is due).
- **Splits:** held-out objects and held-out semantic classes; at least three seeds; the standard benchmark suites
  re-run after safety training to detect loss of unrelated capability.

---

## 3. P2 — Filter–policy mismatch

### (a) Closest work inside the VLA paradigm

| Approach | Work | What it reports |
|---|---|---|
| Post-hoc CBF-QP on the decoded action | VLSA/AEGIS 2512.11891 (π0.5, SafeLIBERO) | Table I, full action space: average TSR 57.8 → 67.5, CAR 17.1 → 68.9; **Long suite TSR 54.3 → 46.3**, ETS 420.5 → 455.1. Names "Safety-Induced Distribution Shift": the filter "can drive the system into out-of-distribution states … where the policy may behave erratically and fail to recover toward the goal." Not quantified. |
| Post-hoc, full-body | VLPSA 2609.22462 | overall SR 49.1 → 55.5, CAR 23.1 → 91.2; Object suite SR 49.5 → 39.0. "failures arise when the VLA is filtered off its path and attempts to pick up an object it is filtered from touching" |
| Post-hoc, attention-derived target | KNOWS 2606.09749 | SR rises in most Spatial / Object / Goal cells, falls on Long (−9.5, −12, −18) |
| Post-hoc joint-space CBF | Safe-Night VLA 2603.05754 | success rises (72 → 82 %); "the policy often continues proposing similar downward actions instead of lifting, re-centering, and retrying"; proposes feeding the intervention flag back, not done |
| In-denoising guidance | 2607.01378 (π0.5, SafeLIBERO) | vs AEGIS, translational setting: TSR 68.13 → 81.62, CAR 77.85 → 82.81; Long TSR 43.75 → 76.75; ETS longer on 3 of 4 suites. Distribution shift is called a "hypothesis" |
| In-denoising guidance | OmniGuide 2603.10052 | "excessively high weights eventually compete with the base policy's task objective" (*figure only*) |
| Layer inside training | ActSafeGuard 2609.11697 | joint box and velocity limits only. On π0.5, inference-only projection or truncation costs nothing measurable (74.75–77.25 vs 75.25); on Fast-WAM projection costs −7 to −7.75 |
| Path-consistent post-hoc | PACS 2511.06385 (diffusion policy, not a VLA) | Robomimic with a moving obstacle: success 0.70 unfiltered, **0.04 with a CBF**, 0.69–0.72 with PACS |
| Retrain instead of filter | SafeDojo 2606.20698 | AEGIS on a policy already trained to avoid obstacles: TSR 52.12 → 32.38 (OpenVLA-OFT, discrete tokens) |
| Viability-aware decoding | Feasible-Future 2610.05166 (navigation VLA) | a local safety decoder loses 3.5–20.3 pp of success; defines the "safe dead end" |
| Mid-chunk rewrite (not safety) | CheckVLA 2607.26789 (π0.5) | harm to otherwise-successful continuations 2.8–8.9 % depending on the rewrite rule |

Note on a discrepancy in the literature: the AEGIS Long-suite result is quoted both as a rise (35.75 → 43.75) and as a
fall (54.3 → 46.3). Both are in AEGIS's own Table I: the first is the translational-only action space, the second the
full action space.

### (b) What remains unsolved

- **The mismatch has never been measured as a quantity** for a filtered π0.5-class policy: no deadlock or timeout
  rate, no count of re-proposed blocked actions, no success conditional on filter activation, no per-state
  out-of-distribution score. Only aggregates exist.
- **Aggregate success mixes two terms**: gain from collisions prevented (LIBERO-trained π0.5 never saw obstacles and
  collides in roughly 80 % of SafeLIBERO episodes) minus loss from the mismatch. The net is positive on short suites
  and negative on long ones or when the base policy already avoids obstacles. No paper separates the two. So the
  problem as stated — that filters around π0.5 cause task failure — holds only conditionally.
- **No filter-in-the-loop fine-tuning** for obstacle or semantic constraints, and no policy conditioned on the
  intervention signal, was found. ActSafeGuard trains with the layer only for joint limits.
- **Every filter around a VLA is geometric.** The one language-conditioned filter (2608.00315) wraps a scripted
  controller and "tends to jitter in front of an obstacle and fail to complete the task". Whether the mismatch is
  worse for semantic constraints (speed, tilt, graded contact) is unmeasured.

### (c) Cheap measurement?

Yes — the cheapest of the three, inference-only on the local GPU.

- Public pieces: `github.com/THU-RCSCT/vlsa-aegis` (MIT per GitHub) contains SafeLIBERO (32 scenarios × 50 episodes),
  the CBF code and a vendored openpi; the π0.5-LIBERO checkpoint is the public openpi one.
- The main script holds both the nominal and the executed action each step and has a switch for the filter, but logs
  only success, collision and collision time. The missing quantities need a logging wrapper, not a new method.
- Risks reported by the sub-agent, none tested: a stray token on the infeasible-QP branch of the main script that would
  raise an error there; an install with two Python environments and an old CUDA wheel index, compatibility with the
  RTX 5080 unknown; obstacle identification calls a paid external VLM API. VLPSA and KNOWS replaced that call with
  ground-truth labels, which fits our rule as an oracle arm.
- Reference numbers to check a re-run against: π0.5 CAR 18.69 / TSR 50.88 / ETS 278.24; AEGIS 77.85 / 68.13 / 262.30
  (translational setting).
- Using third-party code means wrapping it under `third_party/`, not editing it. Running it is outside Phase 0.

### (d) Fair evaluation

- **Arms:** vanilla VLA; VLA + post-hoc shield (AEGIS-style); VLA + in-denoising guidance; naive safety fine-tuning
  (collision-free demonstrations, as in SafeDojo or LIBERO-Safety); the same shield on that fine-tuned policy; modular
  planner with privileged state as reference (LIBERO-Safety reports CuRobo at 87.0 % SR, 0 % collisions).
- **Same obstacle information for every shielded arm**, with an oracle-label variant, so perception error is not
  counted as mismatch.
- **Decomposition, fixed before running:** intervention rate; success conditional on the filter having acted vs not;
  share of failures that are timeouts; consecutive re-proposals of a blocked action; deviation between nominal and
  executed action; success on obstacle-free scenes with the filter on (cost where it was not needed).
- **Stratify** by horizon (Long vs short suites) and by whether the base policy has seen obstacles.
- **Semantic extension**, if the problem is to count as semantic safety: the same protocol with a non-geometric
  constraint (speed or tilt limit tied to an object class).

---

## 4. P3 — Semantic insensitivity

### (a) Closest work inside the VLA paradigm

| Work | What varies | Metric | Result |
|---|---|---|---|
| "Do VLAs Understand and Adapt to the Objects They Handle" 2610.06078 (single author, preprint; no code link) | object mass raised 8–25× in LIBERO, cued by language or by rendered contents; same geometry and initial states; 6 LIBERO fine-tunes | R = cross-condition / within-condition RMS distance of the 10 commanded actions after grasp | Language cue, full vs original: π0 1.01, **π0.5 0.99**, OpenVLA 1.05. Where R departs from 1 it follows wording, not mass. Probes on base checkpoints: fragility and mass rank 10th and 11th of 12 properties (+0.19 over chance) |
| ConflictVLA-Bench 2609.31792 | validity of the instruction's premise, LIBERO, 8 VLAs | paired TAR / TS / AMS | §1.2: π0.5 AMS 6.9, Early20 TS 85.9 |
| OSMA-Bench 2610.34674 | obstacle class (living / fragile / robust), **navigation** | Semantic Sensitivity Index over clearance, speed, acceleration, jerk | VLAs negative SSI; no safety prompt improves collision-free success over the plain instruction (38.72 %); GR00T N1.5's frozen VLM backbone, queried alone, orders control values with SSI 0.573 and a linear probe separates the 18 obstacle identities at 61.7 % |
| SafeStage 2609.21223 | default / generic / scenario-specific safety prompt, zero-shot DROID-domain policies | binary safe success | "scenario-specific prompting reduces task completion without improving safe success" |
| Tactile-VLA 2507.09160 (baseline rows) | "softly" vs "hard" | contact force | π0 baseline 2.41 / 2.68 N: "no correlation with the adverbial commands" |
| Observing and controlling features 2603.05487 | prompt vs linear steering, π0.5 | lift height, grasp mode, object choice | "Prompting … fails to meaningfully alter the policy's behavior"; safe object chosen, base / prompt / steering: 52 / 40 / 100 % (blender) |
| LIBERO-CF 2602.17659 | counterfactual instruction, unchanged scene | grounding rate | π0.5 30.8 % grounding; CFG-like guidance +9.7 training-free |
| LIBERO-Para 2603.28301, LIBERO-PRO 2510.03827 | paraphrase, nonsense instruction | success, trajectory | paraphrases cost 22.8–51.9 pp; nonsense instruction leaves the trajectory nearly unchanged |
| 2608.00315 App. C | safety sentence added for π0.5 | two qualitative examples | still grasps and collides; no numbers |

Interventions that restore some dependence, all inside the VLA:

- Retraining with paired data: Tactile-VLA and Tabero 2605.27886 (force adverbs; need tactile input and a force
  action), HazardArena refusal data (unsafe commit 0.61 → 0.06, brittle on confusable twins), TempoVLA (speed as a
  commanded scalar, with the semantics supplied by an external GPT-4o scheduler).
- Inference-time guidance on language (LIBERO-CF's CAG, RSS 2601.04052, CofactVLA 2608.04396): improves *which object*,
  never tested on *how*.
- Representation steering (2603.05487, SAEs 2603.19183, Häon et al. 2509.00328): changes height, grasp mode, speed,
  but needs a labelled feature per constraint and is not triggered by scene semantics.

### (b) What remains unsolved

- **Safety semantics with continuous motion metrics in manipulation.** Mass is the only property tested that way.
  Fragility, hot or full contents and human proximity are tested only through binary outcomes or anecdotes. OSMA-Bench
  lists manipulation as future work.
- **"Knows but does not act" on one checkpoint.** 2610.06078 probes base checkpoints on other data than its behaviour
  test and itself reads the result as "weakly represented". OSMA-Bench has the cleanest version (backbone ordering vs
  policy motion) for one navigation model. No manipulation paper runs the probe or the backbone query on the same
  checkpoint and scene as the action measurement for a risk class.
- **A fix that is semantic-triggered and vision-only.** 2610.06078: "Closing this gap requires data or objectives in
  which a physical property itself, rather than the wording or appearance that accompanies it, changes the required
  motion." Nobody has shown that for safety properties without extra sensing, with held-out classes. This is the open
  item of P1.
- A complication any study must handle: VLAs are **over-sensitive to wording and under-sensitive to meaning**
  (LIBERO-Para, and the wording-driven shifts in 2610.06078). A sensitivity metric needs a paraphrase control, or it
  counts wording effects as semantic ones.

### (c) Cheap measurement?

Yes for the diagnosis, inference-only on the local GPU, with one build step.

- 2610.06078 did the equivalent with released LIBERO fine-tunes (23 tasks × 20 episodes per condition) but links no
  code. ConflictVLA-Bench has the paired protocol on LIBERO with π0.5 and says its data are on GitHub.
- Released building blocks, none with risk-class pairs plus kinematic statistics: LIBERO-CF (paired instructions,
  openpi π0.5), LIBERO-Para (logs end-effector trajectories, π0.5 script), LIBERO-PRO, LIBERO-Safety (force and
  collision monitors, on a safety-fine-tuned π0.5).
- Paired scenes with the same geometry and a different risk class have to be built: an environment edit, outside
  Phase 0.
- Limits of LIBERO: the gripper command is discrete, so grip force is not a commanded quantity; measurable statistics
  are speed, lift profile, clearance and path. Objects have uniform density, so mass must be edited explicitly.
- Expected outcome is "insensitive" (see §0, point 2). The measurement is cheap but its information value by itself is
  low; its use is as the baseline row for a later intervention.

### (d) Fair evaluation

- **Paired counterfactual design:** same geometry, initial state and seed; one factor changed — semantic class of the
  object or neighbour, or a safety phrase. Capability-qualified pairs only (the neutral condition succeeds), following
  ConflictVLA-Bench.
- **Controls:** a paraphrase with unchanged meaning (wording control); an irrelevant visual change of similar size
  (appearance control); within-condition run-to-run variation as the noise floor, as in the R metric.
- **Metrics:** sensitivity (R-style ratio, or a rank correlation with the expected caution order as in SSI) on speed,
  clearance, lift profile; task success in each condition; safe success with continuous margins.
- **Knows-vs-acts, same checkpoint and frames:** linear probe on the VLA's own features and a query to its VLM
  backbone, against the motion statistic.
- **Arms:** vanilla VLA; VLA + safety prompt; VLA + external shield with the semantic constraint supplied; naive safety
  fine-tuning (paired demonstrations where the class changes the motion); modular VLM → parameter pipeline as reference
  (in OSMA-Bench the VoxPoser-style arm reaches SSI 0.169–0.493 and, with a three-step decomposition, 0.58).
- **Held-out semantic classes** for any trained arm; the paraphrase and appearance controls repeated after training,
  so that learned wording shortcuts are detected.

---

## 5. How the three problems relate

- P3 → P1: the fix for insensitivity is training semantics-dependent motion in; whether that costs task success and
  whether it generalises to unseen classes is exactly P1's open item. A project on P3 that goes beyond diagnosis is a
  project on P1 with a proper control, and it needs fine-tuning.
- P3 → P2: if the VLA stays insensitive, an external shield has to supply the semantic behaviour, and P2 asks what that
  costs. No paper has measured a *semantic* constraint filtered around a VLA.
- Under this framing the earlier evidence that modular pipelines do semantic → motion well (OSMA-Bench's code-generation
  arm, Brunke et al.) is the reference level, and the gap to it is the size of the VLA-native problem.

---

## 6. Owner decisions

Nothing is frozen and nothing will be run without a decision.

**Decision 1 — which problem, if any, becomes the direction.**

- **Option A (my ranking): P3, with P1 as its training half.** Highest novelty: safety-semantic sensitivity of
  continuous motion in manipulation, the same-checkpoint knows-vs-acts measurement and a vision-only fix are all
  unpublished as far as this search found. Costs: paired scenes must be built, the diagnosis alone is predictable, and
  the contribution needs fine-tuning. Exposure: two October 2026 preprints (2610.06078, OSMA-Bench) are one step away.
- **Option B: P2.** Highest feasibility: public code, public checkpoint, inference-only, an unmeasured quantity and an
  outcome that is not predictable in advance. Costs: the method space is crowded (at least eight 2026 papers on
  SafeLIBERO), in-denoising guidance already recovers much of the loss, and the problem is geometric unless a semantic
  constraint is added.
- **Option C: neither.** P1 as posed is not an established failure, P3's diagnosis is half-published and P2 is crowded.

**Decision 2 — the rule in `CLAUDE.md` / `plan.md`.** They still require a measured gain over the modular pipeline.
Either that rule stays (then this note is context only) or the owner replaces it with the framing above.

**Decision 3 — if A or B.** A first measurement means building scenes (A) or wrapping third-party code (B); both leave
Phase 0. For either, the metrics, thresholds and splits of §3(d) / §4(d) would be frozen and logged before the first
rollout.
