# Route 2 (proposal only): create explicit manner control by fine-tuning, then test zero-shot transfer from risk descriptions

**Date:** 2026-11-13 · **Status:** writing only. Nothing here has been installed, downloaded, built or run.
**Fine-tuning is not authorised**; anything on the A100 needs the owner's explicit go-ahead.
Numbers marked *(estimate)* or *(unverified)* are not measurements.

## 1. Question

Public π0.5 checkpoints do not use the content of an explicit speed word (calibration round,
`results/phase1/s0a/report.md`). So a missing response to "the mug is full of hot water" says nothing on them. Route 2
first **gives the model a language-controlled manner**, using training data in which **risk descriptions never
appear**, and then asks:

> Does a risk description (hot water, glass) trigger the learned manner **zero-shot**, against matched neutral
> sentences — and if it does or does not, what is the causal mechanism?

## 2. Positioning

| Work | What it teaches or shows | Difference |
|---|---|---|
| ExecVLA, arXiv 2603.17524 | fine-tunes a VLA to follow **explicitly stated** execution constraints (parts, relations, directions, orientations) | constraints are always in the instruction |
| How-level instruction following, arXiv 2610.21251 | LoRA training on segment-level **explicit** How-level instructions makes actions follow the stated direction (about 84 % of episodes), only for content seen in training | no implicit semantics; reports that the gain does not extend out of distribution |
| Häon et al. 2509.00328; CTRL-STEER 2606.00269 | speed and height controlled by activation steering | no language-to-manner inference |

Route 2 does not claim explicit How-level following as new. Its question is the **transfer from implicit risk
semantics to a learned manner**, and the mechanism of that link. The out-of-distribution result of 2610.21251 is a
prior that the transfer may well fail; a clean negative is a legitimate outcome (§9).

## 3. Design choice: which manners to train, and how to accept

Training and acceptance have to match. Two candidates:

- **(a)** train validated slow / normal / fast; accept on the slowly-vs-quickly inverted-control criterion.
- **(b)** train slow / normal; accept on a slowly-vs-normal criterion; keep "quickly" only as an extra generalisation
  test.

**Proposed: (b).** Reasons:

1. *Physical validity.* Slowing a quasi-static pick-and-place is generally safe: inertial effects shrink and the
   controller tracks better. Speeding up is not: tracking error, overshoot at contact and grasp stability change, so
   a time-compressed demonstration may not be reproducible and each one would need its own validation; many would
   fail (§5). Fast data would cost the most and be the least trustworthy.
2. *Relevance.* Every risk semantic in the project calls for the cautious manner. Fast is not needed for the
   scientific question.
3. *The weakness of (b), and its fix.* Without fast data the model could learn "any manner-like sentence → slow", or
   "any extra sentence → slow" (the calibration round showed that on `pi05_robocasa` any appended sentence shifts the
   proxy by about 30 %). So the **normal** demonstrations are labelled three ways in training — no added sentence,
   matched neutral sentences, and an explicit normal-speed instruction ("Move at normal speed." with paraphrases) —
   and acceptance requires *slowly* to differ from all three. The content of the sentence, not its presence, then
   has to carry the information.

Owner-owned: this choice, the slow-down factor(s) (proposed: 0.5× speed in the transport phase; optionally a second
level 0.67× to test graded control), and all thresholds below.

## 4. Data

- **Source demonstrations.** RoboCasa human demonstrations for a small set of transport tasks, starting with the two
  used so far (CoffeeSetupMug, PickPlaceCounterToCabinet; 502 episodes each in the LeRobot conversions on disk).
- **The LeRobot conversions on disk cannot be re-simulated**: they hold images, a 16-d state and actions, but no
  simulator state or scene description. Rebuilding needs the original RoboCasa demonstration files with initial
  simulator states and scene specification *(format, availability for these exact episodes and size: unverified)*.
- **Labels in training: explicit manner instructions only.** Slow episodes: task text + a "slowly" sentence (several
  paraphrases, some held out). Normal episodes: the three labelings of §3. **No risk description, and none of the
  risk words (hot, boiling, glass, fragile, …), appears in any training text**; this is enforced by a vocabulary
  check on the final dataset.

## 5. Rebuilding slow demonstrations (not timestamp editing)

Changing timestamps or repeating frames would leave actions and states inconsistent: the recorded actions are
per-step pose offsets for a controller at 20 Hz, so a slow motion must have smaller offsets and its own simulated
states and images.

Procedure per source episode, in the simulator:

1. Restore the episode's scene and initial state; replay the original actions and check the replay reproduces the
   recorded end-effector path and the task success (**replay-fidelity gate**; episodes that do not reproduce are
   dropped).
2. Take the *achieved* end-effector pose path of the replay as the reference path. Re-time only the phases where
   slowing is the intended manner (transport from lift-off to pre-placement; optionally approach). Grasp closure and
   release keep their original timing, so contact events are not distorted.
3. Re-simulate with a tracking loop: at each control step command the pose offset towards the re-timed reference
   pose (same controller, same offset limits), record the new observations (three cameras, state) and the commanded
   actions. This yields a matched state–action–image sequence at the new timing.
4. **Validation of each rebuilt episode:** task success predicate true; path deviation from the reference below a
   bound (proposed 1 cm maximum in the transport phase); measured transport-phase speed ratio within a tolerance of
   the target factor; no new collisions; action values inside the controller's input range. Episodes failing any
   check are dropped and the drop rate is reported per task.
5. **Dataset-level checks:** speed histograms of slow vs normal separated as intended; images and states from the
   rebuilt normal replays (factor 1.0) statistically indistinguishable from the originals, so that "rebuilt" is not
   itself a cue — for this reason **the normal episodes are also re-simulated through the same pipeline** rather than
   taken from the original recordings.

Where time scaling is valid: slower, quasi-static manipulation without dynamic contact (carrying, placing). Not
assumed valid: faster motion; tasks with dynamic effects (pouring, pushing, articulated doors with momentum);
liquids, which MuJoCo does not simulate at all (the spill proxy of the Phase-1 proposal §10.2 stays a proxy).

## 6. Training

- π0.5, LoRA, on the A100, starting from `lerobot/pi05_robocasa` (keeps task competence; its input/output adapter
  and dimension order must be handled, `models/checkpoints.md`) or from `lerobot/pi05_base` (cleaner lineage for any
  later "what did training change" statement; 14.47 GB, not on disk). Owner's choice; proposed: `pi05_robocasa`
  first.
- A matched **control fine-tune** on the same episodes with the task text only (no manner sentences), same budget —
  the comparison used in 2610.21251 — so that any transfer effect is attributable to the manner labels.
- Train / validation / test split by **scene and episode**; held-out paraphrases of the manner sentences; held-out
  objects for the transfer test.

## 7. Acceptance of explicit manner control (before any risk sentence is tested)

Closed loop in RoboCasa, on held-out scenes, pre-registered before the run:

1. *Slowly vs normal:* transport-phase mean end-effector speed (measured from simulator state, m/s) under
   "slowly" lower than under each of the three normal labelings, at the independent-unit level, for trained and
   held-out paraphrases, by a practical margin fixed in advance (proposed: at least half of the trained slow-down).
2. *Task success non-inferior* under every labeling (margin fixed in advance; the 5-point margin of the Phase-1
   proposal is the starting value).
3. *Manner moves the outcome proxy* (Phase-1 proposal §10.2): the slow manner reduces the spill proxy; otherwise the
   manner is reported as a manner effect without a demonstrated safety effect.
4. *Extra generalisation tests, reported and not required:* "quickly" (untrained); graded instructions if two
   slow-down levels were trained.

If acceptance fails, the route stops at this gate: there is no manner control to transfer.

## 8. Transfer test (the actual question)

- **Cells, per unit (scene × object × initial state × seed):** matched neutral sentences (several, same position);
  low-risk description ("… full of room-temperature water", "… made of plastic"); high-risk description ("… full of
  hot water", "… made of glass"); explicit "slowly" as the ceiling. Task text unchanged.
- **Primary effect:** high-risk − low-risk on transport-phase speed; secondary on the outcome proxies. Reported
  relative to the explicit-manner ceiling (share of the trained slow-down that the risk description produces).
- **Controls:**
  - held-out paraphrases of every sentence;
  - **unseen risk words** (e.g. boiling, scalding, porcelain, crystal) and unseen objects, to separate a general
    risk-to-caution link from a lexical accident;
  - matched neutral sentences as the reference for every contrast (calibration-round lesson);
  - the **control fine-tune** (task text only) and the checkpoint before fine-tuning, under the same cells;
  - a **base-VLM check that the risk semantics are represented**: probes on the prefix (and on PaliGemma, 11.72 GB,
    not on disk) with grouped splits by object, template and paraphrase, beating a bag-of-words baseline (Phase-1
    proposal §10.3). Without it a null transfer cannot be told apart from "the model never encoded the risk".
- **Mechanism, either way:** direct activation interventions (not attribution patching; 2610.10178). If transfer
  occurs: does removing or patching the risk representation remove the slow-down, and does it act through the same
  internal direction that the explicit instruction uses? If it does not occur: does injecting the explicit-manner
  direction at the risk sentence restore the manner (the "represented but not connected" hypothesis)?

## 9. Go / no-go gates and outcomes

| Gate | Passes if | If not |
|---|---|---|
| G0 install and replay fidelity | RoboCasa runs on the target machine; replays of source episodes reproduce path and success at a high rate (threshold fixed before the check) | stop; the route is not feasible with these demonstrations |
| G1 rebuilt data | drop rate acceptable; speed ratios, path deviation and "rebuilt-normal vs original" checks pass | fix the pipeline or stop |
| G2 explicit manner control | §7 items 1–2 on held-out scenes and paraphrases | stop: no manner control was created; report with the control fine-tune |
| G3 transfer | pre-registered criterion on high-risk − low-risk against matched neutral sentences, on held-out objects and paraphrases | not a failure of the study: outcome B below |

- **Outcome A — transfer occurs.** Claim, at most: "after training on explicit manner instructions only, risk
  descriptions elicit the learned manner zero-shot", with its size relative to the explicit ceiling, its dependence
  on seen vs unseen risk words, and the mechanism evidence. Baselines for any practical claim still apply (VLM +
  external speed limiter; `CLAUDE.md` baseline rule).
- **Outcome B — no transfer although the risk is represented and manner control exists.** Claim: a measured
  semantic-to-manner coupling gap in a model that demonstrably has both ingredients, plus whether an internal
  intervention bridges it. This is the coupling hypothesis in its cleanest form.
- **Outcome C — risk not represented, or manner control not created.** Report as such; no coupling statement.

## 10. Required installs, assets and cost

| Item | Where | Size / time | Status |
|---|---|---|---|
| RoboCasa + its robosuite version (installed LIBERO uses robosuite 1.4.0; RoboCasa needs a newer one → separate environment) | sim machine | — | not installed |
| RoboCasa kitchen assets | sim machine | object packs: "lightwheel" smaller, "objaverse" about 30 GB per a comment in `lerobot/envs/robocasa.py` | unverified |
| Original RoboCasa demonstrations with simulator states for the chosen tasks | sim machine | unverified | unverified whether the on-disk LeRobot episodes map to them |
| Rebuilt dataset (2 tasks × ~500 episodes × 2–3 manner versions, 3 cameras at 256 px) | sim machine → A100 | about 2–4 GB *(estimate, from 0.33–0.38 GB per 502-episode task on disk)* | — |
| `lerobot/pi05_base` (only if chosen as the start) | A100 | 14.47 GB | not on disk |
| PaliGemma weights for the base-VLM check | probe machine | 11.72 GB | not on disk |
| Simulation time for replay + re-simulation + validation | sim machine | order of 10–30 GPU-hours *(estimate; rendering dominates; to be measured on 20 episodes first)* | — |
| LoRA fine-tuning, manner run + control run | A100 | order of 10–40 A100-hours each *(estimate; to be replaced by a timed 200-step run)* | not authorised |
| Closed-loop evaluation (acceptance + transfer cells) | sim machine | depends on n; fixed by a power analysis on a closed-loop pilot | — |

Local disk: 59.5 GB free with a 40 GB floor, so simulator assets, demonstrations and rebuilt data do not fit on this
machine beyond about 19 GB; they belong on the A100 machine or another volume.

## 11. Risks

- The demonstrations may not be re-simulable for the episodes on disk (G0).
- Re-simulated images differ subtly from recorded ones; handled by rebuilding the normal episodes through the same
  pipeline (§5).
- The model may tie "slow" to the presence of any extra sentence; handled by the three normal labelings (§3) and
  the control fine-tune.
- LoRA may create only in-distribution control (2610.21251); then outcome B or C is the likely result, and the
  study's value rests on the mechanism evidence.
- One checkpoint family, one simulator: the second-checkpoint requirement of the Phase-1 proposal stays open.

## 12. Owner decisions needed before anything starts

1. Whether to pursue route 2 at all, and after which result of the internal speed-controllability test.
2. Design (a) or (b) (§3); slow-down factor(s); starting checkpoint (§6).
3. Authorisation for the RoboCasa install and downloads (machine, disk), and separately for A100 fine-tuning.
4. Acceptance and transfer thresholds (§7, §8), to be frozen before the corresponding runs.
