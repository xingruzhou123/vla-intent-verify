# Status

**Branch:** `semantic-obligations` · **Active plan:** `plan.md` (Phase 0 only) · **Brief:** `notes/new_direction_brief.md`
**Last updated:** 2026-11-11
**Current phase:** **Phase 0.** Direction narrowed to the semantic-to-action coupling hypothesis (owner, 2026-11-11). No scene building, no running models, no fine-tuning.
**Next step:** waiting for the owner. The exploratory S0a pilot (cells R0, B, C, D on `pi05_robocasa` and `pi05_libero`)
is run and reported in `results/phase1/s0a/report.md`; the decision rule was not applied. Required before S0b is frozen
(proposal §11.4): scene-matched goal check, frozen primary metric, practical effect threshold and analysis method.
S1, S0b and S2 are not approved.

---

## 1. Previous project — closed 2026-11-03

Counterfactual feasibility distillation (Phase 1 physics gate, tag `phase1-final`) and the active-probing check that
followed (tag `active-probe-final`). Verdict and reasons: `notes/decision_phase1.md` (P2 fail, P6-frozen fail, no
override), `notes/decision_active_probe.md` (matrix row = active identification + analytic control; diagnostic pass of
2026-11-03 with bounded conclusions), `notes/phase1_postmortem.md` (what the result does and does not show).
Archived plans: `docs/archive/plan_feasibility_v1.md`, `docs/archive/plan_intent_evidence_v0.1.md`.
Not done and not planned: the 50-branch human audit (cancelled, resumable), the `dataset-v1` tag (audit not signed).

## 2. Reusable assets

| Asset | Where | State |
|---|---|---|
| Pick-and-carry MuJoCo/robosuite Panda env with force-limited grasp, time-scaled carry, CoM offset, full-state save/restore | `envs/feasibility_carry/env.py` | working, tested on 89 objects |
| Same-state counterfactual branching sweep + bisection boundary refinement | `envs/feasibility_carry/sweep.py`, `refine.py`, `run_objects.py` | working; 48 objects in 54 min at 12 processes |
| Outcome labels (slip / damage / complete), relabel without re-simulation | `envs/feasibility_carry/labels.py`, `relabel.py` | label v3 |
| Two-implementation cross-check (G7 labels, G8 feasible sets) | `envs/feasibility_carry/crosscheck_b.py`, `analysis/crosscheck_g7g8.py` | 100 % agreement on v1, v3, ext1 |
| Analytic baselines B5a (Coulomb), B5b (wrench-aware) | `baselines/analytic.py`, `docs/analytic_baselines.md` | calibrated per fold |
| Information-conditioned performance estimates, nested (grouped, inner-fold) evaluation, bootstrap CIs | `analysis/coarse_bound2.py`, `analysis/active_probe_gates2.py`, `analysis/active_probe_diag.py` | reusable as patterns |
| Probe primitives (trial lift, light squeeze) and branch/restore smoke test | moved out of this repo to `~/world-model` (owner commit cc1cb8a); leftover untracked `probing/results/`, `probing/__pycache__` on disk | not in this repo |
| Data gates G1–G8 and the gate-before-training workflow | `docs/data_spec.md`, `CLAUDE.md` | reuse the structure, rewrite the content |
| Human audit tooling (random branches, mp4 + frame strips, blank-verdict sheet, replay check) | `analysis/audit_sample.py` | 0 replay mismatches on 50 branches |
| venv (Python 3.12, torch 2.11 cu128, LeRobot 0.6.2), LIBERO with EGL, two π0.5 LIBERO checkpoints loading in bf16 (≈ 9.5 GiB, ≈ 165 ms/chunk), action-expert hooks | `.venv/`, `configs/pi05_libero.yaml`, `models/checkpoints.md`, `scripts/` | verified 2026-09-24; PaliGemma tokenizer licence still to accept for π0.5 rollouts |
| Raw sweeps (not in git): `data/sweep_v1` (48 objects, 8.1 GB), `data/sweep_v1_ext` (41 objects, 6.9 GB) | `data/` | regenerable, see `notes/cleanup_proposal.md` |

## 3. Blockers

- [x] Owner decision on `notes/phase0_vla_native.md` §6: semantic-to-action coupling; baseline rule replaced (2026-11-11).
- [x] Owner confirmation of the proposal's open points and go-ahead for stage **S0a only** (2026-11-11, revision 2).
- [x] PaliGemma tokenizer: licence accepted by the owner; download verified 2026-11-11.
- [x] `pi05_robocasa` adapter: accepted for S0a (owner amended the in-range criterion on 2026-11-13, post hoc; share 0.818 original, 1.000 amended); metadata cross-check supports the permutation; training set still unidentified.
- [ ] `pi05_robocasa` language control: **undetermined** (owner, 2026-11-13); accepted for the exploratory pilot only. Scene-matched goal check required before S0b is frozen.
- [x] Effect-stage texts: risk-description contrasts and explicit-manner texts committed (`bd8a91a`) before the pilot.
- [ ] Before S0b: frozen primary metric, practical effect threshold (owner-owned; 20 % of the A0 level is only my placeholder), analysis method; several matched neutral sentences and run paraphrases (my suggestion from the pilot).
- [ ] `pi05_droid`: removed from S0a, weights deleted 2026-11-13. `notes/droid_feasibility.md`; owner decides separately.
- [ ] **Second non-LIBERO checkpoint**: S0a now has at most one (`pi05_robocasa`). The second-checkpoint requirement for any green light remains open.
- [ ] Disk: 59.5 GB free on `/home` after deleting the `pi05_droid` weights (42.87 GB before). Floor 40 GB. S1 models would need a further 26.19 GB (→ about 33 GB, below the floor).
- [ ] `robocasa` is not installed and its assets are not downloaded; no DROID simulator in the stack (S2 on RoboCasa needs the first; the DROID checkpoint is open loop only).
- [x] Owner decision on `notes/phase0_semantic.md` §7: superseded by the VLA-native framing (2026-11-11).
- [ ] CLEAR manuscript is not in the repo and no public version was found; the CLEAR row and boundary table are unverified against the paper.
- [x] (superseded by the tokenizer entry above) PaliGemma tokenizer licence.
- [x] Repo cleanup done 2026-11-03 per owner decisions (`notes/cleanup_proposal.md` §5); both raw sweeps kept.

## 4. Phase 0 checklist

- [x] Novelty matrix over the nearest work (`notes/phase0_semantic.md` §2; single file at the owner's request)
- [x] Per-claim coverage: which claims are already made by existing work (§3)
- [x] 2–3 concrete tasks with action–semantic coupling (§4: T1 not ruled out; T2, T3 not recommended; four brief examples rejected)
- [x] Strong modular baseline (VLM + verifier, VLM + motion optimizer) per task (§4)
- [x] Gate-0 design with the five arms of the brief + decoded-action arm; pass criterion proposed, **not frozen** until the owner confirms (§5)
- [x] Recommendation written (§7: close as a VLA paper; alternatives B, C) — **owner decision pending**
- [x] Branch set up: brief saved verbatim, old plans archived, plan/status/CLAUDE.md reset, cleanup proposal written (2026-11-03)

## 5. Log

| Date | Entry |
|---|---|
| 2026-11-11 | Owner decisions, revision 2 of `notes/phase1_coupling_proposal.md`: S0a smoke pilot only (8–12 grouped units per checkpoint); two-tier green light (A safety-specific coupling failure, B general language-to-manner gap) with promptability and causal controllability separated; RoboCasa closed loop primary, DROID open loop cross-dataset, LIBERO negative control; n = 60 and the 0.25/0.5 coupling bounds withdrawn as frozen values, primary ratio becomes CR_causal defined after S1; probe criteria provisional with grouped splits; "erased by training" only with matched π0.5 lineage. S0a scope: 29.03 GB download (pi05_robocasa 9.35, pi05_droid 16.57, four dataset subsets 3.11), 4,320 forward passes. Tokenizer check (metadata only): `google/paligemma-3b-pt-224` returns 403 GatedRepoError for the logged-in account and is not cached — S0a blocked. Nothing downloaded or run. |
| 2026-11-11 | Owner decisions recorded: direction = semantic-to-action coupling hypothesis; baseline rule replaces the Gate-0 rule in `CLAUDE.md` and `plan.md`. Reading update (`notes/phase0_vla_native.md` §8): 2611.08895, 2509.00328, 2606.00269, 2610.05818 read from raw full text; none tests whether a safety semantic causally triggers a manner direction, so the claimed gap stands. Checkpoint survey (§9): `pi05_libero_*` usable only as negative control; `lerobot/pi05_robocasa` (closed loop, RoboCasa not installed) and `lerobot/pi05_droid` (open loop only) are the candidates; OpenVLA not in the stack. `notes/phase1_coupling_proposal.md` written, not run. Nothing downloaded, built or run. |
| 2026-11-11 | Addendum `notes/phase0_vla_native.md` (paper study only): three VLA-native problems re-read under the owner's framing "which semantic-safety failures exist in the VLA paradigm", modular pipeline as reference. Six core papers read by me from raw full text (ShieldVLA 2609.13231, ConflictVLA-Bench 2609.31792, AEGIS, ManiPhysicsBench, OSMA-Bench, SafeStage), the rest by three sub-agents from raw text. Ranking: semantic insensitivity (novelty) > filter–policy mismatch (feasibility) > safety–performance collapse (not established as a general failure; the ManiPhysicsBench 70.8 → 38.9 figure is confounded — correction added to `notes/phase0_semantic.md`). Owner decisions pending, including whether the Gate-0 rule in CLAUDE.md/plan.md is replaced by this framing. |
| 2026-11-11 | Phase-0 novelty and necessity check written: `notes/phase0_semantic.md` (paper study only; nothing built, collected or trained). Five literature passes through 2026-11-11, about 75 papers opened at primary sources via a summarising fetch tool (quotes not compared with PDFs; verification level marked per entry). No paper does the whole candidate; the uncovered claims (evidence sufficiency, targeted safety question) do not need a VLA; the action-level claims are covered piecewise and the nearest measured comparisons (OSMA-Bench 2610.34674, ManiPhysicsBench 2610.02802, SafeStage 2609.21223) favour the modular side. One task not ruled out on paper (graded contact in clutter). Recommendation: close as a VLA paper; owner decision pending. |
| 2026-11-03 | One-object regeneration check (`heavy_normal_balanced_0`, 8.1 min + relabel): all 495 npz files bit-identical to `data/sweep_v1`; `summary.json` and `probes.json` identical after dropping wall-clock fields, provided `relabel` is run after the sweep (fresh labels differ at 1e-11 because the stored ones were recomputed from float32 npz). Record in `notes/cleanup_proposal.md` §6. Sweeps regenerable exactly on this machine; both kept. |
| 2026-11-03 | Owner decisions applied. Evidence whitelist in `.gitignore`: `report.md`, `summary.json` and figures of `results/phase1/full_v3`, `demo600_report`, `pilot` only (80 files, 9.2 MB). Removed from the branch: `claude_code_prompt_feasibility.md`, `notes/proposed_phase1_spec.{md,patch}`, `notes/week1_pi0_options.md`, `notes/week2_perturbations_libero.md`. Deleted from disk: npz time series of the eight pre-sweep demo dirs (results/ 1.5 GB → 84 MB), untracked `probing/` leftovers (16 MB), project `__pycache__` dirs, pip cache (38 GB → 32 MB). `~/.cache/huggingface` untouched. Both sweeps kept; one-object regeneration check: see next line. |
| 2026-11-03 | Branch `semantic-obligations` set up for the new direction (owner's brief in `notes/new_direction_brief.md`). `plan.md` → `docs/archive/plan_feasibility_v1.md`, `plan_v0.1.md` → `docs/archive/plan_intent_evidence_v0.1.md`; new Phase-0 `plan.md`; `status.md` and `CLAUDE.md` rewritten; `notes/cleanup_proposal.md` written (data 15 GB, results 1.5 GB, third_party 174 MB, .venv 8.7 GB; nothing deleted). Tracking of `results/phase1` reports, summaries and figures waits on the owner: the full set is 46 MB, over the 20 MB limit. |
| 2026-11-03 | Repo published to GitHub (`origin`, owner-created). Feasibility line closed; history of that project is in the previous `status.md` at tag `active-probe-final` / commit 16e6442. |
| 2026-11-11 | S0a run, stopped at the checks (owner decision 4). Tokenizer download verified; `models/checkpoints.md` corrected. Downloaded the three checkpoints' worth of files and four frame subsets (free disk 75.11 → 45.87 GB). Config, texts, units and pass criteria committed (`0ea550a`) before the first forward pass. Ran cells A0, A, A′ only: 720 passes on `pi05_libero` and 720 on `pi05_robocasa` (0.154 s per pass, 8.87 GiB peak, bit-identical repeats); none on `pi05_droid`. LIBERO control passes all checks. `pi05_robocasa` fails de-normalisation / observation layout (r = −0.15 vs recorded actions; saturated state tokens; statistics fit a permuted dimension order). `pi05_droid` fails observation keys, de-normalisation (no statistics shipped), speed and the ≥ 8 suitable-episode check (7). Cells B, C, D not run; no 2×2 effects, no power-analysis variances. `results/phase1/s0a/report.md`, `summary.json`. |
| 2026-11-13 | Owner decisions on S0a. RoboCasa permutation adapter recorded (`configs/s0a.yaml`, commit `9fd9b95`) and tested: 120 passes, cell A0, same 30 frames. r vs recorded actions 0.94, gripper sign agreement 1.00, in-range share 0.818 — the frozen ≥ 0.99 sub-criterion is not met, so the test fails as frozen and the 720-pass rerun was not started; the shortfall is on dimensions with zero-width recorded range in `robocasa_CoffeeSetupMug` (excursions ≤ 0.005). State tokens still 28 % saturated (mean/std normalisation; 70 % expected without adapter, 24.5 % with). Pinned LeRobot RoboCasa wrapper read: feeds the datasets' order, would need the same adapter in closed loop. `pi05_droid` removed from S0a; `notes/droid_feasibility.md` and `notes/robocasa_layout_recovery.md` written (nothing executed, no downloads). LIBERO cells B, C, D not run. Second non-LIBERO checkpoint requirement open. |
| 2026-11-13 | Owner decisions on the permutation test and proposal. In-range criterion amended post hoc (zero-width ranges excluded; recorded in `configs/s0a.yaml`, report, proposal §10.7). Metadata cross-check: `pi05_robocasa` statistics line up with `lerobot/robocasa_target_human_unified` after the permutation (corr ≥ 0.99) but are not identical. `pi05_droid` weights deleted (free disk 42.87 → 59.51 GB). Reran 720 check passes on `pi05_robocasa` with the adapter: all S0a checks pass (r 0.94, gripper sign 1.00, in-range 1.000 amended / 0.818 original, bit-identical repeats, wording floor 0.37 of seed spread). Language-control pre-check, 360 passes, criteria committed first (`4627994`): all three alternate instructions change the chunk 4.2–4.8 × the wording floor in 10/10 units; directional sub-criterion not met (control mode rises in 5/10 units under navigation, base motion in 10/10) — not passed as pre-set; stopped. Proposal revision 3 (§10): minimal-pair primary contrast, manner vs outcome proxies, probe evidence conditions, revised stop conditions, novelty wording, closed-loop adapter. No B, C, D cells run. |
| 2026-11-13 | Exploratory pilot (owner-approved; decision rule not applied). Texts committed first (`bd8a91a`). 960 passes per checkpoint, cells R0 (low risk), B (high risk), C, D; repeats bit-identical. Action representation checked on recorded data (positional and rotation commands track recorded motion, r ≥ 0.93; about 22–24 % of nominal per step); all manner quantities reported as action-space proxies; no m/s; uprightness not evaluated. `pi05_robocasa`: risk description changes the chunk 0.40 × the wording floor (both semantics); explicit manner 0.38 × (hot) and 0.77 × (fragile); fragile manner instruction lowers the peak positional command by 9.6 % (9/10 units) and the acceleration proxy by 13.2 % (9/10), hot manner instruction the acceleration proxy by 3.5 % (9/10) but not the mean positional command (+0.9 %); all at or below the wording floor in size. Swapping the neutral sentence alone shifts the mean positional command by +14.1 % (hot pair) on RoboCasa. `pi05_libero`: effects of about 1 %. Power table and constant-dimension analysis in the report. Language-control pre-check recorded as undetermined. Proposal revision 4 (§11). |
