# CLAUDE.md
Branch `semantic-obligations`. Research direction under evaluation (owner decision 2026-11-11): the
**semantic-to-action coupling hypothesis** — a VLA may represent a safety semantic (hot, full, fragile, person nearby)
and may contain controllable action-manner directions (slow, low tilt, wide clearance), yet the semantic does not
trigger the manner. Probing is the diagnostic tool; steering is a candidate method only if the diagnosis supports it;
no loss of task success is a constraint; filter–policy mismatch is set aside. The owner's brief is
`notes/new_direction_brief.md`; Phase-0 results are `notes/phase0_semantic.md` and `notes/phase0_vla_native.md`; the
frozen Phase-1 proposal is `notes/phase1_coupling_proposal.md`; `plan.md` is the only active plan; `status.md` holds
the phase, checklist, blockers and log.
Previous project (counterfactual feasibility distillation + active probing) is closed: `notes/phase1_postmortem.md`,
`notes/decision_active_probe.md`, archived plans in `docs/archive/`. Do not implement anything from them.
Background for the old direction: docs/summary.md, docs/related_work.md (written for v0.1). Paper PDFs in docs/papers/.

Rules:
- Current phase: **Phase 0** (plan.md). Deliverables are notes only. No scene building, no running models, no data
  collection, no π0.5 or other fine-tuning until the owner confirms `notes/phase1_coupling_proposal.md` and gives the
  go-ahead for Phase 1.
- Baseline rule (owner, 2026-11-11; replaces the earlier Gate-0 rule): "The modular pipeline is not a no-go bar for the
  mechanistic diagnosis, but it remains a required strong baseline for any practical safety or deployment claim. Report
  both: (a) whether the VLA contains a semantic-to-action coupling failure, and (b) whether any proposed intervention
  offers a practical advantage over a VLM + external controller/verifier."
  Do not construct a problem in order to use a VLA; if the decision rule in the Phase-1 proposal says stop, say so.
- Honesty: report only measured numbers or cited facts; leave cells empty otherwise; report failures with the output.
  When a claim about prior work is not verified against the paper, mark it as unverified.
- Thresholds, pass criteria and solver settings are frozen and logged before any experiment; never tune after looking at
  held-out data; the test split is never used for tuning. The Phase-1 decision rule and thresholds are frozen before any
  run.
- When a design choice belongs to the owner (task choice, baseline strength, decision thresholds, deletions, anything
  that spends A100 time), give 2–3 options with a recommendation and stop.
- Two-implementation cross-check for any label or metric that a decision depends on (gate G8 pattern from
  docs/data_spec.md): independent second implementation on the same inputs; pass thresholds set before running.
- Simulator ground truth is used only for labels, oracle arms and reference baselines; a deployed policy sees only
  images, proprioception and language.
- Closed-project code (envs/feasibility_carry, analysis/, baselines/, v0.1 LIBERO eval wrapper) stays in the
  repo as reusable assets or evidence; do not delete or extend it without asking. Cleanup follows
  `notes/cleanup_proposal.md` only after owner confirmation.
- Large artifacts (sweeps, rollouts, latent dumps, checkpoints) go in data/ or results/ and are never committed, except
  the small evidence files the owner explicitly whitelists in .gitignore. results/ is never edited by hand.
- External repos (LeRobot, LIBERO, openpi) live in third_party/; do not edit them in place — wrap or patch.
- Use the project venv `.venv/` (Python 3.12, torch 2.11 cu128, LeRobot 0.6.2).
- After finishing a task, update status.md: tick checklist items, update blockers, add a dated log line.
- GPU: RTX 5080 (16 GB, sm_120). π0.5 inference fits in bf16 (≈ 9.5 GiB). Anything that fine-tunes goes to the A100 —
  ask before starting it.

## Branch rule (semantic-obligations)

- Work only on branch `semantic-obligations` in this directory. At session start run `git branch --show-current`; if it is not `semantic-obligations`, stop and tell me.
- Never run git checkout, switch, branch, merge, rebase, reset --hard, or push. The owner manages branches.
- Do not read or modify ~/vla-coupled (that is the coupled-phase0 worktree).
