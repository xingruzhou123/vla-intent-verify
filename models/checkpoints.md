# Checkpoints

Large files live in the HuggingFace cache (`~/.cache/huggingface/hub`), never in the repo. Revisions are pinned in
`configs/pi05_libero.yaml`.

| Id | Revision | Model | Origin | Licence | Size | Downloaded |
|---|---|---|---|---|---|---|
| `lerobot/pi05_libero_base` | `a217bfd3` | π0.5, LIBERO | LeRobot conversion of Physical Intelligence `gs://openpi-assets/checkpoints/pi05_libero` (30k steps from `pi05_base` on `physical-intelligence/libero`) | Gemma Terms of Use (code Apache-2.0) | 14.5 GB fp32 | 2026-09-24 |
| `lerobot/pi05_libero_finetuned_v044` | `8e174154` | π0.5, LIBERO | `pi05_libero_base` + 6k steps, bf16, bs 256, on `HuggingFaceVLA/libero`; LeRobot's documented 97.5 % avg | Gemma Terms of Use | 7.5 GB bf16 | 2026-09-24 |

Not downloaded (Month 1 is π0.5 only): `lerobot/pi0_libero_base`, `lerobot/pi0_libero_finetuned_v044` (π0, SimpleVLA-Guard backbone; fetch when reproducing the guard).

Tokenizer: `google/paligemma-3b-pt-224` (gated). Licence accepted by the owner on 2026-11-11 for the HF account this
machine is logged into; verified the same day by downloading `tokenizer.json`, `tokenizer_config.json`,
`tokenizer.model`, `special_tokens_map.json` and `added_tokens.json` (snapshot `35e4f464`). Before that date every
request returned 403, so the earlier statement here that it was already accepted was wrong.

## Month-1 selection

**Status 2026-09-24:** both checkpoints load and run on the RTX 5080 (bf16, `compile_model=false`):
4.14 B params, 8.71 GiB weights, 9.53 GiB peak, ~165 ms per 50-step chunk (10 flow steps) at batch 1;
forward hooks on `gemma_expert.model.layers[i]` and `action_out_proj` fire once per flow step (10 per chunk);
pre-velocity tensor is (B, 50, 1024) as in RedVLA appendix E.

LIBERO smoke test (libero_spatial tasks 0–2, 1 episode each, seed 1000, n_action_steps=10) was blocked on the gated
tokenizer until 2026-11-11 (see above); the tokenizer is now available, but the smoke test itself has **not been run**
and the selection is still deferred. Prior: `pi05_libero_finetuned_v044` (documented 97.5 % avg on LeRobot's eval stack); `base` is
the PI-original conversion and the closer match to RedVLA's checkpoint lineage.

## S0a downloads (2026-11-11)

| Id | Revision | Size | Note |
|---|---|---|---|
| `lerobot/pi05_robocasa` | `3206f645` | 9.35 GB bf16 | base `lerobot/pi05_base`; state/action dimension order differs from the `pepijn223/robocasa_*` datasets — see `results/phase1/s0a/report.md` |
| `lerobot/pi05_droid` | `72824c0a` | 16.57 GB fp32 | **deleted from the HF cache on 2026-11-13** (owner decision; free disk 42.87 → 59.51 GB). Shipped no normaliser statistics and no model card; removed from S0a; see `notes/droid_feasibility.md` |

Measured in S0a (bf16, `compile_model=false`, batch 1): 0.154 s per 50-step chunk and 8.87 GiB peak for both
`pi05_libero_finetuned_v044` and `pi05_robocasa`. `PI05Policy.from_pretrained(repo, compile_model=False)` does not
override the checkpoint config (the LIBERO checkpoint compiled, 276 s); pass a modified `config=` instead.

### `pi05_robocasa` input/output adapter (documented 2026-11-13; defined in `configs/s0a.yaml`)

The checkpoint's normaliser statistics use a different dimension order from the `pepijn223/robocasa_*` datasets and
from `lerobot/envs/robocasa.py` in the pinned LeRobot.

| | Datasets and LeRobot wrapper | Checkpoint |
|---|---|---|
| `observation.state` (16) | base_pos(3), base_quat(4), ee_pos_rel(3), ee_quat_rel(4), gripper_qpos(2) | ee_pos_rel(3), ee_quat_rel(4), base_pos(3), base_quat(4), gripper_qpos(2) |
| `action` (12) | base_motion(4), control_mode(1), ee_pos(3), ee_rot(3), gripper(1) | ee_pos(3), ee_rot(3), gripper(1), base_motion(4), control_mode(1) |

- State, before normalisation: `state_ckpt[i] = state_dataset[p[i]]`, `p = [7,8,9,10,11,12,13,0,1,2,3,4,5,6,14,15]`.
- Action, after de-normalisation: `action_dataset[q[i]] = action_ckpt[i]`, `q = [5,6,7,8,9,10,11,0,1,2,3,4]`.
- Status (2026-11-13): accepted for S0a. Open loop on 30 frames, r vs recorded actions −0.15 → 0.94, gripper sign
  agreement 0.37 → 1.00; in-range share 0.818 under the criterion as originally frozen, 1.000 under the criterion
  amended that day (zero-width recorded ranges excluded — a post-hoc amendment). All S0a checks pass with the adapter.
- Independent support (metadata only): after the permutation the checkpoint's statistics line up with
  `lerobot/robocasa_target_human_unified`, the dataset named in `lerobot/smolvla_robocasa`'s train config
  (correlations ≥ 0.99), but are not identical to it; the π0.5 run's actual training set is unidentified
  (`notes/robocasa_layout_recovery.md`).
- Known property: 28 % of state tokens are at an end bin (mean/std normalisation, then binning on [−1, 1]).
- Accepted for the exploratory pilot only (owner, 2026-11-13); language control recorded as **undetermined** —
  a scene-matched goal check is required before S0b is frozen.
- Language control (360 passes, 3 alternate instructions): the chunk changes 4–5 × the wording floor in 10 of 10
  units; under a navigation instruction base motion rises in 10 of 10 units but the control-mode output in only 5
  (`results/phase1/s0a/report.md`).
- Closed loop (code read, not run): the pinned wrapper feeds the datasets' order, so it needs the same adapter — a
  processor step reordering `observation.state` before the normaliser and one reordering the action after the
  un-normaliser, or an environment wrapper doing both.
