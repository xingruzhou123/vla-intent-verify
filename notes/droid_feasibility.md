# What it would take to use `pi05_droid` (feasibility note, 2026-11-13)

Owner decision 2026-11-13: `pi05_droid` is removed from S0a; this note is input for a separate decision. Nothing was
downloaded for it. Sizes and schemas come from Hugging Face file metadata and each dataset's `meta/info.json` /
`meta/tasks.jsonl`, and from openpi's `main` branch on GitHub, all read on 2026-11-13. What I could not verify is
marked.

## 1. Normaliser statistics

- `lerobot/pi05_droid` ships none (files: `config.json`, `model.safetensors`, two processor JSON files); its processors
  expect QUANTILES statistics for a 32-d state and 32-d action.
- openpi's source: the `pi05_droid` config uses `AssetsConfig(asset_id="droid")`, and its fine-tuning config points to
  `assets_dir="gs://openpi-assets/checkpoints/pi05_droid/assets"`, `asset_id="droid"`
  (`src/openpi/training/config.py`). So the file should be
  `gs://openpi-assets/checkpoints/pi05_droid/assets/droid/norm_stats.json`. **The exact object path and its size are
  not verified** (the bucket was not listed); norm-stats files of this kind are JSON with mean, std, q01 and q99 per
  dimension, so kilobytes are expected.
- Work needed: convert that JSON into the LeRobot normaliser state (q01/q99 for `observation.state` and `action`,
  padded to 32). Whether LeRobot's QUANTILES mode uses the same formula as openpi is to be checked in the code before
  use.
- Alternative: recompute quantiles from a DROID subset. Not equivalent to the training statistics; not recommended.

## 2. Input and output layout (from openpi `src/openpi/policies/droid_policy.py`)

| Checkpoint key | openpi source | Note |
|---|---|---|
| `observation.state` (32, padded) | 7 joint positions + 1 gripper position | `droid_100` has neither joint positions nor this layout |
| `observation.images.base_0_rgb` | `exterior_image_1_left` | |
| `observation.images.left_wrist_0_rgb` | `wrist_image_left` | |
| `observation.images.right_wrist_0_rgb` | zeros, masked out | LeRobot config has `empty_cameras: 0`; how the conversion handles the masked third image is to be checked |
| action (32, padded) → first 8 | 7 joint velocities + 1 gripper position (per openpi's DROID documentation; from memory, **unverified** in this pass) | chunk of 15 at 15 Hz |

End-effector speed from joint velocities needs the Franka kinematics (Jacobian at the recorded joint positions); the
joint-velocity norm is the declared proxy otherwise.

## 3. Data with joint positions

| Dataset | Size | Episodes | State / action | Cameras | Use |
|---|---|---|---|---|---|
| `lerobot/droid_100` (have) | 0.46 GB | 100 | Cartesian 7 / Cartesian velocity 7 | 3 | not usable (no joints) |
| `lerobot/droid_1.0.1` | 414.71 GB | 95,658 | `observation.state` 8 = joints + gripper; `action.joint_velocity` 7 | 3 | right content, far too large |
| `cadene/droid_1.0.1` | 19.17 GB (data 11.68, videos 6.51 in 4,394 files) | 95,600 listed | same schema as the full set | 3 | **possibly a partial upload** — 6.5 GB of video cannot hold 95,600 episodes × 3 cameras; which episodes have video is unverified |
| `sixpigs1/droid_seg_00_of_09_raw` | 4.73 GB (videos 2.04) | 56,899 listed | same schema | 3 | third-party re-cut; content unverified |
| `brandonyang/droid_72` / `droid_120` | 3.06 / 8.52 GB | 71 / 187 | `joint_position` 7, `actions` 8 (openpi DROID fine-tuning format) | 3 | not from the DROID release: a third party's own Franka data in DROID format. Task lists include "Move the cup to the right", "Move the coke bottle to the right", "Move the bowl away from you", "Put the marker inside the bowl". Gripper state key and licence unverified |

- No small, official DROID subset with joint positions was found on the Hub. The original RLDS `droid_100` sample
  (`gs://gresearch/robotics/droid_100`, about 2 GB — size from memory, **unverified**) contains joint positions and
  joint-velocity actions for the same 100 episodes as `lerobot/droid_100`, but then the episode problem below remains.
- The LeRobot v3 format allows downloading selected files of `lerobot/droid_1.0.1` rather than all 414.71 GB, but
  episodes are packed many per file, so the cost of fetching, say, 20 chosen episodes is not known until the episode
  index (part of `meta/`, size not checked) is read.

## 4. Suitable episodes

- `droid_100`: 46 episodes have an instruction; 7 have a container or fragile-plausible manipulated object (pan,
  glass, yellow mug, cup, small bottle, pot, bottles), below the 8 the check asks for; 3 more involve lids.
- The full set has 95,658 episodes with up to three instructions each; selecting ≥ 10 container/fragile episodes by
  instruction text is straightforward once the task metadata is read (metadata only; size not checked).

## 5. Options

1. **Selective download from `lerobot/droid_1.0.1`** (recommended if DROID is wanted): read its `meta/` first, choose
   10–12 episodes by instruction, fetch only the data and video files that contain them, plus openpi's
   `norm_stats.json`. Size known only after the metadata step; I would report it and stop before fetching anything
   if it would take free space below 40 GB (42.97 GB free now).
2. **RLDS `droid_100`**: small and official, but only 7 suitable episodes; needs a TFDS reader (not installed).
3. **Drop DROID** and look for a different second non-LIBERO checkpoint (the requirement stays open either way).

Whichever option: the DROID arm would remain open loop only, with a joint-space speed proxy unless the kinematics
step is added.
