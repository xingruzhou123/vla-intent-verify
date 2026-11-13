# Proposal (not executed): recovering the true training layout of `lerobot/pi05_robocasa` (2026-11-13)

Why: the permutation adapter restores agreement with the recorded actions (r = 0.94, gripper sign 100 %), but it is
inferred from statistics and the frozen in-range sub-criterion was not met (`results/phase1/s0a/report.md`). An
independent confirmation of the layout would remove the remaining doubt. Nothing below has been done beyond the
metadata facts stated.

Known facts (Hub metadata, 2026-11-13):
- `config.json` of `lerobot/pi05_robocasa` names the run `pepijn223/pi05_robocasa_full_mean` and the base
  `lerobot/pi05_base`. That repository does not exist or is private (RepositoryNotFoundError).
- `lerobot/pi05_robocasa` has no `train_config.json` (the sibling `lerobot/smolvla_robocasa` has one) and an empty
  model card.
- The same author has 58 `robocasa_*` datasets on the Hub.

Steps, cheapest first:
1. Read `train_config.json` of `lerobot/smolvla_robocasa` (7 kB): it names a training dataset and revision, probably
   the same family as the π0.5 run. Compare that dataset's `meta/stats.json` (kilobytes) with the π0.5 normaliser
   statistics. A match in the permuted order, to rounding, identifies the layout and the dataset.
2. Check whether that dataset (or the 58 single-task ones) has earlier revisions with the ee-first order: list the
   commit history of `meta/info.json` / `meta/stats.json` (metadata only).
3. Read the LeRobot git history of `src/lerobot/envs/robocasa.py` and the RoboCasa conversion script for a change of
   concatenation order between the checkpoint's upload (2026-10-06) and the pinned commit (`e624f3f`, 2026-09-24) or
   later versions.
4. If 1–3 are inconclusive: ask the uploader through the model's Hub discussion page (owner's action; it is public).
5. Empirical fallback, needs approval because it runs the model: closed-loop success of the checkpoint on one
   RoboCasa task with and without the adapter (requires installing RoboCasa; S2-scale effort).

What would count as recovered: a dataset or code revision whose stated dimension order equals the adapter's order, and
whose statistics equal the checkpoint's to rounding.

## Step 1 done (2026-11-13, metadata only)

`lerobot/smolvla_robocasa`'s train config names `lerobot/robocasa_target_human_unified` (revision `a1c7cba1`, 25,307
episodes, 50 tasks, 188.39 GB; only `meta/info.json`, `meta/stats.json`, `meta/tasks.parquet` and the train config
were read). That dataset is in the wrapper's order. After the adapter's permutation the π0.5 checkpoint's statistics
line up with it (correlation of means 0.996 / 0.999 and of SDs 0.994 / 0.994 for state / action, against 0.15 / 0.12
and −0.19 / 0.45 at the same index), which independently supports the permutation. They are not identical to rounding
(largest difference 0.44, a base-position mean), so this is not the π0.5 run's exact training set. Steps 2–5 are
still open and not executed.
