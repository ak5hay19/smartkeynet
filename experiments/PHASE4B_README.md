# Phase 4b drivers (`experiments/phase4b_*.py`)

These six files are **byte-identical copies of the gitignored `scratchpad/` drivers from the Phase 4b campaign (file times 14 Sep 2026), copied on 7 Dec 2026 by `shutil.copy2`, not edited and not re-run.** Nothing in this note was produced by running them; every line below comes from reading the scripts and from hashing the files.

| File | Bytes | SHA-256 (identical in `scratchpad/` and here) |
|---|---|---|
| `phase4b_common.py` | 4410 | `8056f083fafd16f64d8866e455da3c306a2f27a4bd1cc9d9cea4b3587923b7eb` |
| `phase4b_gate_w3.py` | 4947 | `a7a5291f473bf70d94dd45152206414612d5fb53214b92dba1aaa0a8effa5a6e` |
| `phase4b_s3_comparison.py` | 4088 | `f9e06cfd94418c9b6ed143feb1a631d844e2ebfce2e42ac04fa6aca35ca34cc6` |
| `phase4b_s5_dose_response.py` | 3591 | `350a73bea3630a04a47b9dd943960912b74269abfeeaa445bb21f2f63197a858` |
| `phase4b_s6.py` | 4922 | `3f4189a68517be33b3491add26ed39dce890e0412e9e47dca4db543924bc2bc2` |
| `phase4b_train_all.py` | 4485 | `a5d4f3faf3cd041b13d9097951f2d53a433e6bc4b830bf2df7cc0af2955a7c64` |

(The SHA-256 values are of the files as they sit on the Windows working tree. If git converts line endings on another machine, the hashes there will differ.)

> **WARNING.** Running `phase4b_train_all.py` **retrains and overwrites** these checkpoints (paths quoted from the code): `checkpoints/dqn_s1_seed{1,4,7}.pt`, `checkpoints/soft_reward_s1_seed{1,4,7}.pt`, `checkpoints/s3_masked_seed{1,4,7}.pt`, `checkpoints/s3_soft_reward_seed{1,4,7}.pt`, `checkpoints/dqn_s2.pt`, `checkpoints/soft_reward_baseline_s2.pt`, and then `checkpoints/dqn_s1.pt` (copied from `dqn_s1_seed1.pt`), plus `scratchpad/phase4b_train_log.json`. The evaluation scripts **overwrite** their `scratchpad/*_results.json` files. **Do not run any of them on this laptop without a backup and the user's approval.**

## Per-script summary

Purposes are taken from each script's own docstring.

### `phase4b_common.py`
- **Purpose:** shared helpers for every `phase4b_*.py` (forecaster wiring under the real forecaster + recalibrated floor table). It chooses `RTIoT2022ReplayProvider` for ordinary training/evaluation and bare `LSTMForecastProvider` for the S5 sweep (the replay provider ignores `observation["threat_features"]`, the only channel the attacker shapes).
- **Reads:** `checkpoints/lstm_threat_forecaster.pt` (the `LSTM_CHECKPOINT` path, built from `__file__`); the real held-out RT-IoT2022 rows via `forecaster.rt_iot_replay.held_out_replay_rows()`.
- **Writes:** nothing.

### `phase4b_train_all.py`
- **Purpose:** Phase 4b retraining campaign: masked DQN + soft-reward baseline for S1, S2, S3. S1/S3: seeds 1, 4, 7 × 75,000 steps; S2: seed 0 × 25,000 steps.
- **Reads (configs):** `configs/default.yaml` (via `load_full_config()`), `configs/scenarios/s3_degradation.yaml`, `configs/soft_reward_baseline_s3.yaml`, `configs/soft_reward_baseline.yaml`, `configs/scenarios/s2_hndl.yaml`, `configs/soft_reward_baseline_s2.yaml`; the LSTM checkpoint through `phase4b_common`.
- **Writes:** the checkpoints listed in the warning above and `scratchpad/phase4b_train_log.json`.

### `phase4b_gate_w3.py`
- **Purpose:** Gate W3 re-run (S1 + S3): 3 training seeds (1, 4, 7) pooled, 8 eval seeds (900-907), `evaluate_multi_seed`, `StaticThresholdPolicy` tuned by grid search on `total_reward_mean`.
- **Reads:** `checkpoints/dqn_s1_seed{1,4,7}.pt`, `checkpoints/s3_masked_seed{1,4,7}.pt`, `configs/default.yaml`, `configs/scenarios/s3_degradation.yaml`, the LSTM checkpoint (through `phase4b_common`).
- **Writes:** `scratchpad/phase4b_gate_w3_results.json`.

### `phase4b_s3_comparison.py`
- **Purpose:** S3 masked-vs-soft-reward comparison re-run: 3 training seeds × 8 eval seeds (900-907), checkpoint-averaged `below_floor_rate`, `regret_events`, `forced_rekey_ratio`, `total_reward`.
- **Reads:** `checkpoints/s3_masked_seed{1,4,7}.pt`, `checkpoints/s3_soft_reward_seed{1,4,7}.pt`, `configs/scenarios/s3_degradation.yaml`, `configs/soft_reward_baseline_s3.yaml`, the LSTM checkpoint.
- **Writes:** `scratchpad/phase4b_s3_comparison_results.json`.

### `phase4b_s5_dose_response.py`
- **Purpose:** S5 dose-response sweep: 11 evenly spaced alphas (0.0-1.0), 5 eval seeds (900-904), masked DQN vs soft-reward baseline on S2, each frozen (`GreedyDQNPolicy`), with bare `LSTMForecastProvider` as attackable base/shadow provider.
- **Reads:** `checkpoints/dqn_s2.pt`, `checkpoints/soft_reward_baseline_s2.pt`, `configs/scenarios/s2_hndl.yaml`, `configs/soft_reward_baseline_s2.yaml`, the LSTM checkpoint.
- **Writes:** `scratchpad/phase4b_s5_results.json`.

### `phase4b_s6.py`
- **Purpose:** S6 migration-wave re-check under the real forecaster and the retrained S1 checkpoint; reuses `dashboard/render_migration_wave*.py` attribution code; prints per-event attribution; regenerates no dashboard HTML.
- **Reads:** `checkpoints/dqn_s1.pt`, `configs/scenarios/s6_migration.yaml` (sets `max_steps` to 250 in memory, seed 900), the LSTM checkpoint.
- **Writes:** `scratchpad/phase4b_s6_results.json`.

## Dependencies on `scratchpad/` paths

The copies only work when run **from the repo root, with the original `scratchpad/` folder present** (it is gitignored, so a fresh clone does not have it), and the `sys.path.insert(0, ".")` line in each script assumes the repo root is the current directory. Not edited, so these remain:

| Script | Import of scratchpad code | `scratchpad/` file written |
|---|---|---|
| `phase4b_train_all.py` | `from scratchpad.phase4b_common import replay_provider_factory, lstm_provider_factory` | `scratchpad/phase4b_train_log.json` |
| `phase4b_gate_w3.py` | `from scratchpad.phase4b_common import replay_provider_factory` | `scratchpad/phase4b_gate_w3_results.json` |
| `phase4b_s3_comparison.py` | `from scratchpad.phase4b_common import replay_provider_factory` | `scratchpad/phase4b_s3_comparison_results.json` |
| `phase4b_s5_dose_response.py` | `from scratchpad.phase4b_common import lstm_provider_factory` | `scratchpad/phase4b_s5_results.json` |
| `phase4b_s6.py` | `from scratchpad.phase4b_common import replay_provider_factory` | `scratchpad/phase4b_s6_results.json` |
| `phase4b_common.py` | none (it is the module imported above) | none |

Note that `phase4b_common.py` finds the LSTM checkpoint relative to its own location (`Path(__file__).resolve().parent.parent / "checkpoints" / ...`), which resolves to the repo's `checkpoints/` from either `scratchpad/` or `experiments/`. The other scripts import it as `scratchpad.phase4b_common`, so the copy in `experiments/` is not the one they load.

## What already reproduces part of this without `scratchpad/`

- `experiments/remeasure_baselines.py` re-states the forecaster-wiring helper from `scratchpad/phase4b_common.py` "unchanged in logic, because committed code cannot import scratchpad" (its own docstring). It re-measures the non-learned baselines on S1/S3 and hard-gates on reproducing the Gate W3 `StaticThresholdPolicy(0.9)` reward; results in `docs/baselines_remeasured.md`.
- `experiments/s5_attacked_floor_check.py` re-derives the Phase 4b S5 setup (its doc says it was re-derived from `scratchpad/phase4b_s5_dose_response.py`) and checks the attacked-floor count; results in `docs/s5_attacked_floor_check.md`.

Neither was re-run for this note.

## Result files left in `scratchpad/` (not committed)

Kept in `scratchpad/` and in the backup `C:\Placements\smartkeynet_backup_2026-12-07\scratchpad\`; **not committed** (they match the `*_results.json` / `phase4b_train_log.json` ignore rule of this task, and `scratchpad/` is gitignored).

| File | Bytes | SHA-256 | Status |
|---|---|---|---|
| `phase4b_gate_w3_results.json` | 3421 | `45abcc58d7a299680f6cd4915427db7a25bd57594e79b26002e7ae51431921ad` | kept in scratchpad and in the backup, not committed |
| `phase4b_s3_comparison_results.json` | 2709 | `5af16a0fe8f36c0c321f62e59ebbfb05e4d0930dadb0c472c73e76a8bf9e5a7b` | kept in scratchpad and in the backup, not committed |
| `phase4b_s5_results.json` | 3851 | `3bb555f984588859aadc4f580ce27606e3b0a64b158efea6c8564ae334765a61` | kept in scratchpad and in the backup, not committed |
| `phase4b_s6_results.json` | 2081 | `8c95f06640f741fc0b22b10a337fa3bd6138341fd192dc5af2f280bdf273459c` | kept in scratchpad and in the backup, not committed |
| `phase4b_train_log.json` | 2319 | `5052c2cb6ad53c2c143ac0a6517761f96532c0feaa36f852bed0bb25c2521156` | kept in scratchpad and in the backup, not committed |

Also not copied: `sample.pcap`, `gen_pcap_fixtures.py`, `s5fix_step1_diagnose.py`, `s5fix_step3_small_slice.py` (they remain in `scratchpad/` and in the backup).
