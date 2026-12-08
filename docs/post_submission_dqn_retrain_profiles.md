**Post-submission result (8 December 2026). Not in the submitted report or paper; the report's numbers are unchanged. New checkpoints were trained for this note; the published checkpoints are untouched.**

# Masked DQN retrained on tenant profiles + floor-derived `hybrid_mandatory` (T9)

Question: T8 found the published DQN (trained on the random per-request stream) costs only about 1.06x reuse-first under real attack traffic with named tenant profiles and `hybrid_mandatory_mode: from_floor`. Does a DQN **trained on that realistic setup** close or reverse the gap? Costs below are mean total reward over 250-decision episodes, negative; a ratio above 1 means costlier than reuse-first.

## 1. Commands, branch, commits, durations, gates

| Item | Value |
|---|---|
| Branch | `post-submission/dqn-retrain-profiles` (from `post-submission/tenant-profiles` at `7642faa`) |
| Training driver commit | `2abde1f` (`experiments/post_submission_retrain_profiles.py`) |
| Evaluation script commit | `61eb8c4` (`experiments/post_submission_eval_retrained_profiles.py`) |
| Results / logs commit | the commit containing this note |
| Gates before training | threshold step 1 (`python -m experiments.post_submission_threshold_grid --step1-only`): MATCH, S1 and S3; T8 gate (`python -m experiments.post_submission_tenant_profiles --gate-only`): all MATCH |
| Pilot (`--pilot`, console output only, no log) | S1 seed 1, 2,000 steps: 6.6 s; linear estimate for 6 x 75,000 steps 1,493 s (24.9 min) |
| Training (`python -m experiments.post_submission_retrain_profiles`) | 6 runs, total 959.2 s (16.0 min); start 2026-12-08T10:35:58.998033+00:00; HEAD 2abde1f; clean tree at start: True |
| Evaluation gate (`--gate-only`) | all MATCH, including the S3 always-hybrid regret mean 23.375 |
| Evaluation (`python -m experiments.post_submission_eval_retrained_profiles`) | 200 evaluations, 272.3 s (4.5 min); gate in the run: all_match = True (18.4 s); HEAD 61eb8c4 |

In the evaluation JSON, `working_tree_clean` is `false` only because the train log and the checkpoint-hash list (new, uncommitted at that moment) were untracked; `git_status_porcelain` lists exactly those two files.

Gate (published x baseline, `report` table), measured vs published, 2 decimals:

| Scenario | policy | measured | published | match |
|---|---|---:|---:|---|
| S1 | reuse_first | -5062.7604 | -5062.76 | True |
| S1 | always_pqc | -16939.0262 | -16939.03 | True |
| S1 | static_threshold_0.9 | -64648.4475 | -64648.45 | True |
| S1 | always_hybrid | -64776.6125 | -64776.61 | True |
| S1 | old_dqn | -11524.5711 | -11524.57 | True |
| S3 | reuse_first | -5062.7604 | -5062.76 | True |
| S3 | always_pqc | -16939.0262 | -16939.03 | True |
| S3 | static_threshold_0.9 | -38566.8700 | -38566.87 | True |
| S3 | always_hybrid | -59346.0019 | -59346.00 | True |
| S3 | old_dqn | -10784.7571 | -10784.76 | True |

## 2. Training recipe (identical to Phase 4b except two config keys)

- Function: `experiments.train.train` (the Phase 4b call), masked DQN only, S1 and S3, training seeds 1, 4, 7, **75,000 steps** each, `eval_every` = 75,000 (final snapshot only), as `experiments/phase4b_train_all.py`.
- Base configs: S1 `configs/default.yaml`, S3 `configs/scenarios/s3_degradation.yaml`. Provider: `replay_provider_factory()` (RTIoT2022ReplayProvider on the real held-out benign-then-attack rows, start offset = episode seed), imported from `experiments/phase4b_common.py` (the committed copy of `scratchpad/phase4b_common.py`; identical apart from line endings).
- **The only change:** `tenant_profiles_path: configs/tenant_profiles/india_sectors.yaml` and `hybrid_mandatory_mode: from_floor`; floor table default / `report`. No soft-reward agent, no S2, no hyperparameter change.

| Run | Checkpoint | Seconds | Final reward-window avg (training) | SHA-256 |
|---|---|---:|---:|---|
| S1 seed 1 | `checkpoints/post_submission/profiles_dqn_s1_seed1.pt` | 158.5 | -19.294 | `5b8ea1031171e1ed01e711bdbd960a104d9f2e4dfb23b587ce704890e6c11cc9` |
| S1 seed 4 | `checkpoints/post_submission/profiles_dqn_s1_seed4.pt` | 159.0 | -19.054 | `a6016a1513f6d43b13bdac8a05615d73f173ee099217610e02d2ed3658b9eb12` |
| S1 seed 7 | `checkpoints/post_submission/profiles_dqn_s1_seed7.pt` | 162.1 | -19.271 | `1f0190f0112dad41f42d9dc520a018410739ca07ca1991cb86d64a0a1efec7a8` |
| S3 seed 1 | `checkpoints/post_submission/profiles_s3_masked_seed1.pt` | 160.5 | -19.163 | `194987402e942f2ae466b4330f61bcbbdbf2369f12c3694d26ff273a539896ed` |
| S3 seed 4 | `checkpoints/post_submission/profiles_s3_masked_seed4.pt` | 162.9 | -19.082 | `b5be5649fffe39e91198c410696b47b2914d15f125a001f14ae3c7e3a852819a` |
| S3 seed 7 | `checkpoints/post_submission/profiles_s3_masked_seed7.pt` | 155.4 | -19.201 | `b603a50e0e91b54af7eda527b248bf0049e91315f34e34f9a876774bc3d10c99` |

Original Phase 4b masked-run durations (`scratchpad/phase4b_train_log.json`, seconds): s1_masked_seed1 183.0, s1_masked_seed4 168.0, s1_masked_seed7 144.3, s3_masked_seed1 1236.2, s3_masked_seed4 140.8, s3_masked_seed7 123.4. The S3 seed 1 value is far above the others in that log; the other five are 123-183 s, the six new runs 155-163 s.

The training reward averages (about -19) are not comparable with the original runs' (about -27 to -28): the request stream and the mandatory-flag rule differ, so the environment's reward scale differs. Hashes are also in `docs/post_submission_profiles_checkpoints_sha256.txt`; the 26 published checkpoints were re-checked against `docs/checkpoints_sha256.txt` after training and are unchanged. The new checkpoints are not committed (they are gitignored); copies with a SHA-256 manifest are in `C:\Placements\smartkeynet_backup_2026-12-08_retrain\`.

## 3. Main table: `profiles_from_floor` (the setup the new DQN was trained on)

Floor table `report`, eval seeds 900-907. Costs: mean total reward (negative). DQN = pooled mean of three checkpoint means.

| Scenario | Setting | Reuse-first | Old DQN | New DQN | **Old / reuse-first** | **New / reuse-first** | New / old |
|---|---|---:|---:|---:|---:|---:|---:|
| S1 | baseline | -1,101.5 | -1,384.1 | -1,384.2 | 1.257 | 1.257 | 1.000 |
| S1 | transition_t50 | -2,670.7 | -2,812.8 | -2,695.6 | 1.053 | 1.009 | 0.958 |
| S1 | transition_t125 | -2,673.8 | -2,824.9 | -2,731.3 | 1.057 | 1.022 | 0.967 |
| S1 | transition_t200 | -2,678.7 | -2,871.4 | -2,815.1 | 1.072 | 1.051 | 0.980 |
| S1 | steady_attack | -2,641.6 | -2,777.2 | -2,641.6 | 1.051 | 1.000 | 0.951 |
| S3 | baseline | -1,101.5 | -1,398.3 | -1,492.9 | 1.269 | 1.355 | 1.068 |
| S3 | transition_t50 | -2,670.7 | -2,887.4 | -2,849.4 | 1.081 | 1.067 | 0.987 |
| S3 | transition_t125 | -2,673.8 | -2,839.3 | -2,897.8 | 1.062 | 1.084 | 1.021 |
| S3 | transition_t200 | -2,678.7 | -2,892.1 | -2,971.1 | 1.080 | 1.109 | 1.027 |
| S3 | steady_attack | -2,641.6 | -2,771.5 | -2,807.3 | 1.049 | 1.063 | 1.013 |

## 4. New-DQN training-seed spread and REUSE counts (`profiles_from_floor`)

Per-checkpoint cost / reuse-first (seeds 1, 4, 7), and the standard deviation across the 8 eval episodes of the pooled DQN entry (reuse-first's is shown for scale):

| Scenario | Setting | New seed 1 | New seed 4 | New seed 7 | New min-max | Old min-max | std (new pooled) | std (old pooled) | std (reuse-first) |
|---|---|---:|---:|---:|---|---|---:|---:|---:|
| S1 | baseline | 1.257 | 1.257 | 1.257 | 1.257-1.257 | 1.257-1.257 | 36.8 | 36.9 | 2.6 |
| S1 | transition_t50 | 1.009 | 1.009 | 1.009 | 1.009-1.009 | 1.009-1.079 | 11.4 | 86.0 | 5.5 |
| S1 | transition_t125 | 1.022 | 1.021 | 1.022 | 1.021-1.022 | 1.021-1.079 | 17.5 | 71.3 | 5.0 |
| S1 | transition_t200 | 1.051 | 1.051 | 1.051 | 1.051-1.051 | 1.051-1.090 | 32.4 | 55.1 | 6.4 |
| S1 | steady_attack | 1.000 | 1.000 | 1.000 | 1.000-1.000 | 1.000-1.080 | 2.6 | 97.9 | 2.6 |
| S3 | baseline | 1.338 | 1.364 | 1.364 | 1.338-1.364 | 1.156-1.373 | 54.9 | 106.4 | 2.6 |
| S3 | transition_t50 | 1.049 | 1.076 | 1.076 | 1.049-1.076 | 1.022-1.173 | 50.1 | 253.7 | 5.5 |
| S3 | transition_t125 | 1.061 | 1.095 | 1.095 | 1.061-1.095 | 1.038-1.096 | 61.9 | 74.7 | 5.0 |
| S3 | transition_t200 | 1.094 | 1.117 | 1.117 | 1.094-1.117 | 1.053-1.118 | 61.6 | 85.8 | 6.4 |
| S3 | steady_attack | 1.043 | 1.073 | 1.071 | 1.043-1.073 | 1.017-1.085 | 48.0 | 92.8 | 2.6 |

REUSE decisions per 250-decision episode (mean), and fresh key issuances per episode:

| Scenario | Setting | REUSE: reuse-first | REUSE: old DQN | REUSE: new DQN | fresh keys: reuse-first | fresh: old | fresh: new |
|---|---|---:|---:|---:|---:|---:|---:|
| S1 | baseline | 231.0 | 117.9 | 117.9 | 19.0 | 132.1 | 132.1 |
| S1 | transition_t50 | 218.5 | 164.9 | 207.5 | 31.5 | 85.1 | 42.5 |
| S1 | transition_t125 | 217.9 | 159.7 | 193.4 | 32.1 | 90.3 | 56.6 |
| S1 | transition_t200 | 216.0 | 139.8 | 159.8 | 34.0 | 110.2 | 90.2 |
| S1 | steady_attack | 231.0 | 180.8 | 231.0 | 19.0 | 69.2 | 19.0 |
| S3 | baseline | 231.0 | 115.2 | 78.1 | 19.0 | 134.8 | 171.9 |
| S3 | transition_t50 | 218.5 | 168.8 | 151.7 | 31.5 | 81.2 | 98.3 |
| S3 | transition_t125 | 217.9 | 154.8 | 133.0 | 32.1 | 95.2 | 117.0 |
| S3 | transition_t200 | 216.0 | 133.8 | 103.5 | 34.0 | 116.2 | 146.5 |
| S3 | steady_attack | 231.0 | 187.0 | 170.2 | 19.0 | 63.0 | 79.8 |

## 5. The new DQN on the `published` request stream (does it generalise back?)

Old random stream (coin-flip mandatory flags, random tenants). Same policies and settings.

| Scenario | Setting | Reuse-first | Old DQN | New DQN | Old / reuse-first | New / reuse-first | New / old | New per-seed ratios (1, 4, 7) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| S1 | baseline | -5,062.8 | -11,524.6 | -11,524.5 | 2.276 | 2.276 | 1.000 | 2.276 / 2.276 / 2.276 |
| S1 | transition_t50 | -5,187.3 | -5,981.7 | -5,965.1 | 1.153 | 1.150 | 0.997 | 1.150 / 1.150 / 1.150 |
| S1 | transition_t125 | -5,192.8 | -7,663.3 | -7,656.9 | 1.476 | 1.475 | 0.999 | 1.472 / 1.472 / 1.479 |
| S1 | transition_t200 | -5,160.6 | -10,172.5 | -10,179.7 | 1.971 | 1.973 | 1.001 | 1.968 / 1.968 / 1.981 |
| S1 | steady_attack | -5,200.3 | -5,215.7 | -5,200.6 | 1.003 | 1.000 | 0.997 | 1.000 / 1.000 / 1.000 |
| S3 | baseline | -5,062.8 | -10,784.8 | -11,739.2 | 2.130 | 2.319 | 1.088 | 2.278 / 2.292 / 2.386 |
| S3 | transition_t50 | -5,187.3 | -9,527.3 | -10,333.4 | 1.837 | 1.992 | 1.085 | 1.405 / 2.677 / 1.894 |
| S3 | transition_t125 | -5,192.8 | -9,410.8 | -10,300.5 | 1.812 | 1.984 | 1.095 | 1.633 / 2.307 / 2.010 |
| S3 | transition_t200 | -5,160.6 | -10,120.9 | -10,998.0 | 1.961 | 2.131 | 1.087 | 1.980 / 2.148 / 2.265 |
| S3 | steady_attack | -5,200.3 | -9,343.4 | -9,870.5 | 1.797 | 1.898 | 1.056 | 1.236 / 2.699 / 1.759 |

## 6. Regret, waiting, safety

Regret events (deferrals) and waiting steps (`deferred_critical_steps`), mean per episode; the deferred-request count split by the floor the request had (SERVE_HYBRID vs lower) is `deferrals` in the JSON.

| Request config | Scenario | Setting | regret RF / old / new | waiting RF / old / new | deferred (floor HYBRID) RF / old / new |
|---|---|---|---|---|---|
| profiles_from_floor | S1 | baseline | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| profiles_from_floor | S1 | transition_t50 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| profiles_from_floor | S1 | transition_t125 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| profiles_from_floor | S1 | transition_t200 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| profiles_from_floor | S1 | steady_attack | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| profiles_from_floor | S3 | baseline | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| profiles_from_floor | S3 | transition_t50 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| profiles_from_floor | S3 | transition_t125 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| profiles_from_floor | S3 | transition_t200 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| profiles_from_floor | S3 | steady_attack | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| published | S1 | baseline | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| published | S1 | transition_t50 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| published | S1 | transition_t125 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| published | S1 | transition_t200 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| published | S1 | steady_attack | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| published | S3 | baseline | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| published | S3 | transition_t50 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| published | S3 | transition_t125 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| published | S3 | transition_t200 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| published | S3 | steady_attack | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |

**Safety:** `floor_violations` = 0 and `policy_floor` inconsistencies with the table = 0 across all 120 policy entries (the run stops with a non-zero exit otherwise; it exited 0). Decisions where the delivered tier was below the label-implied floor (`posture.under_protected` in the JSON; the label-to-posture mapping is an assumption of T7) are reported there per entry (e.g. S1 `transition_t125` under `profiles_from_floor`: reuse-first 6, old DQN 18, new DQN 18 decisions over 24 episodes).

## 7. What this shows / what it does not show

### What this shows

- **Does the retrained DQN beat reuse-first in any setting? No.** Under `profiles_from_floor` the pooled new-DQN cost is strictly above reuse-first's in 9 of 10 cells, exactly equal in 1 (S1 steady_attack) and below in 0, and 0 of the 30 individual checkpoint x cell combinations are below it. The lowest pooled ratio is 1.0000 (S1 steady_attack), i.e. no cell is below 1; on the `published` stream, 0 of 10 pooled cells and 0 of 30 checkpoint x cell combinations are below reuse-first.
- **S1:** retraining narrows the gap under attack traffic. New / reuse-first is 1.009 (t50), 1.022 (t125), 1.051 (t200) and 1.000 (steady attack), against 1.053, 1.057, 1.072 and 1.051 for the old DQN. Under steady attack the new DQN's REUSE count equals reuse-first's (231.0) and its pooled cost is exactly equal to reuse-first's (ratio 1.0): it matches, it does not beat. On the benign `baseline` setting it is 1.257, indistinguishable from the old DQN (1.257).
- **S3:** retraining gave no consistent improvement. New / reuse-first is 1.355 (baseline), 1.067 (t50), 1.084 (t125), 1.109 (t200), 1.063 (steady), against old 1.269, 1.081, 1.062, 1.080, 1.049. The new DQN is cheaper than the old one in 1 of 5 S3 settings and costlier in the other 4. At `transition_t125`, the setting T8 headlined, it is 1.084 for the new DQN versus 1.062 for the old one (S1: 1.022 versus 1.057).
- **Training-seed spread:** under `profiles_from_floor` the S1 checkpoints agree closely (at t125: 1.021-1.022); the S3 checkpoints spread more (at t125: 1.061-1.095). On the `published` stream the S3 spread is large (e.g. `transition_t50`: 1.405 / 2.677 / 1.894), so any single S3 checkpoint would give a very different number from the pooled one.
- **Behaviour change:** where the new DQN improved (S1 attack settings) it did so by reusing keys more: at `transition_t125` it makes 193.4 REUSE decisions per episode against 159.7 for the old DQN and 217.9 for reuse-first. In every cell reuse-first still reuses more than either DQN, except where equal.
- **Generalisation back:** on the `published` stream the new DQN is within a few percent of the old one in S1 (new / old between 0.997 and 1.001) and costlier in S3 in all five settings (1.056-1.095). Both DQNs remain well above reuse-first there (S1 baseline 2.276), as in the report.
- Safety held throughout: zero floor violations and no policy_floor inconsistency, for every policy including the new checkpoints.

### What this does not show

- It does not show that no DQN can beat reuse-first: **one recipe** was used (Phase 4b settings, 75,000 steps, three training seeds, no tuning of learning rate, network, exploration, reward or training length), as specified for this task.
- Three training seeds per scenario; the S3 seed-to-seed spread is large enough that the pooled number is itself uncertain, and eight evaluation seeds per checkpoint give a modest sample.
- The tenant profiles and the class mix (S3 20 %, S2 30 %, S1 30 %, S0 20 %; equal traffic weights) are judgments, not data; `from_floor` changes what a mandatory flag means. Results depend on both.
- Training and evaluation traffic differ: training cycles through the 24,640-row replay stream (2,496 benign rows, then 22,144 attack rows; 89.9 % attack) from offset = seed, so the training stream is mostly attack rows; evaluation uses T7's fixed offsets in 250-decision episodes. The label-to-posture mapping and the benign/attack splice are T7's assumptions. RT-IoT2022 is one IoT testbed.
- The pool-size sweep (step 3a) has not been run; all numbers here use the default key pool. Reuse-first's cost under these settings may change with pool size, and so may the DQN's.
- Nothing here changes the submitted report, deck or paper.

## Files

- `docs/post_submission_dqn_retrain_profiles_results.json` (full results, provenance, assumptions), `docs/post_submission_dqn_retrain_profiles_train_log.json`, `docs/post_submission_profiles_checkpoints_sha256.txt`
- `experiments/post_submission_retrain_profiles.py`, `experiments/post_submission_eval_retrained_profiles.py`
