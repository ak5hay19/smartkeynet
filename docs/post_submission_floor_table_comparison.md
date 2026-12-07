**Post-submission result (8 December 2026). Not in the submitted report or paper; the report's numbers are unchanged.**

# Threat-level coverage and floor-table comparison (fix 1b, parts A + B)

All numbers below are **post-submission (8 Dec 2026)**, copied from `docs/post_submission_floor_table_comparison_results.json` (evaluation only; no training, no checkpoint written).

## 1. Run

- Command: `python -m experiments.post_submission_floor_table_comparison` (branch `post-submission/floor-table-comparison`, script commit `97a81f8`, HEAD at run time `97a81f8`, working tree clean: True).
- Duration: 98.3 s for 76 evaluations (each = 8 eval seeds 900-907 x 250 decisions; DQN on S1/S3 = 3 checkpoints). Timestamps in the JSON are UTC.
- Reproduction gate (`report` table, S1 and S3, all five policies, 2 decimals): **all MATCH**, 18.0 s. Published values from `docs/baselines_remeasured.md` / report Table 8.1. S2 has no published numbers for these seeds; all S2 numbers are new.
- S1: `configs/default.yaml`, S3: `configs/scenarios/s3_degradation.yaml`, both with the real-data replay forecaster; S2: `configs/scenarios/s2_hndl.yaml` with the bare LSTM forecaster (the known out-of-distribution placeholder input).
- Consistency check: every recorded `policy_floor` equalled `table[(class, ratcheted posture)]` for the table in use, in all 76 evaluations (0 mismatches). `floor_violations` = 0 in every run.

## 2. Part A: which threat levels do the experiments reach? (`report` table)

Posture per decision = nearest anchor of `threat_score` (0 / 0.5 / 1; boundaries 0.25 and 0.75); ratcheted posture = running maximum within the episode. "First decision" is the 0-based decision index inside the episode. Instantaneous and ratcheted counts are identical in every scenario (the score never falls back below a level it has reached). In each scenario all five policies see the same threat-score range and visit the same cells, so one row per scenario is shown (DQN pooled: S1/S3 24 episodes, S2 8; rules 8).

| Scenario | CALM % | ELEVATED % | HIGH % | First decision at ELEVATED | First decision at HIGH | threat score min / mean / max | Cells visited (class/ratcheted posture) |
|---|---|---|---|---|---|---|---|
| S1 | 100.0 | 0.0 | 0.0 | never (0/24 episodes) | never (0/24 episodes) | 0.056 / 0.075 / 0.152 | 4 of 12: S0/CALM, S1/CALM, S2/CALM, S3/CALM |
| S2 | 0.0 | 18.7 | 81.3 | decision 0 / 0 / 0 (min/median/max; 8/8 episodes) | decision 38 / 48.5 / 50 (min/median/max; 8/8 episodes) | 0.730 / 0.768 / 0.777 | 8 of 12: S0/ELEVATED, S0/HIGH, S1/ELEVATED, S1/HIGH, S2/ELEVATED, S2/HIGH, S3/ELEVATED, S3/HIGH |
| S3 | 100.0 | 0.0 | 0.0 | never (0/24 episodes) | never (0/24 episodes) | 0.056 / 0.075 / 0.152 | 4 of 12: S0/CALM, S1/CALM, S2/CALM, S3/CALM |

**S1 and S3 stay at CALM throughout: yes.** 100.0 % of decisions at CALM in both, threat score never above 0.152 (the ELEVATED boundary is 0.25). Cause, from the recorded replay positions: the replay starts at combined-stream row = eval seed (900-907) and consumes 257-288 rows per episode (end row at most 1195), while the benign span of the stream has 2496 rows; `all_rows_in_benign_span` is True for every S1/S3 episode. So S1/S3 replay benign rows only.

S2 (placeholder LSTM input) never sits at CALM: ELEVATED from decision 0, HIGH from decision 38-50; its threat score stays in a narrow band close to the 0.75 boundary.

## 3. The four floor tables (12 cells each)

Cells are the minimum tier (C = SERVE_CLASSICAL, P = SERVE_PQC, H = SERVE_HYBRID) at CALM / ELEVATED / HIGH. `*` = differs from `report`.

| Class | report | mosca | mosca_y0 | mosca_z_plus5 |
|---|---|---|---|---|
| S0 | C C P | C C P | C C C* | C C C* |
| S1 | C P P | C P P | C C* P | C C* P |
| S2 | P P H | P P P* | C* C* P* | C* P P* |
| S3 | H H H | H H H | H H H | H H H |

Differing cells that were actually visited (same for every policy; from `differing_cells_visited`):

| Scenario | mosca (differs at: S2/HIGH) | mosca_y0 (differs at: S0/HIGH, S1/ELEVATED, S2/CALM, S2/ELEVATED, S2/HIGH) | mosca_z_plus5 (differs at: S0/HIGH, S1/ELEVATED, S2/CALM, S2/HIGH) |
|---|---|---|---|
| S1 | none | S2/CALM | S2/CALM |
| S2 | S2/HIGH | S0/HIGH, S1/ELEVATED, S2/ELEVATED, S2/HIGH | S0/HIGH, S1/ELEVATED, S2/HIGH |
| S3 | none | S2/CALM | S2/CALM |

## 4. Part B: cost under each table (mean total reward over 8 eval seeds; ratio to the same policy under `report`)

Rewards are negative costs; a ratio above 1 means costlier than under `report`. **Masked-DQN checkpoints were trained under the `report` table**; DQN numbers under the other tables are that fixed policy evaluated under a different table, not retrained. DQN S1/S3 = mean of 3 checkpoint means (as published); S2 = one checkpoint.

**S1**

| Policy | report | mosca | mosca_y0 | mosca_z_plus5 |
|---|---|---|---|---|
| Reuse-first | -5,062.76 (x1.000) | -5,062.76 (x1.000) | -5,048.57 (x0.997) | -5,048.57 (x0.997) |
| Always-PQC | -16,939.03 (x1.000) | -16,939.03 (x1.000) | -16,939.03 (x1.000) | -16,939.03 (x1.000) |
| Static threshold 0.9 | -64,648.45 (x1.000) | -64,648.45 (x1.000) | -64,648.45 (x1.000) | -64,648.45 (x1.000) |
| Always-hybrid | -64,776.61 (x1.000) | -64,776.61 (x1.000) | -64,776.61 (x1.000) | -64,776.61 (x1.000) |
| Masked DQN | -11,524.57 (x1.000) | -11,524.57 (x1.000) | -12,622.03 (x1.095) | -12,622.03 (x1.095) |

**S2**

| Policy | report | mosca | mosca_y0 | mosca_z_plus5 |
|---|---|---|---|---|
| Reuse-first | -5,185.92 (x1.000) | -5,059.69 (x0.976) | -5,062.64 (x0.976) | -5,062.68 (x0.976) |
| Always-PQC | -29,146.74 (x1.000) | -16,939.03 (x0.581) | -16,939.03 (x0.581) | -16,939.03 (x0.581) |
| Static threshold 0.9 | -64,648.45 (x1.000) | -64,648.45 (x1.000) | -64,648.45 (x1.000) | -64,648.45 (x1.000) |
| Always-hybrid | -64,776.61 (x1.000) | -64,776.61 (x1.000) | -64,776.61 (x1.000) | -64,776.61 (x1.000) |
| Masked DQN | -5,628.65 (x1.000) | -5,438.58 (x0.966) | -9,930.98 (x1.764) | -9,693.23 (x1.722) |

**S3**

| Policy | report | mosca | mosca_y0 | mosca_z_plus5 |
|---|---|---|---|---|
| Reuse-first | -5,062.76 (x1.000) | -5,062.76 (x1.000) | -5,048.57 (x0.997) | -5,048.57 (x0.997) |
| Always-PQC | -16,939.03 (x1.000) | -16,939.03 (x1.000) | -16,939.03 (x1.000) | -16,939.03 (x1.000) |
| Static threshold 0.9 | -38,566.87 (x1.000) | -38,566.87 (x1.000) | -38,566.87 (x1.000) | -38,566.87 (x1.000) |
| Always-hybrid | -59,346.00 (x1.000) | -59,346.00 (x1.000) | -59,342.72 (x1.000) | -59,342.72 (x1.000) |
| Masked DQN | -10,784.76 (x1.000) | -10,784.76 (x1.000) | -11,524.60 (x1.069) | -11,524.60 (x1.069) |

Masked DQN, std of total reward over the pooled eval episodes (S1/S3: 24, S2: 8):

| Scenario | report | mosca | mosca_y0 | mosca_z_plus5 |
|---|---|---|---|---|
| S1 | 1,096.18 | 1,096.18 | 1,099.08 | 1,099.08 |
| S2 | 323.42 | 417.02 | 1,250.51 | 1,080.82 |
| S3 | 1,717.18 | 1,717.18 | 1,519.04 | 1,519.04 |

Regret events and waiting (deferred-critical) steps, per episode mean, where non-zero: S3/report/Always-hybrid: regret 23.375, waiting 779.375; S3/mosca/Always-hybrid: regret 23.375, waiting 779.375; S3/mosca_y0/Always-hybrid: regret 23.375, waiting 779.375; S3/mosca_z_plus5/Always-hybrid: regret 23.375, waiting 779.375. Every other (scenario, table, policy) cell has 0 regret events and 0 waiting steps.

## 5. What this shows / does not show

**What this shows**

- Table choice in S1/S3 matters only through the CALM column, because nothing else is ever reached. `mosca` differs from `report` only at S2/HIGH, which S1/S3 never visit, and gives results identical to `report` for every policy in S1 and S3. `mosca_y0` and `mosca_z_plus5` differ at S2/CALM, which is visited: the rules change by at most 0.3 % (Reuse-first x0.9972), the fixed DQN by x1.095 on S1 and x1.069 on S3. `mosca_y0` and `mosca_z_plus5` give identical numbers in S1 and S3.
- S2 is where the table matters, since it spends 81.3 % of decisions at HIGH. Under `mosca` (S2/HIGH hybrid -> PQC) Always-PQC drops from -29,146.74 to -16,939.03 (x0.581), Reuse-first x0.976, the fixed DQN x0.966. Under the two looser variants the fixed DQN costs x1.764 (`mosca_y0`) and x1.722 (`mosca_z_plus5`), while Reuse-first is x0.976 and x0.976. Both variants lower the floors (more CLASSICAL, fewer PQC/HYBRID cells) relative to `report`; the DQN's cost rises anyway.
- Static threshold 0.9 and Always-hybrid cost the same under every table in S1 and S2, and Static threshold 0.9 also in S3; Always-hybrid on S3 changes by x0.9999. Their S2 costs equal their S1 costs (-64,648.45 and -64,776.61).
- `floor_violations` was 0 in every one of the 76 evaluations: the mask keeps safety for any of the four tables, by construction. The `policy_floor` check also confirms the environment really used the intended table in every run.

**What this does not show**

- Nothing about retraining: the DQN was never retrained here, so its numbers under `mosca`, `mosca_y0` and `mosca_z_plus5` say how a policy trained for `report` behaves under another table, not what a DQN trained for that table would achieve.
- Nothing about S1/S3 behaviour at ELEVATED or HIGH: those cells are never exercised there (Part A), so their cost under any table is unmeasured in S1/S3.
- S2's LSTM input is the known out-of-distribution placeholder (the scripted threat schedule reaches the LSTM through the synthetic placeholder `threat_features` channel, zero-padded to its input width, not through real traffic features), so S2's threat levels (0.73-0.78) and every S2 number are not evidence about real traffic.
- The mechanism behind the DQN getting costlier under looser tables (e.g. S1 REUSE decisions per episode 48.4 -> 16.5 under `mosca_y0`) was not investigated.
- One DQN checkpoint in S2; the 8 eval seeds are the same for every table, so the table-to-table differences are paired, but no significance test was run.
- `mosca_y0` and `mosca_z_plus5` are one-input sensitivity variants chosen by the task, not tables recommended by the sources.

## 6. Two answers

**Is retraining the DQN under another table (option C) worth it?** Not shown by these numbers: a non-`report` table changes the fixed DQN's cost by more than 5 % in S1 (x1.095), S2 (x1.764) and S3 (x1.069), but Reuse-first already beats the DQN in every scenario under every table, by 2.28x (S1) and 2.13x (S3) against a table effect of at most 9.5%, so only S2 is close (1.085x under `report`, 1.075x under `mosca`), and this evaluation-only run cannot say whether retraining would close that gap.

**Is making S1/S3 reach other threat levels (option D) needed?** Yes: S1 and S3 spend 100.0 % of their decisions at CALM (threat score at most 0.152), so only the 4 CALM cells are ever exercised there and only S2, with its placeholder input, reaches ELEVATED and HIGH.
