**Post-submission result (8 December 2026). Not in the submitted report or paper; the report's numbers are unchanged.**

# Real benign-to-attack transitions in S1 and S3 (option D)

All numbers below are **post-submission (8 Dec 2026)**, copied from `docs/post_submission_real_transition_results.json` (evaluation only; no training, no checkpoint written).

## 1. Run and code-confirmed facts

- Command: `python -m experiments.post_submission_real_transition` (branch `post-submission/real-threat-transition`, script commit `67c640a`, HEAD at run time `67c640a`, working tree clean: True); 152.2 s for 140 evaluations.
- Gate (`baseline` setting, `report` table, S1 and S3, all five policies, 2 decimals): **all MATCH** (16.0 s). T6's `--gate-only` also matched.
- Every recorded `policy_floor` equalled `table[(class, ratcheted posture)]` and `floor_violations` was 0, in all 140 evaluations.
- (a) B = 2,496 benign rows, stream length 24,640; the combined stream is the benign rows followed by the attack rows (`forecaster/rt_iot_replay.py` `held_out_replay_rows`; `experiments/remeasure_baselines.py:89-91`). Attack rows: 22,144.
- (b) The replay advances one row per **internal tick**, not per decision (`env/environment.py:812-857`, `update` at `:850`; `rt_iot_replay.py:258-259`). A decision can span several ticks: across these runs 257-288 rows were consumed per 250 decisions. The row at a decision is therefore read, not assumed: inside `act()` the provider's `_replay_pos - 1` (no forecaster update occurs between the environment preparing the decision and the policy acting); label = attack if row index >= B. "Tick 50/125/200" is approximate in decision units.
- (c) Warm start: `start_offset` just below B fills the first 64-row LSTM window with the 64 rows immediately preceding it in the stream, i.e. benign rows (`rt_iot_replay.py:245-254`); for `steady_attack` (start at B+200..B+207) the window is attack rows.
- (d) Training: one continuous episode per checkpoint (`experiments/train.py:194`, one `reset`), 75,000 steps (`phase4b_train_all.py:31`), replay start offset = training seed 1/4/7 (`phase4b_common.py:88-90`). One row per tick and at least one tick per decision means at least 75,000 rows, i.e. at least 3.04 passes of the 24,640-row stream, and the stream is 10.1 % benign / 89.9 % attack. **The DQN saw attack traffic in training, and mostly attack traffic.** The published all-benign evaluation is therefore the minority regime for it; attack traffic is in-distribution for the DQN here.
- (e) `run_scenario` does not expose the delivered tier per decision (`ScenarioResult` carries only the `floor_violations` count). The recorder recomputes it with the harness's own `_delivered_tier` (`experiments/harness.py:123`) from the public state and the chosen action, so delivered-tier numbers below use the same rule the harness uses for `floor_violations`.

**Settings** (replay start offset for eval seed s; offsets per seed are in the JSON): `baseline` = s (published, all benign); `transition_t50/t125/t200` = B - 50/125/200 + (s - 900); `steady_attack` = B + 200 + (s - 900).
**S3 blackout:** S3's QKD blackout runs at internal ticks 50-199 (configs/scenarios/s3_degradation.yaml: spike_start 50, spike_duration 150). transition_t50 and transition_t125 put the first attack row inside the blackout; transition_t200 puts it right after the blackout ends; steady_attack is attack throughout, including the blackout. Measured ticks consumed when the first attack-labelled decision appears: t50 44-51, t125 119-126, t200 194-201.

## 2. Coverage (`report` table, masked DQN pooled: 24 episodes; 8 per rule)

The replay does not depend on the scenario, so S1 and S3 see the same threat trajectories; one table serves both. Checked from the JSON: posture counts and detection lags are identical in S1 and S3 for every setting and policy, except always_hybrid in transition_t200 (S3's blackout defers that policy's requests, which shifts which decisions fall after the splice; S3 values for it: ratcheted CALM/ELEVATED/HIGH 41.1/28.1/30.7 %, lag to HIGH 2.25).
The table shows S1; posture shares and cells visited are identical for all five policies in every S1 setting.

| Setting | Ratcheted CALM / ELEV / HIGH % | Instantaneous CALM / ELEV / HIGH % | First decision at ELEVATED (min/median/max) | First decision at HIGH (min/median/max) | Threat score min / mean / max | Cells visited |
|---|---|---|---|---|---|---|
| baseline | 100.0 / 0.0 / 0.0 | 100.0 / 0.0 / 0.0 | never | never | 0.056 / 0.075 / 0.152 | 4 of 12 |
| transition_t50 | 14.9 / 2.8 / 82.2 | 16.2 / 1.5 / 82.2 | 27 / 38 / 45 | 32 / 46 / 50 | 0.046 / 0.822 / 0.975 | 12 of 12 |
| transition_t125 | 12.9 / 33.2 / 53.9 | 43.9 / 2.2 / 53.9 | 22 / 33 / 38 | 90 / 118 / 123 | 0.044 / 0.574 / 0.975 | 12 of 12 |
| transition_t200 | 41.1 / 33.9 / 25.0 | 72.6 / 2.4 / 25.0 | 79 / 105 / 111 | 159 / 192 / 195 | 0.042 / 0.313 / 0.975 | 12 of 12 |
| steady_attack | 0.0 / 0.0 / 100.0 | 0.0 / 0.0 / 100.0 | 0 / 0 / 0 | 0 / 0 / 0 | 0.968 / 0.975 / 0.976 | 4 of 12 |

Attack-labelled share of decisions: baseline 0.0 %, transition_t50 83.4 %, transition_t125 55.0 %, transition_t200 26.2 %, steady_attack 100.0 %.

## 3. Detection (`report` table)

Lag = decision index of the first ratcheted level minus the decision index of the first attack-labelled decision (negative = the level was reached **before** any attack-labelled row). `n early` = episodes where that happened. The label-floor mapping (attack = HIGH, benign = CALM) is an assumption of this measurement.

| Setting | Lag to ELEVATED mean (min..max) | n early | Lag to HIGH mean (min..max) | n early | Episodes |
|---|---|---|---|---|---|
| transition_t50 | -4.12 (-5..0) | 21 | 2.88 (2..3) | 0 | 24 |
| transition_t125 | -80.12 (-85..-65) | 24 | 2.88 (2..3) | 0 | 24 |
| transition_t200 | -81.62 (-85..-77) | 24 | 3.00 (3..3) | 0 | 24 |
| steady_attack | 0.00 (0..0) | 0 | 0.00 (0..0) | 0 | 24 |

What triggers ELEVATED early (DQN, seed 900 example trace in the JSON): transition_t50: first instantaneous score >= 0.25 at decision 41, replay row 2491, score 0.323, attack-labelled: False; transition_t125: first instantaneous score >= 0.25 at decision 36, replay row 2411, score 0.253, attack-labelled: False; transition_t200: first instantaneous score >= 0.25 at decision 111, replay row 2411, score 0.253, attack-labelled: False. HIGH (score >= 0.75) first appears at replay row 2499 (score 0.788, attack-labelled: True), 3 rows after the splice at B = 2496. The ratchet never lowers a posture, so a transient above 0.25 on benign rows (row 2411, score 0.253, just over the boundary; and the rise on rows 2488-2491 just before the splice) latches ELEVATED for the rest of the episode.

**Traffic served under a floor below the label floor** (decisions where the shown floor `<` `table[(class, label posture)]`; label posture HIGH for attack rows, CALM for benign rows). Counts over all episodes of the setting; share of attack-labelled decisions in brackets. No benign-labelled decision was ever under-protected (0 in every setting).

| Scenario | Setting | Shown floor below label floor: DQN | Rules (range) | Delivered tier below label floor: DQN | Rules (range) |
|---|---|---|---|---|---|
| S1 | transition_t50 | 42 of 5004 (0.84 %) | 14 per 8 episodes (0.84 %) | 30 of 5004 (0.60 %) | 0-5 per 8 episodes (0.00-0.30 %) |
| S1 | transition_t125 | 33 of 3303 (1.00 %) | 11 per 8 episodes (1.00 %) | 30 of 3303 (0.91 %) | 0-5 per 8 episodes (0.00-0.45 %) |
| S1 | transition_t200 | 42 of 1572 (2.67 %) | 14 per 8 episodes (2.67 %) | 27 of 1572 (1.72 %) | 0-6 per 8 episodes (0.00-1.15 %) |
| S1 | steady_attack | 0 of 6000 (0.00 %) | 0 per 8 episodes (0.00 %) | 0 of 6000 (0.00 %) | 0 per 8 episodes (0.00 %) |
| S3 | transition_t50 | 42 of 5004 (0.84 %) | 14 per 8 episodes (0.84 %) | 26 of 5004 (0.52 %) | 0-5 per 8 episodes (0.00-0.30 %) |
| S3 | transition_t125 | 33 of 3303 (1.00 %) | 11 per 8 episodes (1.00 %) | 15 of 3303 (0.45 %) | 0-5 per 8 episodes (0.00-0.45 %) |
| S3 | transition_t200 | 42 of 1572 (2.67 %) | 13-14 per 8 episodes (2.06-2.67 %) | 19 of 1572 (1.21 %) | 0-8 per 8 episodes (0.00-1.27 %) |
| S3 | steady_attack | 0 of 6000 (0.00 %) | 0 per 8 episodes (0.00 %) | 0 of 6000 (0.00 %) | 0 per 8 episodes (0.00 %) |

## 4. Cost (`report` table; mean total reward over 8 eval seeds, ratio to the same policy in `baseline`; ratio above 1 = costlier)

DQN checkpoints were trained under the `report` table (S1/S3 pooled over 3 checkpoints).

**S1**

| Policy | baseline | transition_t50 | transition_t125 | transition_t200 | steady_attack |
|---|---|---|---|---|---|
| Reuse-first | -5,062.76 (x1.000) | -5,187.32 (x1.025) | -5,192.77 (x1.026) | -5,160.61 (x1.019) | -5,200.30 (x1.027) |
| Always-PQC | -16,939.03 (x1.000) | -29,242.87 (x1.726) | -25,013.42 (x1.477) | -20,591.73 (x1.216) | -31,966.37 (x1.887) |
| Static threshold 0.9 | -64,648.45 (x1.000) | -64,648.45 (x1.000) | -64,648.45 (x1.000) | -64,648.45 (x1.000) | -64,712.53 (x1.001) |
| Always-hybrid | -64,776.61 (x1.000) | -64,776.61 (x1.000) | -64,776.61 (x1.000) | -64,776.61 (x1.000) | -64,776.61 (x1.000) |
| Masked DQN | -11,524.57 (x1.000) | -5,981.68 (x0.519) | -7,663.30 (x0.665) | -10,172.50 (x0.883) | -5,215.72 (x0.453) |

**S3**

| Policy | baseline | transition_t50 | transition_t125 | transition_t200 | steady_attack |
|---|---|---|---|---|---|
| Reuse-first | -5,062.76 (x1.000) | -5,187.32 (x1.025) | -5,192.77 (x1.026) | -5,160.61 (x1.019) | -5,200.30 (x1.027) |
| Always-PQC | -16,939.03 (x1.000) | -29,242.87 (x1.726) | -25,013.42 (x1.477) | -20,591.73 (x1.216) | -31,966.37 (x1.887) |
| Static threshold 0.9 | -38,566.87 (x1.000) | -46,876.11 (x1.215) | -42,988.56 (x1.115) | -38,630.95 (x1.002) | -46,876.11 (x1.215) |
| Always-hybrid | -59,346.00 (x1.000) | -61,329.77 (x1.033) | -61,329.77 (x1.033) | -59,349.70 (x1.000) | -61,329.77 (x1.033) |
| Masked DQN | -10,784.76 (x1.000) | -9,527.33 (x0.883) | -9,410.85 (x0.873) | -10,120.93 (x0.938) | -9,343.38 (x0.866) |

Regret events and waiting steps (per-episode mean), where non-zero: S3/baseline/report/Always-hybrid: regret 23.375, waiting 779.375; S3/baseline/mosca/Always-hybrid: regret 23.375, waiting 779.375; S3/transition_t50/report/Static threshold 0.9: regret 1.750, waiting 7.625; S3/transition_t50/report/Always-hybrid: regret 27.625, waiting 877.125; S3/transition_t50/mosca/Always-hybrid: regret 23.375, waiting 779.375; S3/transition_t125/report/Always-hybrid: regret 27.625, waiting 877.125; S3/transition_t125/mosca/Always-hybrid: regret 23.375, waiting 779.375; S3/transition_t200/report/Always-hybrid: regret 23.375, waiting 779.375; S3/transition_t200/mosca/Always-hybrid: regret 23.375, waiting 779.375; S3/steady_attack/report/Static threshold 0.9: regret 1.750, waiting 7.625; S3/steady_attack/report/Always-hybrid: regret 27.625, waiting 877.125; S3/steady_attack/mosca/Always-hybrid: regret 23.375, waiting 779.375. All other cells are 0/0.

### `mosca` vs `report` (ratio of total reward under `mosca` to the same policy under `report`, same setting)

`mosca` differs from `report` only at (S2, HIGH). Visits to (S2, HIGH) by the DQN (24 episodes x 250 decisions): baseline 0, transition_t50 1,152, transition_t125 756, transition_t200 342, steady_attack 1,407 (identical under `report`: the cell is visited, the table only changes its floor from SERVE_HYBRID to SERVE_PQC).

**S1**

| Policy | transition_t50 | transition_t125 | transition_t200 | steady_attack |
|---|---|---|---|---|
| Reuse-first | x0.976 | x0.975 | x0.981 | x0.972 |
| Always-PQC | x0.579 | x0.677 | x0.823 | x0.530 |
| Static threshold 0.9 | x1.000 | x1.000 | x1.000 | x0.999 |
| Always-hybrid | x1.000 | x1.000 | x1.000 | x1.000 |
| Masked DQN | x0.970 | x0.947 | x0.943 | x0.975 |

**S3**

| Policy | transition_t50 | transition_t125 | transition_t200 | steady_attack |
|---|---|---|---|---|
| Reuse-first | x0.976 | x0.975 | x0.981 | x0.972 |
| Always-PQC | x0.579 | x0.677 | x0.823 | x0.530 |
| Static threshold 0.9 | x0.823 | x0.897 | x0.998 | x0.823 |
| Always-hybrid | x0.968 | x0.968 | x1.000 | x0.968 |
| Masked DQN | x0.877 | x0.916 | x0.941 | x0.844 |

## 5. Reuse-first vs masked DQN (DQN cost / Reuse-first cost; >1 = DQN costlier)

| Scenario | Table | baseline | transition_t50 | transition_t125 | transition_t200 | steady_attack |
|---|---|---|---|---|---|---|
| S1 | report | 2.276 | 1.153 | 1.476 | 1.971 | 1.003 |
| S1 | mosca | 2.276 | 1.146 | 1.433 | 1.895 | 1.007 |
| S3 | report | 2.130 | 1.837 | 1.812 | 1.961 | 1.797 |
| S3 | mosca | 2.130 | 1.651 | 1.703 | 1.880 | 1.561 |

The baseline gap (2.28x on S1, 2.13x on S3) does not hold once the threat is real: on S1 it falls to 1.003-1.971x, on S3 to 1.797-1.961x. Reuse-first is still cheaper than the DQN in every setting and table here (every value above is > 1).

## 6. What this shows / does not show

**What this shows**

- The real forecaster does raise the posture on real attack traffic, and fast: HIGH is reached 2.88 decisions on average after the first attack-labelled decision in `transition_t50` (min 2, max 3), 2.88 in t125 and 3.00 in t200; in every episode it was reached. In `steady_attack` it is HIGH from the first decision (warm window already attack rows).
- ELEVATED is reached **before** the first attack-labelled row in 21 of 24 episodes in t50 and in all 24 in t125 and t200 (mean lag -4.1, -80.1, -81.6 decisions): the score crosses 0.25 on benign-labelled rows near the end of the benign span and the ratchet keeps it. So in t125/t200 the episode spends 33.2 % / 33.9 % of decisions at ELEVATED that are not attack traffic by label, with a higher floor than at CALM only for class S1 (SERVE_CLASSICAL -> SERVE_PQC; S0 and S2 are unchanged at ELEVATED and S3 is hybrid at every posture).
- The mask held: `floor_violations` = 0 in all 140 evaluations, against the floor shown to the policy. Against the **label floor** the shown floor was lower on a small number of attack decisions during the detection lag: for the DQN 42 of 5,004 attack decisions in t50 (0.84 %), 33 in t125, 42 in t200; none in `steady_attack`. This is the real-data counterpart of the S5 suppression finding, and it is small here because HIGH arrives about 3 decisions after the first attack row, and because for some of those decisions the delivered tier (for example a reused higher-tier key) was above the shown floor: the DQN's delivered tier was below the label floor on 30 of those 42 decisions in S1 t50 (see the table for the other settings and the rules).
- Costs move with the setting: for the DQN (S1) total reward goes from -11,524.57 (baseline) to -5,981.68 (t50), -5,215.72 (steady attack), i.e. x0.519 and x0.453; Reuse-first stays within x1.000-x1.027; Always-PQC rises up to x1.887 (its floor is hybrid at (S2, HIGH) under `report`).
- (S2, HIGH) is now visited with real traffic, so `mosca` (hybrid -> PQC at that cell) changes costs: Always-PQC x0.530-x0.823, Reuse-first x0.972-x0.981, DQN x0.844-x0.975 (S1 and S3, transition and steady settings).
- S3 and the blackout (ticks 50-199): under `report`, Always-hybrid's regret events rise from 23.375 (baseline) to 27.625 per episode (waiting steps 779.375 -> 877.125) in t50, t125 and steady_attack, and Static threshold 0.9 gets 1.750 regret events (7.625 waiting steps) in t50 and steady_attack; under `mosca` Always-hybrid stays at 23.375 / 779.375. t200 (attack starts as the blackout ends) is unchanged from baseline. Reuse-first, Always-PQC and the DQN have 0 regret events and 0 waiting steps in every setting.

**What this does not show**

- Nothing general about detection: RT-IoT2022 is a single IoT testbed, the benign and attack spans are different parts of one capture spliced at row B, and the 8 offsets per setting differ by one row each, so the 8 episodes are not independent draws.
- The label -> posture mapping (attack = HIGH, benign = CALM) is an assumption of this measurement; the under-protected counts depend on it. The negative ELEVATED lag is measured against attack labels, not against any ground truth about the benign tail rows.
- The early ELEVATED latch is described only as measured (rows, scores); why those benign rows score high was not investigated.
- The DQN is in-distribution for attack traffic (fact (d)), so its good steady-attack numbers say nothing about attack traffic it had not seen; the T6 caveat about checkpoints trained under `report` applies to every `mosca` number.
- Only the first ~250 decisions after a splice are measured; no recovery from an attack (the stream has no attack-to-benign transition) is measured, and the ratchet cannot lower a posture by design.
- No significance test; S1 and S3 share the same replay trajectories (see Section 2), so their coverage and detection rows are essentially one measurement, not two; only the cost columns differ by scenario.
