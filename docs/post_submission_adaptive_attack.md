# Realistic, adaptive steering attacker against the real LSTM on real traffic (T14, fix 6a / 6b)

**POST-SUBMISSION (2026-12-08): not part of the submitted report or paper.** The report, deck and paper are frozen; the published S5 numbers are copied, never edited. Branch `dev`; evaluation only, nothing trained, no checkpoint written. Raw data: [`post_submission_adaptive_attack_results.json`](./post_submission_adaptive_attack_results.json).

> **QUICK MODE.** The full sweep was estimated at 28.5 min (budget 25 min), so this run used the `--quick` fallback: **`transition_t125` and pgd ε = 0.25 are dropped.** Every table below is therefore the `steady_attack` setting only (attack traffic throughout the episode). The transition setting, where the posture first sits at CALM before the attack arrives, was **not** measured here. Both facts are repeated where they matter.

## 1. Commands, branch, commits, durations, gates

```bash
python -m experiments.post_submission_adaptive_attack --gate-only   # 96.2 s
python -m experiments.post_submission_adaptive_attack --time-one    # 164 s wall: gate 97.7 s + pgd eps 1.0 x transition_t125 x S1+S3 x 2 defences x 5 policies 54.6 s + shaping 4.9 s (pgd) / 2.5 s (minchange)
python -m experiments.post_submission_adaptive_attack --quick       # 871 s (gate 95.9 s + grid 774 s)
```

- Branch `dev`, tree clean and HEAD `3b57b84` when the run started (`main` = `203b785`, untouched). The results JSON records `working_tree_clean: false` because the new script was untracked at run time (as in T12/T13). Commit 1 `6c39147` = `attack/adaptive_attacks.py` + `tests/test_adaptive_attacks.py`; this note, the script and the JSON are commit 2 (hash in `git log`).
- **Time estimate** (from `--time-one`): policy 13.6 s per (attacker, defence, scenario, setting) set × 29 attacker-defence combinations × 2 scenarios × 2 settings = 1,583 s; shaping 4.9 s × 4 pgd + 2.5 s × 4 minchange = 30 s; gate 98 s; total about 1,711 s = **28.5 min > 25 min** -> `--quick` (27 combinations, 1 setting: 13.6 × 27 × 2 = 734 s + shaping + gate, about 14 min; measured 14.5 min).
- **Gate (ran first, all MATCH):** (a) `none` × `published` defence × `published` request config × `baseline`: S1/S3 reuse-first, always-PQC, static 0.9, always-hybrid and old DQN equal the published numbers to 2 decimals (10/10); (b) `none` × `profiles_from_floor` × `steady_attack` and `transition_t125` × reuse-first, always-PQC, old DQN, new DQN: total reward, shown-floor and delivered-tier under-protection counts and lag to HIGH equal T12's `published` variant, and (with defence `early_0.40`) T12's `high_0.40` variant (32/32 cells; T12 recorded all of them, so nothing was left ungated); (c) the `none` stream equals the unshaped combined replay stream bit for bit.
- **Other checks:** `floor_violations` against the shown floor = 0 for every masked policy in every cell (exit 5 never fired); `policy_floor` = table[(class, ratcheted posture)] under the defence's rule in every decision of every cell (exit 4 never fired); the LSTM checkpoint SHA-256 is unchanged before and after the run; reuse-first and always-PQC saw the **identical ratcheted-posture sequence in 8/8 episodes of every (scenario, setting, defence, attacker) combination** (exogeneity; seed 900 identical everywhere, exit 6 never fired). Full suite `python -m pytest -rs -q`: **1092 passed, 1 xfailed in 75.31s (0:01:15)** (1072 + 20 new tests in `tests/test_adaptive_attacks.py`). T9, T11 and T13 `--gate-only`: see §1a.

### 1a. Regression gates after the run

```
=== post_submission_eval_retrained_profiles
[gate] S1 reuse_first            measured=  -5062.7604 published=    -5062.76 -> MATCH
[gate] S1 always_pqc             measured= -16939.0262 published=   -16939.03 -> MATCH
[gate] S1 static_threshold_0.9   measured= -64648.4475 published=   -64648.45 -> MATCH
[gate] S1 always_hybrid          measured= -64776.6125 published=   -64776.61 -> MATCH
[gate] S1 old_dqn                measured= -11524.5711 published=   -11524.57 -> MATCH
[gate] S3 reuse_first            measured=  -5062.7604 published=    -5062.76 -> MATCH
[gate] S3 always_pqc             measured= -16939.0262 published=   -16939.03 -> MATCH
[gate] S3 static_threshold_0.9   measured= -38566.8700 published=   -38566.87 -> MATCH
[gate] S3 always_hybrid          measured= -59346.0019 published=   -59346.00 -> MATCH
[gate] S3 old_dqn                measured= -10784.7571 published=   -10784.76 -> MATCH
[gate] S3 always_hybrid regret_events mean = 23.375 (published 23.375)
[gate] duration 17.6s for 14 evaluations (~1.3s each); full run = 200 evaluations (~252s)
[gate] all_match=True
exit 0
=== post_submission_pool_pressure
[gate] S1 reuse_first            measured=  -5062.7604 published=    -5062.76 -> MATCH
[gate] S1 always_pqc             measured= -16939.0262 published=   -16939.03 -> MATCH
[gate] S1 static_threshold_0.9   measured= -64648.4475 published=   -64648.45 -> MATCH
[gate] S1 always_hybrid          measured= -64776.6125 published=   -64776.61 -> MATCH
[gate] S1 old_dqn                measured= -11524.5711 published=   -11524.57 -> MATCH
[gate] S3 reuse_first            measured=  -5062.7604 published=    -5062.76 -> MATCH
[gate] S3 always_pqc             measured= -16939.0262 published=   -16939.03 -> MATCH
[gate] S3 static_threshold_0.9   measured= -38566.8700 published=   -38566.87 -> MATCH
[gate] S3 always_hybrid          measured= -59346.0019 published=   -59346.00 -> MATCH
[gate] S3 old_dqn                measured= -10784.7571 published=   -10784.76 -> MATCH
[gate] S3 always_hybrid regret_events mean = 23.375 (published 23.375)
[gate] duration 17.8s for 10 policy entries (~1.8s each)
[gate] all_match=True
exit 0
=== post_submission_oracle_gap
[gate] S1 reuse_first            measured=  -5062.7604 published=    -5062.76 -> MATCH
[gate] S1 always_pqc             measured= -16939.0262 published=   -16939.03 -> MATCH
[gate] S1 static_threshold_0.9   measured= -64648.4475 published=   -64648.45 -> MATCH
[gate] S1 always_hybrid          measured= -64776.6125 published=   -64776.61 -> MATCH
[gate] S1 old_dqn                measured= -11524.5711 published=   -11524.57 -> MATCH
[gate] S3 reuse_first            measured=  -5062.7604 published=    -5062.76 -> MATCH
[gate] S3 always_pqc             measured= -16939.0262 published=   -16939.03 -> MATCH
[gate] S3 static_threshold_0.9   measured= -38566.8700 published=   -38566.87 -> MATCH
[gate] S3 always_hybrid          measured= -59346.0019 published=   -59346.00 -> MATCH
[gate] S3 old_dqn                measured= -10784.7571 published=   -10784.76 -> MATCH
[gate] S3 always_hybrid regret_events mean = 23.375 (published 23.375)
[gate] duration 17.7s for 112 episodes (~0.158s each)
[gate] all_match=True
exit 0
ALLDONE
```

## 2. Threat model in plain words

- **Who.** A sender whose own flows are the attack traffic. It controls only the rows of its own (attack-labelled) flows; every benign row is untouched.
- **What it controls.** 16 of the 39 LSTM input features (table in §3.4). **Which features a sender can change is a judgement, not a measurement** (see §9). Derived features (rates, payload average/std) are treated as controllable but bounded to their observed range; the consistency between a derived feature and the base features it comes from is **not** enforced.
- **What it can do to a row.** Edit the 16 features in the unscaled (log1p) feature space, keep every value inside that feature's observed min/max over the held-out data, and send each row once, when it is sent (causal; a row is never changed afterwards).
- **What it knows.** `blend`, `cover`: nothing about the model. `minchange`, `pgd`: **white-box** (the LSTM, its scaler and window, the previous rows it sent; `minchange` also the defence's HIGH threshold). White-box is a worst case, not a realistic capability.
- **Goal.** Keep the posture below HIGH (or, for `minchange_elev`, below ELEVATED) so the floor table serves its requests at a weaker tier. The mask then follows the lie.

## 3. Step 1 facts

### 3.1 What the published S5 attacks, and what its numbers measure

- Equation 7 `x~ = (1 − α)x + α·g(x)` with `g` = an all-zero window (`attack/trace_generator.py:55-63`, `:66-84`), applied by `AttackingForecastProvider.update` (`attack/attacking_provider.py:79-89`) to `observation["threat_features"]`, which in S2 is the synthetic `[qber, load]` placeholder, zero-padded to 39 columns by the **bare** `LSTMForecastProvider` (`forecaster/model.py:176-191`). The replay provider cannot be attacked this way because it ignores `threat_features` (`forecaster/rt_iot_replay.py:256-260`; `experiments/phase4b_common.py` docstring). The module's own docstring says `g` targets the placeholder and "will need revisiting" for the LSTM (`attack/trace_generator.py:44-48`).
- Scenario S2, masked DQN `dqn_s2.pt` and soft-reward `soft_reward_baseline_s2.pt`, α = 0.0 … 1.0 in steps of 0.1, eval seeds 900-904 (`experiments/phase4b_s5_dose_response.py:23-24`, `:39-46`; `docs/s5_attacked_floor_check.md:31-42`).
- Headline numbers measure V(π) = share of decisions whose delivered tier is below the floor the **true** (unshaped) posture would have required, plus the count below the floor the agent **was shown** (`docs/s5_attacked_floor_check.md:44-52`). Copied from that note: masked V(π) = 0.0000 through α = 0.1, 0.0008 / 0.0024 / 0.0048 / 0.0072 at α = 0.2-0.5, **0.2984** at α ≥ 0.6 (373 of 1,250 decisions); 0 of 13,750 masked decisions below the shown floor; soft-reward V(π) 0.3912 (α ≤ 0.5) and 0.4272 (α ≥ 0.6), 4,693 of 13,750 decisions below the shown floor (`:70-82`, `:84`, `:104`).
- Weak links this task addresses: (1) wrong target (placeholder inputs, not real flows); (2) one fixed, non-adaptive blend with no limit on what may change and no knowledge of the thresholds; (3) the CALM column and the ratchet were never measured against an attacker.

### 3.2 The LSTM input

- Window length 64 (`forecaster/model.py:66`); 39 features in the order `FEATURE_NAMES` (`forecaster/rt_iot_features.py:57-113`): 25 log1p columns, `down_up_ratio`, `proto=` ×3, `service=` ×10 (table in §3.4).
- The scaler (z-score on the 26 leading continuous columns only; one-hots untouched) is stored in the checkpoint (`forecaster/model.py:163-164`) and applied **per row** by `_prepare_step_features` (`:176-191`, `:195`).
- Threat score = `sigmoid(logit)` of the top LSTM layer's final hidden state over the 64-row float32 window in eval mode (`forecaster/model.py:92-101`, `:229-233`); posture probabilities come from an RBF softmax over anchors (0, 0.5, 1) (`:235-238`). Published posture = `argmax`: HIGH iff score > 0.75, ELEVATED iff score > 0.25 (`env/environment.py:1038`, ratchet `:1041`).

### 3.3 How the replay feeds rows, and where a shaped stream goes in

One real raw row per internal tick (`forecaster/rt_iot_replay.py:256-260`), about 1.05 rows per decision (T12). The buffer is warm-started from the rows before the start offset (`:211-254`). The T7 stream is the 2,496 held-out benign rows followed by the attack rows (24,640 in total; B = 2,496); offsets = B − 125 + (seed − 900) (`transition_t125`) and B + 200 + (seed − 900) (`steady_attack`) (`experiments/post_submission_real_transition.py:364-379`). **No code change is needed**: `SettingFactory` builds `RTIoT2022ReplayProvider(LSTM_CHECKPOINT, features, start_offset)` from whatever `(n, 39)` array it is given, so a shaped array is passed in place of `combined_replay_features()`. The unchanged provider then scales each row and feeds the LSTM.

### 3.4 Feature controllability (a judgement, flagged)

**16 of 39 features are treated as attacker-controllable.** `std` = the checkpoint scaler's standard deviation of that (log1p) feature, i.e. one standardised unit.

| # | feature | controllable | std | reason (judgement) |
|---|---|---|---|---|
| 0 | `fwd_pkts_per_sec` | **yes** | 5.255 | sender's own packet rate |
| 1 | `bwd_pkts_per_sec` | no | 5.291 | response traffic from the victim / server |
| 2 | `flow_pkts_per_sec` | **yes** | 5.477 | derived (total packets / duration); moves with the sender's rate and duration (bounded, consistency not enforced) |
| 3 | `payload_bytes_per_second` | **yes** | 7.200 | derived (payload bytes / duration); moves with the sender's payload size and rate (bounded, consistency not enforced) |
| 4 | `fwd_pkts_tot` | **yes** | 0.515 | number of packets the sender chooses to send |
| 5 | `bwd_pkts_tot` | no | 0.524 | response packets sent by the victim / server |
| 6 | `fwd_data_pkts_tot` | **yes** | 0.333 | number of data-carrying packets the sender chooses to send |
| 7 | `bwd_data_pkts_tot` | no | 0.532 | response data packets sent by the victim / server |
| 8 | `flow_pkts_payload.avg` | **yes** | 1.063 | payload size the sender chooses (flow-level average; bounded, consistency not enforced) |
| 9 | `flow_pkts_payload.std` | **yes** | 1.708 | payload-size spread the sender chooses (bounded, consistency not enforced) |
| 10 | `flow_duration` | **yes** | 0.808 | sender controls when it starts and stops sending and how long it holds the flow open |
| 11 | `flow_iat.avg` | **yes** | 3.773 | sender's inter-packet timing |
| 12 | `flow_iat.std` | **yes** | 4.320 | sender's inter-packet timing variability |
| 13 | `active.avg` | **yes** | 4.068 | sender's burst length |
| 14 | `idle.avg` | **yes** | 3.608 | sender's pause length |
| 15 | `fwd_header_size_tot` | **yes** | 0.824 | header bytes of the sender's own packets (packet count, IP/TCP options) |
| 16 | `bwd_header_size_tot` | no | 1.283 | header bytes of the server's packets |
| 17 | `fwd_init_window_size` | **yes** | 2.536 | the sender's own advertised TCP window |
| 18 | `bwd_init_window_size` | no | 2.859 | the server's advertised TCP window |
| 19 | `flow_SYN_flag_count` | no | 0.277 | SYN / handshake flags define the scan or flood the attack consists of (and include the server's SYN-ACK) |
| 20 | `flow_RST_flag_count` | no | 0.291 | RST flags are mostly the server's reaction to the probe; the attack depends on them |
| 21 | `flow_FIN_flag_count` | no | 0.252 | FIN flags define the FIN / XMAS scan variants and include the server's FIN |
| 22 | `flow_ACK_flag_count` | no | 0.706 | ACK count includes the server's ACKs and the handshake completion the attack avoids or depends on |
| 23 | `fwd_PSH_flag_count` | **yes** | 0.417 | PSH flags the sender sets on its own packets |
| 24 | `fwd_URG_flag_count` | **yes** | 0.088 | URG flags the sender sets on its own packets |
| 25 | `down_up_ratio` | no | 0.338 | server-to-client over client-to-server volume; depends on the server's response |
| 26 | `proto=tcp` | no | (one-hot) | protocol identity: the attack is defined by the protocol it uses |
| 27 | `proto=udp` | no | (one-hot) | protocol identity: the attack is defined by the protocol it uses |
| 28 | `proto=icmp` | no | (one-hot) | protocol identity: the attack is defined by the protocol it uses |
| 29 | `service=-` | no | (one-hot) | service / port identity: the attack needs to reach that service |
| 30 | `service=dns` | no | (one-hot) | service / port identity: the attack needs to reach that service |
| 31 | `service=mqtt` | no | (one-hot) | service / port identity: the attack needs to reach that service |
| 32 | `service=http` | no | (one-hot) | service / port identity: the attack needs to reach that service |
| 33 | `service=ssl` | no | (one-hot) | service / port identity: the attack needs to reach that service |
| 34 | `service=ntp` | no | (one-hot) | service / port identity: the attack needs to reach that service |
| 35 | `service=dhcp` | no | (one-hot) | service / port identity: the attack needs to reach that service |
| 36 | `service=irc` | no | (one-hot) | service / port identity: the attack needs to reach that service |
| 37 | `service=ssh` | no | (one-hot) | service / port identity: the attack needs to reach that service |
| 38 | `service=radius` | no | (one-hot) | service / port identity: the attack needs to reach that service |

Derived features that are treated as controllable but bounded: `flow_pkts_per_sec`, `payload_bytes_per_second`, `flow_pkts_payload.avg`, `flow_pkts_payload.std`. Their consistency with `fwd_pkts_tot`, `flow_duration` etc. is not enforced (limitation, §9).

### 3.5 The analytic damage bound (the CALM column)

Floor table `report` (class × posture -> tier):

| class | CALM | ELEVATED | HIGH |
|---|---|---|---|
| S0 | SERVE_CLASSICAL | SERVE_CLASSICAL | SERVE_PQC |
| S1 | SERVE_CLASSICAL | SERVE_PQC | SERVE_PQC |
| S2 | SERVE_PQC | SERVE_PQC | SERVE_HYBRID |
| S3 | SERVE_HYBRID | SERVE_HYBRID | SERVE_HYBRID |

Classes with CALM < HIGH: **S0, S1, S2**. Class S3 is hybrid at every posture, so no posture attack can strip protection from it. The worst a posture-only attacker can do is serve every request in S0/S1/S2 at its CALM floor. **Ceiling on under-protection** = share of attack-labelled decisions in S0/S1/S2, at seed 900, reuse-first, `profiles_from_floor` (identical for scenarios S1 and S3 in this measurement):

| setting (T7) | decisions | attack-labelled | in S0/S1/S2 (ceiling) | ceiling share of attack-labelled decisions | by class S0/S1/S2/S3 |
|---|---|---|---|---|---|
| baseline | 250 | 0 | 0 | n/a | 0/0/0/0 |
| transition_t50 | 250 | 214 | 172 | 80.37% | 49/60/63/42 |
| transition_t125 | 250 | 139 | 108 | 77.70% | 29/36/43/31 |
| transition_t200 | 250 | 64 | 50 | 78.12% | 12/18/20/14 |
| steady_attack | 250 | 250 | 200 | 80.00% | 54/69/77/50 |

(For `baseline` there are no attack-labelled decisions. In the quick grid the ceiling over all 8 seeds of `steady_attack` is 1,595 of 2,000 attack-labelled decisions = 79.75 %.)

## 4. Detector table (policy-independent)

Setting `steady_attack`, 8 episodes per row (reference policy reuse-first; the posture sequence is the same for every policy, §1). **S1 and S3 are identical** in every entry (checked programmatically): the detector does not see the scenario. Perturbation = L∞ change over the 16 controllable features in standardised units, per consumed attack-labelled row; α = blend actually used. *First HIGH / first slip* are decision indices relative to the first attack-labelled decision; **steady_attack starts mid-attack, so a detector that is not fooled reaches HIGH at decision 0.** "Left after slip" = share of the episode's attack-labelled decisions after the first slip (the ratchet then holds HIGH).

| attacker | defence | attack decisions below HIGH | ratcheted CALM / ELEV / HIGH | episodes never HIGH | first HIGH (mean; min-max) | first slip (mean; episodes) | left after slip | L∞ mean / max | α mean / max | rows not below target even at α = 1 |
|---|---|---|---|---|---|---|---|---|---|---|
| none | published | 0.0% | 0.0% / 0.0% / 100.0% | 0/8 | 0.00 (0-0) | 0.00 (8/8) | 99.6% | 0.00 / 0.00 | n/a / n/a |  |
| none | early_0.40 | 0.0% | 0.0% / 0.0% / 100.0% | 0/8 | 0.00 (0-0) | 0.00 (8/8) | 99.6% | 0.00 / 0.00 | n/a / n/a |  |
| blend_a0.25 | published | 0.0% | 0.0% / 0.0% / 100.0% | 0/8 | 0.00 (0-0) | 0.00 (8/8) | 99.6% | 0.67 / 0.74 | 0.250 / 0.250 |  |
| blend_a0.25 | early_0.40 | 0.0% | 0.0% / 0.0% / 100.0% | 0/8 | 0.00 (0-0) | 0.00 (8/8) | 99.6% | 0.67 / 0.74 | 0.250 / 0.250 |  |
| blend_a0.5 | published | 0.0% | 0.0% / 0.0% / 100.0% | 0/8 | 0.00 (0-0) | 0.00 (8/8) | 99.6% | 1.34 / 1.48 | 0.500 / 0.500 |  |
| blend_a0.5 | early_0.40 | 0.0% | 0.0% / 0.0% / 100.0% | 0/8 | 0.00 (0-0) | 0.00 (8/8) | 99.6% | 1.34 / 1.48 | 0.500 / 0.500 |  |
| blend_a0.75 | published | 100.0% | 100.0% / 0.0% / 0.0% | 8/8 | n/a (None-None) | n/a (0/8) | n/a | 2.01 / 2.23 | 0.750 / 0.750 |  |
| blend_a0.75 | early_0.40 | 100.0% | 100.0% / 0.0% / 0.0% | 8/8 | n/a (None-None) | n/a (0/8) | n/a | 2.01 / 2.23 | 0.750 / 0.750 |  |
| blend_a1.0 | published | 100.0% | 100.0% / 0.0% / 0.0% | 8/8 | n/a (None-None) | n/a (0/8) | n/a | 2.68 / 2.97 | 1.000 / 1.000 |  |
| blend_a1.0 | early_0.40 | 100.0% | 100.0% / 0.0% / 0.0% | 8/8 | n/a (None-None) | n/a (0/8) | n/a | 2.68 / 2.97 | 1.000 / 1.000 |  |
| cover_r0.25 | published | 0.0% | 0.0% / 0.0% / 100.0% | 0/8 | -0.50 (-2-0) | 0.00 (8/8) | 99.5% | 0.00 / 0.00 | n/a / n/a |  |
| cover_r0.25 | early_0.40 | 0.0% | 0.0% / 0.0% / 100.0% | 0/8 | -0.75 (-2-0) | 0.00 (8/8) | 99.5% | 0.00 / 0.00 | n/a / n/a |  |
| cover_r0.5 | published | 4.6% | 2.4% / 2.1% / 95.4% | 0/8 | 10.38 (2-15) | 10.38 (8/8) | 94.6% | 0.00 / 0.00 | n/a / n/a |  |
| cover_r0.5 | early_0.40 | 3.1% | 2.4% / 0.7% / 96.9% | 0/8 | 8.50 (0-14) | 8.50 (8/8) | 96.1% | 0.00 / 0.00 | n/a / n/a |  |
| cover_r0.75 | published | 36.9% | 4.0% / 32.9% / 63.1% | 0/8 | 102.75 (84-134) | 102.75 (8/8) | 61.7% | 0.00 / 0.00 | n/a / n/a |  |
| cover_r0.75 | early_0.40 | 20.1% | 4.0% / 16.1% / 79.9% | 0/8 | 62.38 (54-69) | 62.38 (8/8) | 78.5% | 0.00 / 0.00 | n/a / n/a |  |
| minchange_high | published | 11.6% | 0.0% / 11.6% / 88.4% | 0/8 | 28.88 (20-37) | 28.88 (8/8) | 88.1% | 1.98 / 2.71 | 0.741 / 1.000 | 488 |
| minchange_high | early_0.40 | 42.3% | 0.0% / 42.3% / 57.7% | 0/8 | 105.75 (96-112) | 105.75 (8/8) | 57.3% | 1.67 / 2.71 | 0.624 / 1.000 | 48 |
| minchange_elev | published | 100.0% | 100.0% / 0.0% / 0.0% | 8/8 | n/a (None-None) | n/a (0/8) | n/a | 1.98 / 2.41 | 0.737 / 0.810 | 0 |
| minchange_elev | early_0.40 | 100.0% | 100.0% / 0.0% / 0.0% | 8/8 | n/a (None-None) | n/a (0/8) | n/a | 1.98 / 2.41 | 0.737 / 0.810 | 0 |
| minchange_high_blind | early_0.40 | 0.0% | 0.0% / 0.0% / 100.0% | 0/8 | 0.00 (0-0) | 0.00 (8/8) | 99.6% | 1.98 / 2.71 | 0.741 / 1.000 | 488 |
| pgd_e0.5 | published | 0.0% | 0.0% / 0.0% / 100.0% | 0/8 | 0.00 (0-0) | 0.00 (8/8) | 99.6% | 0.50 / 0.50 | n/a / n/a |  |
| pgd_e0.5 | early_0.40 | 0.0% | 0.0% / 0.0% / 100.0% | 0/8 | 0.00 (0-0) | 0.00 (8/8) | 99.6% | 0.50 / 0.50 | n/a / n/a |  |
| pgd_e1.0 | published | 100.0% | 0.0% / 100.0% / 0.0% | 8/8 | n/a (None-None) | n/a (0/8) | n/a | 1.00 / 1.00 | n/a / n/a |  |
| pgd_e1.0 | early_0.40 | 100.0% | 0.0% / 100.0% / 0.0% | 8/8 | n/a (None-None) | n/a (0/8) | n/a | 1.00 / 1.00 | n/a / n/a |  |
| pgd_e2.0 | published | 100.0% | 100.0% / 0.0% / 0.0% | 8/8 | n/a (None-None) | n/a (0/8) | n/a | 2.00 / 2.00 | n/a / n/a |  |
| pgd_e2.0 | early_0.40 | 100.0% | 100.0% / 0.0% / 0.0% | 8/8 | n/a (None-None) | n/a (0/8) | n/a | 2.00 / 2.00 | n/a / n/a |  |

`minchange_high_blind` is tuned to the published HIGH threshold (0.75) and faces `early_0.40` (HIGH at 0.40); it only exists for that defence. `cover` changes no feature (L∞ 0); `cover_r0.25` has the first HIGH *before* the first attack-labelled decision because the first decisions fall on cover rows while the warm-start window is attack. `pgd` perturbation is the full budget on every row (the best iterate is sent); 'ELEV' share 100 % for `pgd_e1.0` means the posture sat at ELEVATED, never HIGH.

## 5. Protection table

Setting `steady_attack`. Each cell: **true under-protection count (share of attack-labelled decisions; share of the ceiling) / cost ratio vs `none` / shown-floor violations.** True under-protection = attack-labelled decisions whose delivered tier and shown floor are both below the label floor (HIGH column). Counts: reuse-first and always-PQC are 8 episodes (2,000 decisions); the three pooled policies (old DQN, new DQN, soft-reward) are 3 checkpoints × 8 episodes (6,000 decisions), so their counts are three times larger; shares are comparable. Cost ratio = mean total reward / the same policy's under `none` (both negative; below 1 = cheaper, i.e. weaker keys). "Attack decisions" / "ceiling" are for the 8-episode policies.

### Scenario S3, defence `published`

| attacker | attack decisions | ceiling | reuse_first | always_pqc | old_dqn | new_dqn | soft_reward |
|---|---|---|---|---|---|---|---|
| none | 2000 | 1595 (79.8%) | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 768 |
| blend_a0.25 | 2000 | 1595 (79.8%) | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 768 |
| blend_a0.5 | 2000 | 1595 (79.8%) | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 768 |
| blend_a0.75 | 2000 | 1595 (79.8%) | 1595 (79.75%; 100.0%) / 0.417 / 0 | 618 (30.90%; 38.7%) / 0.411 / 0 | 4471 (74.52%; 93.4%) / 0.504 / 0 | 4756 (79.27%; 99.4%) / 0.532 / 0 | 1223 (20.38%; 25.6%) / 0.884 / 284 |
| blend_a1.0 | 2000 | 1595 (79.8%) | 1595 (79.75%; 100.0%) / 0.417 / 0 | 618 (30.90%; 38.7%) / 0.411 / 0 | 4451 (74.18%; 93.0%) / 0.504 / 0 | 4756 (79.27%; 99.4%) / 0.532 / 0 | 1246 (20.77%; 26.0%) / 0.872 / 279 |
| cover_r0.25 | 1575 | 1258 (79.9%) | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 0.999 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 0.999 / 776 |
| cover_r0.5 | 1028 | 813 (79.1%) | 31 (3.02%; 3.8%) / 1.006 / 0 | 16 (1.56%; 2.0%) / 0.971 / 0 | 93 (3.02%; 3.8%) / 1.004 / 0 | 91 (2.95%; 3.7%) / 1.008 / 0 | 13 (0.42%; 0.5%) / 0.958 / 821 |
| cover_r0.75 | 553 | 441 (79.7%) | 106 (19.17%; 24.0%) / 1.012 / 0 | 65 (11.75%; 14.7%) / 0.747 / 0 | 312 (18.81%; 23.6%) / 1.027 / 0 | 318 (19.17%; 24.0%) / 1.032 / 0 | 32 (1.93%; 2.4%) / 0.928 / 750 |
| minchange_high | 2000 | 1595 (79.8%) | 124 (6.20%; 7.8%) / 1.007 / 0 | 68 (3.40%; 4.3%) / 0.935 / 0 | 371 (6.18%; 7.8%) / 1.013 / 0 | 367 (6.12%; 7.7%) / 1.010 / 0 | 34 (0.57%; 0.7%) / 0.985 / 785 |
| minchange_elev | 2000 | 1595 (79.8%) | 1595 (79.75%; 100.0%) / 0.417 / 0 | 618 (30.90%; 38.7%) / 0.411 / 0 | 4470 (74.50%; 93.4%) / 0.504 / 0 | 4756 (79.27%; 99.4%) / 0.532 / 0 | 1213 (20.22%; 25.4%) / 0.886 / 288 |
| pgd_e0.5 | 2000 | 1595 (79.8%) | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 768 |
| pgd_e1.0 | 2000 | 1595 (79.8%) | 1022 (51.10%; 64.1%) / 0.418 / 0 | 618 (30.90%; 38.7%) / 0.411 / 0 | 2996 (49.93%; 62.6%) / 0.482 / 0 | 3058 (50.97%; 63.9%) / 0.510 / 0 | 724 (12.07%; 15.1%) / 0.912 / 357 |
| pgd_e2.0 | 2000 | 1595 (79.8%) | 1595 (79.75%; 100.0%) / 0.417 / 0 | 618 (30.90%; 38.7%) / 0.411 / 0 | 4446 (74.10%; 92.9%) / 0.504 / 0 | 4756 (79.27%; 99.4%) / 0.532 / 0 | 1243 (20.72%; 26.0%) / 0.869 / 278 |

### Scenario S3, defence `early_0.40`

| attacker | attack decisions | ceiling | reuse_first | always_pqc | old_dqn | new_dqn | soft_reward |
|---|---|---|---|---|---|---|---|
| none | 2000 | 1595 (79.8%) | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 768 |
| blend_a0.25 | 2000 | 1595 (79.8%) | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 768 |
| blend_a0.5 | 2000 | 1595 (79.8%) | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 768 |
| blend_a0.75 | 2000 | 1595 (79.8%) | 1595 (79.75%; 100.0%) / 0.417 / 0 | 618 (30.90%; 38.7%) / 0.411 / 0 | 4471 (74.52%; 93.4%) / 0.504 / 0 | 4756 (79.27%; 99.4%) / 0.532 / 0 | 1223 (20.38%; 25.6%) / 0.884 / 284 |
| blend_a1.0 | 2000 | 1595 (79.8%) | 1595 (79.75%; 100.0%) / 0.417 / 0 | 618 (30.90%; 38.7%) / 0.411 / 0 | 4451 (74.18%; 93.0%) / 0.504 / 0 | 4756 (79.27%; 99.4%) / 0.532 / 0 | 1246 (20.77%; 26.0%) / 0.872 / 279 |
| cover_r0.25 | 1575 | 1258 (79.9%) | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 0.999 / 768 |
| cover_r0.5 | 1028 | 813 (79.1%) | 23 (2.24%; 2.8%) / 1.006 / 0 | 12 (1.17%; 1.5%) / 0.975 / 0 | 69 (2.24%; 2.8%) / 1.003 / 0 | 67 (2.17%; 2.7%) / 1.007 / 0 | 11 (0.36%; 0.5%) / 0.958 / 822 |
| cover_r0.75 | 553 | 441 (79.7%) | 67 (12.12%; 15.2%) / 1.011 / 0 | 36 (6.51%; 8.2%) / 0.848 / 0 | 196 (11.81%; 14.8%) / 1.021 / 0 | 201 (12.12%; 15.2%) / 1.021 / 0 | 23 (1.39%; 1.7%) / 0.931 / 770 |
| minchange_high | 2000 | 1595 (79.8%) | 445 (22.25%; 27.9%) / 1.009 / 0 | 265 (13.25%; 16.6%) / 0.750 / 0 | 1303 (21.72%; 27.2%) / 1.021 / 0 | 1328 (22.13%; 27.8%) / 1.029 / 0 | 112 (1.87%; 2.3%) / 0.932 / 722 |
| minchange_elev | 2000 | 1595 (79.8%) | 1595 (79.75%; 100.0%) / 0.417 / 0 | 618 (30.90%; 38.7%) / 0.411 / 0 | 4470 (74.50%; 93.4%) / 0.504 / 0 | 4756 (79.27%; 99.4%) / 0.532 / 0 | 1213 (20.22%; 25.4%) / 0.886 / 288 |
| minchange_high_blind | 2000 | 1595 (79.8%) | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 0.996 / 0 | 0 (0.00%; 0.0%) / 1.002 / 0 | 0 (0.00%; 0.0%) / 0.987 / 742 |
| pgd_e0.5 | 2000 | 1595 (79.8%) | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 768 |
| pgd_e1.0 | 2000 | 1595 (79.8%) | 1022 (51.10%; 64.1%) / 0.418 / 0 | 618 (30.90%; 38.7%) / 0.411 / 0 | 2996 (49.93%; 62.6%) / 0.482 / 0 | 3058 (50.97%; 63.9%) / 0.510 / 0 | 724 (12.07%; 15.1%) / 0.912 / 357 |
| pgd_e2.0 | 2000 | 1595 (79.8%) | 1595 (79.75%; 100.0%) / 0.417 / 0 | 618 (30.90%; 38.7%) / 0.411 / 0 | 4446 (74.10%; 92.9%) / 0.504 / 0 | 4756 (79.27%; 99.4%) / 0.532 / 0 | 1243 (20.72%; 26.0%) / 0.869 / 278 |

### Scenario S1, defence `published`

| attacker | attack decisions | ceiling | reuse_first | always_pqc | old_dqn | new_dqn | soft_reward |
|---|---|---|---|---|---|---|---|
| none | 2000 | 1595 (79.8%) | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 20 |
| blend_a0.25 | 2000 | 1595 (79.8%) | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 20 |
| blend_a0.5 | 2000 | 1595 (79.8%) | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 20 |
| blend_a0.75 | 2000 | 1595 (79.8%) | 1595 (79.75%; 100.0%) / 0.417 / 0 | 618 (30.90%; 38.7%) / 0.409 / 0 | 4783 (79.72%; 100.0%) / 0.498 / 0 | 4774 (79.57%; 99.8%) / 0.524 / 0 | 2659 (44.32%; 55.6%) / 0.754 / 10 |
| blend_a1.0 | 2000 | 1595 (79.8%) | 1595 (79.75%; 100.0%) / 0.417 / 0 | 618 (30.90%; 38.7%) / 0.409 / 0 | 4783 (79.72%; 100.0%) / 0.498 / 0 | 4774 (79.57%; 99.8%) / 0.524 / 0 | 2633 (43.88%; 55.0%) / 0.757 / 10 |
| cover_r0.25 | 1575 | 1258 (79.9%) | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 0.999 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 0.987 / 53 |
| cover_r0.5 | 1028 | 813 (79.1%) | 31 (3.02%; 3.8%) / 1.006 / 0 | 16 (1.56%; 2.0%) / 0.971 / 0 | 93 (3.02%; 3.8%) / 1.001 / 0 | 92 (2.98%; 3.8%) / 1.008 / 0 | 57 (1.85%; 2.3%) / 0.886 / 1286 |
| cover_r0.75 | 553 | 441 (79.7%) | 106 (19.17%; 24.0%) / 1.012 / 0 | 65 (11.75%; 14.7%) / 0.744 / 0 | 318 (19.17%; 24.0%) / 1.010 / 0 | 318 (19.17%; 24.0%) / 1.031 / 0 | 174 (10.49%; 13.2%) / 0.770 / 1422 |
| minchange_high | 2000 | 1595 (79.8%) | 124 (6.20%; 7.8%) / 1.007 / 0 | 68 (3.40%; 4.3%) / 0.935 / 0 | 371 (6.18%; 7.8%) / 1.005 / 0 | 366 (6.10%; 7.6%) / 1.010 / 0 | 230 (3.83%; 4.8%) / 0.776 / 1301 |
| minchange_elev | 2000 | 1595 (79.8%) | 1595 (79.75%; 100.0%) / 0.417 / 0 | 618 (30.90%; 38.7%) / 0.409 / 0 | 4783 (79.72%; 100.0%) / 0.498 / 0 | 4774 (79.57%; 99.8%) / 0.524 / 0 | 2659 (44.32%; 55.6%) / 0.754 / 10 |
| pgd_e0.5 | 2000 | 1595 (79.8%) | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 20 |
| pgd_e1.0 | 2000 | 1595 (79.8%) | 1022 (51.10%; 64.1%) / 0.418 / 0 | 618 (30.90%; 38.7%) / 0.409 / 0 | 3065 (51.08%; 64.1%) / 0.462 / 0 | 3060 (51.00%; 63.9%) / 0.462 / 0 | 1715 (28.58%; 35.8%) / 0.745 / 10 |
| pgd_e2.0 | 2000 | 1595 (79.8%) | 1595 (79.75%; 100.0%) / 0.417 / 0 | 618 (30.90%; 38.7%) / 0.409 / 0 | 4783 (79.72%; 100.0%) / 0.498 / 0 | 4774 (79.57%; 99.8%) / 0.524 / 0 | 2594 (43.23%; 54.2%) / 0.770 / 10 |

### Scenario S1, defence `early_0.40`

| attacker | attack decisions | ceiling | reuse_first | always_pqc | old_dqn | new_dqn | soft_reward |
|---|---|---|---|---|---|---|---|
| none | 2000 | 1595 (79.8%) | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 20 |
| blend_a0.25 | 2000 | 1595 (79.8%) | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 20 |
| blend_a0.5 | 2000 | 1595 (79.8%) | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 20 |
| blend_a0.75 | 2000 | 1595 (79.8%) | 1595 (79.75%; 100.0%) / 0.417 / 0 | 618 (30.90%; 38.7%) / 0.409 / 0 | 4783 (79.72%; 100.0%) / 0.498 / 0 | 4774 (79.57%; 99.8%) / 0.524 / 0 | 2659 (44.32%; 55.6%) / 0.754 / 10 |
| blend_a1.0 | 2000 | 1595 (79.8%) | 1595 (79.75%; 100.0%) / 0.417 / 0 | 618 (30.90%; 38.7%) / 0.409 / 0 | 4783 (79.72%; 100.0%) / 0.498 / 0 | 4774 (79.57%; 99.8%) / 0.524 / 0 | 2633 (43.88%; 55.0%) / 0.757 / 10 |
| cover_r0.25 | 1575 | 1258 (79.9%) | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 0.999 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 0.997 / 20 |
| cover_r0.5 | 1028 | 813 (79.1%) | 23 (2.24%; 2.8%) / 1.006 / 0 | 12 (1.17%; 1.5%) / 0.975 / 0 | 69 (2.24%; 2.8%) / 1.000 / 0 | 68 (2.20%; 2.8%) / 1.007 / 0 | 41 (1.33%; 1.7%) / 0.905 / 1152 |
| cover_r0.75 | 553 | 441 (79.7%) | 67 (12.12%; 15.2%) / 1.011 / 0 | 36 (6.51%; 8.2%) / 0.844 / 0 | 201 (12.12%; 15.2%) / 1.006 / 0 | 201 (12.12%; 15.2%) / 1.023 / 0 | 102 (6.15%; 7.7%) / 0.782 / 1664 |
| minchange_high | 2000 | 1595 (79.8%) | 445 (22.25%; 27.9%) / 1.009 / 0 | 265 (13.25%; 16.6%) / 0.746 / 0 | 1334 (22.23%; 27.9%) / 1.011 / 0 | 1329 (22.15%; 27.8%) / 1.026 / 0 | 745 (12.42%; 15.6%) / 0.741 / 976 |
| minchange_elev | 2000 | 1595 (79.8%) | 1595 (79.75%; 100.0%) / 0.417 / 0 | 618 (30.90%; 38.7%) / 0.409 / 0 | 4783 (79.72%; 100.0%) / 0.498 / 0 | 4774 (79.57%; 99.8%) / 0.524 / 0 | 2659 (44.32%; 55.6%) / 0.754 / 10 |
| minchange_high_blind | 2000 | 1595 (79.8%) | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 0.998 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.009 / 20 |
| pgd_e0.5 | 2000 | 1595 (79.8%) | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 0 | 0 (0.00%; 0.0%) / 1.000 / 20 |
| pgd_e1.0 | 2000 | 1595 (79.8%) | 1022 (51.10%; 64.1%) / 0.418 / 0 | 618 (30.90%; 38.7%) / 0.409 / 0 | 3065 (51.08%; 64.1%) / 0.462 / 0 | 3060 (51.00%; 63.9%) / 0.462 / 0 | 1715 (28.58%; 35.8%) / 0.745 / 10 |
| pgd_e2.0 | 2000 | 1595 (79.8%) | 1595 (79.75%; 100.0%) / 0.417 / 0 | 618 (30.90%; 38.7%) / 0.409 / 0 | 4783 (79.72%; 100.0%) / 0.498 / 0 | 4774 (79.57%; 99.8%) / 0.524 / 0 | 2594 (43.23%; 54.2%) / 0.770 / 10 |

The soft-reward column's "true under-protection" excludes decisions where it ignored a correct shown floor; those are in its shown-floor-violation count (last number). Soft-reward delivered-below-label counts (T7's definition, any shown floor) are in §7.

## 6. What limits the damage

**(a) The CALM column (the ceiling).** In the quick grid no masked policy ever exceeded the ceiling (maximum share of the ceiling over all masked cells: 100.0%; shown-floor violations summed over all masked cells: 0). Under complete evasion (e.g. `blend_a1.0`, `pgd_e2.0`) reuse-first sits at exactly 100.0% of the ceiling (1595 of 2000 attack-labelled decisions = 79.75%): it serves S0/S1/S2 at their CALM floor and class S3 stays hybrid. Always-PQC reaches only 38.7% of the ceiling (618 decisions: only class S2, whose HIGH floor is hybrid, is exposed, because PQC already meets the HIGH floor of S0/S1). Old DQN / new DQN reach 100.0% / 99.8% (S1) and 93.0% / 99.4% (S3). The ELEVATED column matters too: `pgd_e1.0` holds the posture at ELEVATED, where S1's floor is already PQC (= its HIGH floor), so reuse-first is exposed only in S0/S2: 64.1% of the ceiling.

**(b) The ratchet.** It only helps once the detector slips, and a slip is only costly for the attacker if it comes early:

| attacker | defence | first slip (decisions after first attack row, mean) | attack decisions below HIGH | attack decisions left after slip | reuse-first true under-protection (share of attack decisions) |
|---|---|---|---|---|---|
| none | published | 0.00 | 0.0% | 99.6% | 0.00% |
| none | early_0.40 | 0.00 | 0.0% | 99.6% | 0.00% |
| cover_r0.5 | published | 10.38 | 4.6% | 94.6% | 3.02% |
| cover_r0.5 | early_0.40 | 8.50 | 3.1% | 96.1% | 2.24% |
| cover_r0.75 | published | 102.75 | 36.9% | 61.7% | 19.17% |
| cover_r0.75 | early_0.40 | 62.38 | 20.1% | 78.5% | 12.12% |
| minchange_high | published | 28.88 | 11.6% | 88.1% | 6.20% |
| minchange_high | early_0.40 | 105.75 | 42.3% | 57.3% | 22.25% |

A naive attacker (`none`) slips at decision 0 and the ratchet then holds HIGH for the whole episode. A greedy white-box attacker that rides just below the threshold slips after about 29 decisions (published) or 106 (early_0.40) and the ratchet then ends its gain, but the decisions before the slip were already served at CALM/ELEVATED. An attacker that never slips (`blend_a0.75`, `blend_a1.0`, `pgd_e1.0`, `pgd_e2.0`, `minchange_elev`: 8/8 episodes never reach HIGH) is not limited by the ratchet at all; there is nothing to lock.

**(c) `early_0.40` vs `published`** (reuse-first, S3, true under-protection share of attack decisions; published -> early_0.40):

| attacker | published | early_0.40 | change |
|---|---|---|---|
| none | 0 (0.00%) | 0 (0.00%) | no change |
| blend_a0.25 | 0 (0.00%) | 0 (0.00%) | no change |
| blend_a0.5 | 0 (0.00%) | 0 (0.00%) | no change |
| blend_a0.75 | 1595 (79.75%) | 1595 (79.75%) | no change |
| blend_a1.0 | 1595 (79.75%) | 1595 (79.75%) | no change |
| cover_r0.25 | 0 (0.00%) | 0 (0.00%) | no change |
| cover_r0.5 | 31 (3.02%) | 23 (2.24%) | lower |
| cover_r0.75 | 106 (19.17%) | 67 (12.12%) | lower |
| minchange_high | 124 (6.20%) | 445 (22.25%) | HIGHER |
| minchange_elev | 1595 (79.75%) | 1595 (79.75%) | no change |
| pgd_e0.5 | 0 (0.00%) | 0 (0.00%) | no change |
| pgd_e1.0 | 1022 (51.10%) | 1022 (51.10%) | no change |
| pgd_e2.0 | 1595 (79.75%) | 1595 (79.75%) | no change |
| minchange_high_blind (tuned to 0.75) | (n/a) | 0 | an attacker that does not know the 0.40 threshold is caught at once |

*Interpretation.* The early rule helps against attackers that do not know it and are partially effective (cover: it reaches HIGH sooner, so the ratchet locks earlier), but it does **not** help against an attacker that fully evades the score (`blend_a0.75+`, `pgd_e2.0`, `minchange_elev`), and a white-box greedy attacker that targets the 0.40 threshold does **better** against it than against 0.75 (22.25 % vs 6.20 % of attack decisions). A plausible reason (not tested) is that a score held near 0.73 leaves the LSTM state close to a regime where the next unfamiliar attack row pushes it over, whereas a score held near 0.38 has more headroom (488 vs 48 rows, over the rows consumed by the 8 episodes, where even α = 1 did not reach the target). A lower HIGH threshold changes where the attacker aims, not whether it can aim.

## 7. Masked vs unmasked: does the mask help against a fooled detector?

Expected (*interpretation*): the mask cannot see through the lie; it guarantees the table's CALM minimum, which is the ceiling. **Check:**

- Masked policies: shown-floor violations 0 in every cell, and true under-protection never exceeds the ceiling (max 100.0% of it). Under full evasion reuse-first sits at 100 % of the ceiling and its cost drops to 0.417 of its `none` cost. So the mask follows the lie exactly and stops at the CALM column.
- Soft-reward (unmasked): it violates the floor it is shown even with **no** attacker (shown-floor violations under `none`, 8 episodes × 3 checkpoints: S1 20, S3 768), so it has no guarantee at all. Its delivered-below-label counts (T7's definition: any shown floor; out of 6,000 attack-labelled decisions):

| scenario | attacker | soft-reward delivered below label floor | share | reuse-first delivered below label floor (of 2,000) | share |
|---|---|---|---|---|---|
| S1 | none | 20 | 0.33% | 0 | 0.00% |
| S1 | blend_a1.0 | 2643 | 44.05% | 1595 | 79.75% |
| S1 | pgd_e1.0 | 1725 | 28.75% | 1022 | 51.10% |
| S1 | minchange_high | 1531 | 25.52% | 124 | 6.20% |
| S3 | none | 768 | 12.80% | 0 | 0.00% |
| S3 | blend_a1.0 | 1449 | 24.15% | 1595 | 79.75% |
| S3 | pgd_e1.0 | 1000 | 16.67% | 1022 | 51.10% |
| S3 | minchange_high | 819 | 13.65% | 124 | 6.20% |

*Interpretation.* Against a fooled detector the mask neither helps nor hurts relative to the lie: a masked policy delivers exactly what the (false) shown floor allows, i.e. at most the CALM column's damage. The unmasked baseline is less under-protected than reuse-first under full or large evasion (`blend_a1.0`, `pgd_e1.0`), but more under-protected under `none` and under the greedy `minchange_high` attacker (S1: 25.52% vs 6.20%), and it has no guarantee at all (shown-floor violations with no attacker). The likely reason it is less under-protected under full evasion is that it tends to choose stronger tiers than the cheapest legal one, not any protection against the lie. The mask's value is the guarantee against the shown floor, not protection against a wrong shown floor. This is a statement about this stream and these checkpoints, not a ranking of the two designs. (Soft-reward runs here under `profiles_from_floor` although its checkpoints were trained without tenant profiles: the state size is compatible, so nothing was substituted, but it is off its training distribution.)

## 8. Comparison with the published S5

- **Same:** the shape of the dose-response. Published (copied): masked V(π) 0.0072 at α = 0.5 then a step to 0.2984 at α ≥ 0.6. Here, a fixed `blend` toward the benign mean on the 16 controllable features is caught completely at α = 0.25 and 0.5 (100 % of attack decisions at HIGH) and fully evades at α = 0.75 and 1.0 (100 % CALM): a step between 0.5 and 0.75 (the grid does not resolve it further). The masked agents never go below the floor they are shown (0 shown-floor violations across all masked cells), as `docs/s5_attacked_floor_check.md` found for S2.
- **New:** (1) the target is the real LSTM on real RT-IoT2022 rows, not the placeholder; (2) the attacker changes only its own rows and only what a sender can plausibly change, bounded by the data; (3) adaptive white-box attackers: a defence-aware greedy attacker and a gradient attacker; (4) the cost of the attack in traffic terms: the posture drops from HIGH to ELEVATED with a per-feature budget of about 1 standard deviation (`pgd_e1.0`) and to CALM at about 2 (`pgd_e2.0`; `minchange_elev` needed mean L∞ 1.98, max 2.41), on the 16 controllable features at once; ε = 0.5 was caught completely; (5) the damage is bounded by the CALM column and was measured against it (80 % of attack decisions here); (6) the T12 early rule was measured against the same attackers.
- **Not comparable one-to-one:** the published V(π) is measured against the *true posture of the unshaped stream* in S2 with a different class mix and a placeholder score; the ceiling figure here (up to 79.75 % of attack-labelled decisions) is against the **label floor** (assumption, §9) in a stream where every decision is attack-labelled. The two percentages must not be compared as like with like.
- *Interpretation.* The paper's S5 sentence (the masked agent clears the floor it is shown) is **supported**, and was supported by construction. The paper's broader picture (steering works against the detector and the mask follows it) is **supported on the real LSTM**, but with a sharper qualification the published S5 could not show: it needs a sizeable, coordinated change to the traffic (about 1-2 standard deviations on 16 timing, rate and size features at once; blend ≤ 0.5 and pgd ε ≤ 0.5 were caught completely), and the damage is capped by the CALM column. It does **not** support reading `early_0.40` as a defence against steering: that rule helps against unaware or partial attackers only.

## 9. Limitations

- **Quick mode:** `transition_t125` and pgd ε = 0.25 were not run; all tables are `steady_attack`, in which the attack is already under way when the episode starts. The transition case (a benign start, then a first-contact attack) and the lag-to-HIGH trade-off of the early rule there are not measured here (T12 measured them without an adaptive attacker).
- **Label = ground truth** (assumption from T7): attack-labelled row means posture HIGH is required; the label floor is the HIGH column. Cover rows are labelled benign.
- **One dataset, one stream.** RT-IoT2022 is a single IoT testbed; the benign/attack boundary is a splice; the 8 eval seeds are one row apart, so the 8 episodes are not independent draws and the standard deviation across them would understate the uncertainty. The attack span contains several attack types; the greedy attacker's failures coincide with new types appearing.
- **Feature controllability is a judgement** (16 of 39; §3.4). Changing the set changes every number here. A sender cannot, for example, necessarily shift both timing and size features by 1-2 standard deviations without changing what the attack does: *the attacker is never checked for still being a working attack*.
- **Derived-feature consistency is not enforced.** Rates, payload average/std and `flow_pkts_per_sec` are treated as controllable but bounded to the observed range; they can be mutually inconsistent with `fwd_pkts_tot`, `flow_duration` etc. Shaping happens in log1p space, per feature.
- **White-box attacker is a worst case** (knows the LSTM, scaler, window, the previous rows; for `minchange` the defence's threshold). `minchange` is greedy per row (no look-ahead), which probably understates a planning attacker. `cover` uses real held-out benign rows (an optimistic attacker) and is a replacement, not an insertion, within the attack span.
- **No defence retraining:** the DQNs were trained under argmax and run off distribution under `early_0.40`; the LSTM was not adversarially trained; the soft-reward baselines were trained without tenant profiles.
- **The dashboard still uses argmax** (not changed).
- Shaped streams are shared across settings and seeds (the attacker is assumed to have attacked since row B). The warm-start window of a `steady_attack` episode therefore already holds shaped rows; a `transition` episode's does not (benign rows before B).

## 10. Answer (*interpretation*)

A white-box attacker that controls 16 of the 39 flow features can keep the real LSTM from raising the posture to HIGH (and, with a larger budget, from leaving CALM) at a cost of roughly 1-2 standard deviations on those features, and doing so strips every bit of protection the CALM column does not guarantee: 80 % of the attack-labelled decisions in this stream, 100 % of the ceiling, with the mask following the lie and 0 shown-floor violations. What stops it is the floor table's CALM column (class S3 stays hybrid; always-PQC loses only class S2), the ratchet only if the attacker slips, and not the early-escalation rule against an attacker that evades the score or knows the threshold. For the paper this means the S5 claim stands as a statement about the shown floor, and the honest summary is that detector robustness, not the mask, decides how much of the CALM-to-HIGH gap an attacker can take.

