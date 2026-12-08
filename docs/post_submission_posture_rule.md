**Post-submission result (8 December 2026). Not in the submitted report or paper; the report's numbers are unchanged.**

POST-SUBMISSION (2026-12-08): not part of the submitted report or paper

# Closing the attack-detection gap with an optional posture rule (fix 6c)

All numbers below are **post-submission (8 Dec 2026)**, copied from `docs/post_submission_posture_rule_results.json` (evaluation only; no training, no checkpoint written). Anything marked *interpretation* is my reading, not a measurement.

## 1. Commands, branch, commits, durations, gate

- Branch `dev` (start `d5c70a5`, clean tree); `main` untouched at `203b785`; nothing pushed.
- Commits: `4bfb71b` (feature: `env/masking.py`, `env/environment.py`, `experiments/harness.py`, `configs/default.yaml` comment, `tests/test_posture_rule.py`) and a second commit with the script, this note, the results JSON and the two log files. The results JSON records HEAD `4bfb71b` and `working_tree_clean: false` (only the new, then-uncommitted script was untracked).
- Commands: `python -m experiments.post_submission_posture_rule --gate-only` (202.0 s), `--time-one` (gate 201.9 s, then 23.6 s for `high_0.50` x `transition_t125` x S1+S3 x 6 policies), then the full run `python -m experiments.post_submission_posture_rule` (**947.5 s**, 470 cells, exit 0, of which the gate is 204.1 s).
- Time estimate vs actual: 23.6 s x 7 variants x 5 settings = 825 s (13.7 min), under the 15-minute limit, so the full sweep ran (not `--quick`, all 5 settings). The estimate left out re-running the gate inside the full run; the total was 15.8 min.
- **Gate (all MATCH):** (a) `published` variant x `published` request config x `baseline`: the four rules and the old DQN reproduce the published S1/S3 numbers to 2 decimals (e.g. S1 reuse-first -5,062.76, old DQN -11,524.57; S3 old DQN -10,784.76), S3 always-hybrid regret events 23.375; (b) `published` x `published` x the four T7 non-baseline settings: total reward, shown-floor and delivered under-protection counts and lag to HIGH equal T7's for the four rules and the old DQN (T7 used the random request stream, so this is the comparable config); (c) `published` x `profiles_from_floor` x all 5 settings x all 6 policies equal T9's stored values (T9 measured that config). Gate cells were reused in the grid.
- `floor_violations` = 0 in every cell; T6's check (recorded `policy_floor` == table cell under the variant's rule, rise-trigger history included) found 0 mismatches in every cell. In `baseline`, every variant's total reward is bit-for-bit equal to `published` for every scenario and policy (`baseline_total_reward_identical_to_published`: all True).
- Tests: `tests/test_posture_rule.py` 63 passed; with the existing environment (51), masking (22), harness (30), floor-table (23) and attacking-provider (6) tests, all green. Full suite `python -m pytest -rs -q`: **1058 passed, 1 xfailed in 75.62 s** (995 + 63 new, 0 failed). T9 `--gate-only` (16.6 s) and T11 `--gate-only` (16.5 s), which also verify the checkpoint hashes: both all MATCH.

## 2. Step 1 facts (file:line at `4bfb71b`; `d5c70a5` line numbers in brackets)

- **Argmax over anchors (0, 0.5, 1), T = 0.15 is "nearest anchor".** `env/forecast_provider.py:74-75` (anchors, temperature) and `:103-106` (logits = -(s - a)^2 / T, stable softmax); the LSTM provider repeats it at `forecaster/model.py:141-142, 235-238`. The softmax is monotone in its logits, so `argmax` = `argmin |s - a|`: boundaries 0.25 (CALM / ELEVATED) and 0.75 (ELEVATED / HIGH). **Ties:** at exactly s = 0.25 the CALM and ELEVATED logits are equal, so are their probabilities (0.4912... each), and `np.argmax` returns the first index = **CALM**; at exactly 0.75 it returns **ELEVATED**. One ulp either side behaves as the thresholds say (0.25000000000000006 -> ELEVATED, 0.24999999999999997 -> CALM; 0.7500000000000001 -> HIGH). A sweep of 1,000,001 scores in [0, 1] found no disagreement with the 0.25 / 0.75 thresholds away from the two exact ties. The new rule uses `>=`, so it differs from argmax only at exactly 0.25 and 0.75 (rule: ELEVATED / HIGH); `tests/test_posture_rule.py` pins this.
- **Posture is computed once per decision, the forecaster is updated once per tick.** Posture: `env/environment.py:1038` [`:1025`], inside `_prepare_decision` (`:1010`), followed by `ratchet_up` at `:1041`. Forecaster update: `:915`, inside the per-tick loop of `_advance_to_next_decision` (`:869`), which begins every call with `self._pool_sim.step()` (`:879`). So at least one tick (one replay row) passes between two decisions. Measured (S1, seed 900, reuse-first, one episode each): rows between consecutive decisions min 1, mean 1.04 (`published`) / 1.06 (`profiles_from_floor`), max 3 / 4; T7 counted 257-288 rows per 250 decisions. The rise trigger's `lookback: 3` is in decisions, i.e. about 3.1-3.2 rows.
- **Every place that turns a forecast into a posture with `argmax(posture_probs)`** (at `d5c70a5`): `env/environment.py:1025` (**now routed through `PostureRule`**); `experiments/harness.py:554` (attack-mode shadow; **now routed through `PostureRule`**, `:526, :557`). **Not changed, still argmax** (a known limitation, like T4's): `dashboard/explain.py:299`, `dashboard/render_living_system_demo.py:318`, `dashboard/render_migration_wave_demo.py:223`, `experiments/phase4b_s6.py:56` (and its gitignored `scratchpad/` copy), `experiments/post_submission_tenant_profiles.py:166` (the deferral spy's recorder), and T6's reconstruction helper `experiments/post_submission_floor_table_comparison.py:164-168` `posture_of` (this script substitutes the variant rule for it per episode). `dashboard/render_living_system.py:290` only labels a gauge "from the forecaster's argmax". No provider computes a posture; they only return `posture_probs`.
- **What the DQN state sees.** `agents/dqn.py:87-88, 99`: the raw `threat_score`, the 5-element `threat_forecast` and `policy_floor` (`env/environment.py:1151, 1162`). **The posture is not an input, but `policy_floor` is a function of (class, ratcheted posture)**, so changing the posture rule changes the DQN's `policy_floor` input as well as its mask. `threat_score` and `threat_forecast` are unchanged (`tests/test_posture_rule.py::test_env_threat_score_input_is_unchanged_by_the_rule`). This is why the DQN results under a variant are a fixed policy off its training distribution (limitation below). The brief's expectation "only the mask/floor changes" is true of the forecast inputs, not of `policy_floor`.

**Code change** (only this): optional top-level key `posture_rule` (`env/masking.py:558` `PostureRule`, `:616` validation; read at `env/environment.py:549-550`, history cleared at `:698`; the harness shadow builds its own `PostureRule` from `env.posture_rule_config`, `experiments/harness.py:526, 557`). Absent -> `argmax(posture_probs)`; present -> HIGH if score >= `high_threshold`, else ELEVATED if >= `elevated_threshold`, else CALM; then, if `rise_trigger` fires (score >= `min_score` and score - score `lookback` decisions earlier >= `delta`; needs `lookback` earlier decisions), the posture is raised to `escalate_to`, never lowered; the ratchet applies as before. `ValueError` on bad thresholds, `delta <= 0`, non-int or `< 1` `lookback`, `escalate_to` not ELEVATED/HIGH, bools, NaN, unknown or missing keys. No existing config gained the key; `configs/default.yaml` has a comment only. Absent-key identity is tested step by step against golden digests from the unmodified `d5c70a5` (extracted with `git archive`): S1 and S3 x reuse-first / always-hybrid at seed 900 (`run_scenario`), and `run_scenario_under_attack` at alpha 0.0 / 0.6.

## 3. Variants, prediction and what was measured

Variants (fixed before the run): `published` (key absent); `high_0.60`, `high_0.50`, `high_0.40`, `high_0.30` (elevated 0.25, HIGH at that score, no trigger); `rise_d0.15`, `rise_d0.30` (0.25 / 0.75 plus trigger min 0.25, lookback 3 decisions, delta 0.15 / 0.30, -> HIGH).

**Prediction (made before the sweep, from T7's stored seed-900 S1 traces: baseline benign scores max 0.152; benign tail rows 2488-2491 scores 0.137, 0.183, 0.237, 0.323; first attack rows 2496-2499 scores 0.306, 0.471, 0.646, 0.788).** Replaying each rule over that trace (`prediction_before_run` in the JSON; first-HIGH decision minus first-attack decision / benign decisions under HIGH, t50 | t125 | t200):

| Variant | predicted t50 | t125 | t200 |
|---|---|---|---|
| published | 3 / 0 | 2 / 0 | 3 / 0 |
| high_0.60 | 2 / 0 | 2 / 0 | 2 / 0 |
| high_0.50 | 2 / 0 | 2 / 0 | 2 / 0 |
| high_0.40 | 1 / 0 | 1 / 0 | 1 / 0 |
| high_0.30 | -5 / 5 | -82 / 82 | -77 / 77 |
| rise_d0.15 | -5 / 5 | -3 / 3 | -5 / 5 |
| rise_d0.30 | 1 / 0 | 2 / 0 | 1 / 0 |

I therefore expected `high_0.30` (benign row 2491 scores 0.323 >= 0.30) and `rise_d0.15` (0.323 vs 0.137 three decisions earlier, rise 0.19 >= 0.15) to escalate to HIGH on benign rows, and `high_0.60 / 0.50 / 0.40` and `rise_d0.30` not to; `baseline` (max 0.152) to stay CALM for all.

**Measured** (same seed 900, first checkpoint, reuse-first, S1, `profiles_from_floor`; lag / benign decisions under HIGH):

| Variant | t50 | t125 | t200 |
|---|---|---|---|
| published | 3 / 0 | 3 / 0 | 3 / 0 |
| high_0.60 | 2 / 0 | 2 / 0 | 2 / 0 |
| high_0.50 | 2 / 0 | 2 / 0 | 2 / 0 |
| high_0.40 | 1 / 0 | 1 / 0 | 1 / 0 |
| high_0.30 | -5 / 5 | -84 / 84 | -84 / 84 |
| rise_d0.15 | -5 / 5 | -84 / 84 | -5 / 5 |
| rise_d0.30 | 1 / 0 | 1 / 0 | 1 / 0 |

**The qualitative prediction held in the pooled results:** `high_0.30` and `rise_d0.15` reach HIGH before the first attack row in 22 of 24 episodes (1,323 and 265 benign decisions under HIGH), the other four variants in 0 of 24 (0 benign decisions under HIGH), and the baseline false-alarm share is 0 % for every variant. **Details I got wrong.** (i) `rise_d0.15` in `transition_t125` and `high_0.30` in `transition_t200` fire much earlier than predicted (-84 vs -3 / -77): the stored T7 trace was recorded under the random request stream and skipped some replay rows; under `profiles_from_floor` the decision at replay row 2412 (benign, score 0.3105, previous three decisions 0.088 / 0.125 / 0.223; traced afterwards for this note) crosses both 0.30 and a rise of 0.15, which T7's trace never showed me. (ii) the lag differs by one decision from the trace-based prediction at two seed-900 points: `published` in t125 (3 measured, 2 predicted) and `rise_d0.30` in t125 (1 measured, 2 predicted); decision spacing differs between the random and the profiles request streams.

## 4. Main trade-off table

Transition settings pooled (`transition_t50`, `transition_t125`, `transition_t200`; 8 eval seeds each = 24 episodes per rule policy; attack-labelled decisions 3,332; benign decisions 2,668). Rows are reuse-first's cells. The shown-floor counts are identical for all four rule policies in every variant and scenario (checked in the JSON); the delivered-tier counts are not (reuse-first has the most; e.g. in S1 under `published` always-PQC 17, threshold 0.9 and always-hybrid 0 of 31, because they deliver a higher tier than the floor shown). S1 and S3 are identical for the shown-floor, lag and escalation columns because the replay does not depend on the scenario (T7); they differ in cost and, for some policies, delivered tier.

| Variant | Shown-floor under-prot. S1 | S3 | Delivered under-prot. S1 | S3 | Lag to HIGH mean (min..max) | Episodes with HIGH before 1st attack row | Benign decisions under HIGH | Baseline % at ELEV/HIGH | Reuse-first cost vs published, worst setting S1 / S3 |
|---|---|---|---|---|---|---|---|---|---|
| published | 31 of 3332 (0.93 %) | 31 of 3332 (0.93 %) | 31 (0.93 %) | 31 (0.93 %) | 2.83 (1..3) | 0 of 24 | 0 of 2668 (0.00 %) | 0.0 | 1.0000 / 1.0000 |
| high_0.60 | 20 of 3332 (0.60 %) | 20 of 3332 (0.60 %) | 20 (0.60 %) | 20 (0.60 %) | 1.88 (0..2) | 0 of 24 | 0 of 2668 (0.00 %) | 0.0 | 1.0000 / 1.0000 |
| high_0.50 | 20 of 3332 (0.60 %) | 20 of 3332 (0.60 %) | 20 (0.60 %) | 20 (0.60 %) | 1.88 (0..2) | 0 of 24 | 0 of 2668 (0.00 %) | 0.0 | 1.0000 / 1.0000 |
| high_0.40 | 10 of 3332 (0.30 %) | 10 of 3332 (0.30 %) | 10 (0.30 %) | 10 (0.30 %) | 0.96 (0..1) | 0 of 24 | 0 of 2668 (0.00 %) | 0.0 | 1.0000 / 1.0000 |
| high_0.30 | 0 of 3332 (0.00 %) | 0 of 3332 (0.00 %) | 0 (0.00 %) | 0 (0.00 %) | -55.12 (-84..0) | 22 of 24 | 1323 of 2668 (49.59 %) | 0.0 | 1.0001 / 1.0001 |
| rise_d0.15 | 1 of 3332 (0.03 %) | 1 of 3332 (0.03 %) | 1 (0.03 %) | 1 (0.03 %) | -11.00 (-84..1) | 22 of 24 | 265 of 2668 (9.93 %) | 0.0 | 1.0000 / 1.0000 |
| rise_d0.30 | 10 of 3332 (0.30 %) | 10 of 3332 (0.30 %) | 10 (0.30 %) | 10 (0.30 %) | 0.96 (0..1) | 0 of 24 | 0 of 2668 (0.00 %) | 0.0 | 1.0000 / 1.0000 |

(S1 = S3 for the lag and benign-HIGH columns was asserted when the table was generated. `steady_attack` has 0 shown-floor under-protection for every variant.)

Per setting (shown-floor under-protected decisions, reuse-first, 8 episodes; S1 = S3):

| Variant | transition_t50 | transition_t125 | transition_t200 | steady_attack |
|---|---|---|---|---|
| published | 10 | 6 | 15 | 0 |
| high_0.60 | 5 | 5 | 10 | 0 |
| high_0.50 | 5 | 5 | 10 | 0 |
| high_0.40 | 2 | 3 | 5 | 0 |
| high_0.30 | 0 | 0 | 0 | 0 |
| rise_d0.15 | 1 | 0 | 0 | 0 |
| rise_d0.30 | 2 | 3 | 5 | 0 |

Lag to HIGH per setting (reuse-first, S1, mean (min..max) over 8 episodes):

| Variant | transition_t50 | transition_t125 | transition_t200 |
|---|---|---|---|
| published | 2.75 (1..3) | 2.75 (1..3) | 3.00 (3..3) |
| high_0.60 | 1.75 (0..2) | 1.88 (1..2) | 2.00 (2..2) |
| high_0.50 | 1.75 (0..2) | 1.88 (1..2) | 2.00 (2..2) |
| high_0.40 | 0.88 (0..1) | 1.00 (1..1) | 1.00 (1..1) |
| high_0.30 | -3.75 (-5..0) | -80.00 (-84..-62) | -81.62 (-84..-75) |
| rise_d0.15 | -3.62 (-5..1) | -24.75 (-84..-5) | -4.62 (-5..-3) |
| rise_d0.30 | 0.88 (0..1) | 1.00 (1..1) | 1.00 (1..1) |

**DQNs** (pooled 3 checkpoints x 8 seeds x 3 transition settings = 72 episodes; attack-labelled decisions 9,996; cost ratio = same policy under the variant / under `published`, worst of the 5 settings; shown / delivered under-protected decisions):

| Variant | old DQN cost S1 | old S3 | new DQN cost S1 | new S3 | old DQN shown / delivered S1 | old S3 | new DQN shown / delivered S1 | new S3 |
|---|---|---|---|---|---|---|---|---|
| published | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 93 / 93 | 93 / 89 | 93 / 93 | 93 / 93 |
| high_0.60 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 60 / 60 | 60 / 58 | 60 / 60 | 60 / 60 |
| high_0.50 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 60 / 60 | 60 / 58 | 60 / 60 | 60 / 60 |
| high_0.40 | 1.0000 | 1.0033 | 1.0000 | 1.0000 | 30 / 30 | 30 / 28 | 30 / 30 | 30 / 30 |
| high_0.30 | 1.0000 | 1.0024 | 1.0000 | 1.0000 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| rise_d0.15 | 1.0000 | 1.0024 | 1.0000 | 1.0000 | 3 / 3 | 3 / 3 | 3 / 3 | 3 / 3 |
| rise_d0.30 | 1.0000 | 1.0033 | 1.0000 | 1.0000 | 30 / 30 | 30 / 28 | 30 / 30 | 30 / 30 |

Cost ratio vs `published`, min..max over the 5 settings, **all six policies** (the other rules react to the floor and can cost more when the floor rises):

| S1 | reuse_first | always_pqc | static_threshold_0.9 | always_hybrid | old_dqn | new_dqn |
|---|---|---|---|---|---|---|
| high_0.60 | 1.0000..1.0000 | 1.0000..1.0069 | 1.0000..1.0000 | 1.0000..1.0000 | 0.9997..1.0000 | 0.9995..1.0000 |
| high_0.50 | 1.0000..1.0000 | 1.0000..1.0069 | 1.0000..1.0000 | 1.0000..1.0000 | 0.9997..1.0000 | 0.9995..1.0000 |
| high_0.40 | 0.9998..1.0000 | 1.0000..1.0137 | 1.0000..1.0000 | 1.0000..1.0000 | 0.9996..1.0000 | 0.9993..1.0000 |
| high_0.30 | 0.9980..1.0001 | 1.0000..1.3608 | 1.0000..1.0000 | 1.0000..1.0000 | 0.9909..1.0000 | 0.9836..1.0000 |
| rise_d0.15 | 0.9993..1.0000 | 1.0000..1.0795 | 1.0000..1.0000 | 1.0000..1.0000 | 0.9965..1.0000 | 0.9937..1.0000 |
| rise_d0.30 | 0.9998..1.0000 | 1.0000..1.0137 | 1.0000..1.0000 | 1.0000..1.0000 | 0.9996..1.0000 | 0.9993..1.0000 |

| S3 | reuse_first | always_pqc | static_threshold_0.9 | always_hybrid | old_dqn | new_dqn |
|---|---|---|---|---|---|---|
| high_0.60 | 1.0000..1.0000 | 1.0000..1.0069 | 1.0000..1.0018 | 1.0000..1.0008 | 0.9998..1.0000 | 0.9997..1.0000 |
| high_0.50 | 1.0000..1.0000 | 1.0000..1.0069 | 1.0000..1.0018 | 1.0000..1.0008 | 0.9998..1.0000 | 0.9997..1.0000 |
| high_0.40 | 0.9998..1.0000 | 1.0000..1.0137 | 1.0000..1.0035 | 1.0000..1.0010 | 0.9997..1.0033 | 0.9993..1.0000 |
| high_0.30 | 0.9980..1.0001 | 1.0000..1.3608 | 1.0000..1.1798 | 1.0000..1.0034 | 0.9873..1.0024 | 0.9777..1.0000 |
| rise_d0.15 | 0.9993..1.0000 | 1.0000..1.0795 | 1.0000..1.0341 | 1.0000..1.0094 | 0.9961..1.0024 | 0.9936..1.0000 |
| rise_d0.30 | 0.9998..1.0000 | 1.0000..1.0137 | 1.0000..1.0035 | 1.0000..1.0010 | 0.9997..1.0033 | 0.9993..1.0000 |

The DQN-to-reuse-first gap is unchanged by the rule: across the non-baseline settings old DQN / reuse-first is 1.051-1.072 (S1) and 1.049-1.081 (S3) under `published`, and 1.049-1.064 (S1) / 1.049-1.084 (S3) under `high_0.30`; new DQN 1.000-1.051 (S1) / 1.063-1.109 (S3) under `published`, 1.000-1.036 / 1.063-1.084 under `high_0.30`. Reuse-first stays at least as cheap as either DQN in every cell. Regret events and waiting steps are non-zero only for always-hybrid in S3 (0.25-3.875 regret events, 0.375-19.125 waiting steps per episode in the non-baseline settings, versus 0.25-0.5 / 0.375-12.25 under `published`; `rise_d0.15` in `transition_t200` is the largest, 3.875 / 19.125); `high_0.30` equals `published` in t50 / t125 / steady (0.5 / 12.25) and is 0.5 / 12.25 in t200 where `published` has 0.25 / 0.375.

**Context for the benign columns.** Under every variant, 1,338 of the 2,668 pooled benign-labelled transition decisions (50.2 %) already sit under a ratcheted ELEVATED-or-HIGH posture, because all variants share `elevated_threshold` 0.25 and T7's early ELEVATED latch (benign rows 2411-2412 and 2488-2491) is not touched. Decisions where the shown floor is above the label floor on benign rows (over-protection): 387 under `published`, `high_0.60 / 0.50 / 0.40` and `rise_d0.30`; 530 under `rise_d0.15`; 1,055 under `high_0.30`.

## 5. Mechanical recommendation and why

Rule (written into the JSON): eligible = 0 % of `baseline` decisions at ELEVATED or HIGH (every scenario and policy) **and** reuse-first cost ratio vs `published` <= 1.05 in every setting of both scenarios; pick = lowest total shown-floor under-protection (sum over S1/S3, the 3 transition settings and the 6 policies of under-protected decisions per episode); ties to the lower reuse-first cost.

- **All six non-published variants are eligible** (baseline false alarm 0.0 % for all; worst reuse-first cost ratio 1.0000-1.0001).
- Under-protection totals: published 46.5, `high_0.60` 30.0, `high_0.50` 30.0, `high_0.40` 15.0, `rise_d0.30` 15.0, `rise_d0.15` 1.5, **`high_0.30` 0.0**.
- **Mechanical pick: `high_0.30`** (it improves on `published`'s 46.5).

*Interpretation (the rule is applied as written; I did not change it after seeing the result):* the eligibility test only sees the all-benign `baseline` span, whose scores never exceed 0.152, so it cannot see what `high_0.30` does near the splice. There, 22 of 24 episodes reach HIGH before the first attack row, 1,323 of 2,668 benign decisions (49.6 %) are served under HIGH, over-protection on benign rows rises from 387 to 1,055 decisions, and always-pqc costs up to x1.3608 (S1, S3) and threshold 0.9 up to x1.1798 (S3) of their `published` cost, although reuse-first and the DQNs stay within 1.0001 / 1.0033. The reason it cannot be avoided by any HIGH threshold on this data: in T7's trace the benign row 2491 scores 0.323 (and benign row 2412 scores 0.3105 in the profiles stream), above the first attack row's 0.306, so every HIGH threshold at or below 0.306 also fires on those benign rows. The variants that keep benign decisions at 0 under HIGH are `high_0.40` and `rise_d0.30`, which cut shown-floor under-protection from 0.93 % to 0.30 % of attack-time decisions (31 to 10 decisions) and the mean lag from 2.83 to 0.96 decisions.

## 6. Limitations

- **Labels as ground truth.** An attack-labelled row is assumed to need HIGH and a benign row CALM (T7's assumption); under-protection and early/false escalation both depend on it. Benign rows that score high (rows 2411-2412, 2488-2491) may be features of the capture, not of the label, and were not investigated.
- **One dataset.** RT-IoT2022 only, a single IoT testbed; nothing here is a general detection claim.
- **Splice artifact.** The benign-to-attack boundary at row B = 2,496 is a splice of two parts of one capture (T7), the benign scores near it (rows 2411-2412 and 2488-2491) are what limits every threshold, and the 8 offsets per setting differ by one row, so the 8 episodes are not independent draws.
- **No held-out split.** The thresholds were fixed before the run but are judged on the same stream they are evaluated on; a variant that wins here is tuned to this data. No significance test.
- **The DQNs never saw the new rule.** Both DQN families were trained under argmax; their `policy_floor` input changes under a variant (Section 2), so their numbers are a fixed policy off its training distribution. No retraining was done.
- **The dashboard still uses argmax** (`dashboard/explain.py:299`, `render_living_system_demo.py:318`, `render_migration_wave_demo.py:223`, plus the other sites in Section 2): a panel rendered with a `posture_rule` would show the argmax posture, not the env's.
- The rise trigger's history has one entry per `_prepare_decision` call; the harness attack-mode shadow keeps its own history per decision, which can differ from the env's if a decision is deferred by masking gap #1/#2 (not exercised here: the shadow only matters in S5, which was not run).
- Over-protection is not charged in the reward, and reuse-first / DQN cost barely moves with the floor in this setup (class floors differ little between ELEVATED and HIGH for most classes); a different table or request mix could show a cost where this one does not.

## 7. Answer (*interpretation*)

A HIGH threshold of 0.40 (or the rise trigger with delta 0.30) shortens the lag to HIGH from 2.83 to 0.96 decisions and removes about two thirds of the shown-floor gap (0.93 % to 0.30 % of attack-time decisions) with no extra benign decisions under HIGH, no baseline false alarms and reuse-first cost within 1.0000x, but a threshold low enough to close it fully (`high_0.30`, the mechanical pick) also fires on benign rows next to the splice and puts about half of the benign decisions under HIGH. Which trade is acceptable depends on how over-protection is valued, and this is shown on one dataset with thresholds tuned on the data they are evaluated on.
