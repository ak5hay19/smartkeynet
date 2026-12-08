**Post-submission result (8 December 2026). Not in the submitted report or paper; the report's numbers are unchanged.**

# Named tenant profiles and floor-derived `hybrid_mandatory` (fixes 2a + 2b)

Evaluation only. Nothing was trained; checkpoints were loaded read-only and their SHA-256 hashes were checked against `docs/checkpoints_sha256.txt`. All numbers below are read from `docs/post_submission_tenant_profiles_results.json`.

## 1. Command, branch, commits, duration, gates

- Command: `python -m experiments.post_submission_tenant_profiles` (script: `experiments/post_submission_tenant_profiles.py`, SHA-256 `2417a957eed43d3c…`).
- Branch `post-submission/tenant-profiles`, run at HEAD `845f17e`, working tree clean: True.
- Commits on this branch: `4b40c2c` (code: optional keys, profile file, tests), `845f17e` (evaluation script), and the commit that contains this note and the results JSON.
- Duration: 151 s for 112 evaluations (the gate alone: 21 s). Eval seeds 900–907, 250 decisions each, floor table `report`.
- Reproduction gate (`published` × `baseline` reproduces the published S1/S3 numbers to 2 decimals, and S3 Always-hybrid regret 23.375): **all_match = True**.
- Regression gates run before the evaluation, on the committed code: `post_submission_threshold_grid --step1-only`, `post_submission_floor_table_comparison --gate-only`, `post_submission_real_transition --gate-only`: all MATCH.
- Default behaviour: with neither key set, decisions, floors, masks, actions and rewards were identical to the pre-change commit on S1, S2, S3, S4 and S6 (checked by comparing a hash of a 250-step trace, seed 900, for Always-hybrid and Reuse-first on each; also covered by `tests/test_tenant_profiles.py`).
- Full test suite after the change: 965 passed, 1 xfailed (917 passed, 1 xfailed before, plus 48 new tests).
- Safety and consistency, in every one of the 80 cells: `floor_violations` = 0; decisions where the shown `policy_floor` disagreed with the table cell = 0; the number of requests entering the deferral queue equalled the harness's regret-event count in every episode.

## 2. Known description error (the report and paper are not edited)

The report (Table 2.1, §5.2.7, Table 5.1, abstract "ten tenants") and the paper v3 ("A generator built on a ten-tenant NetworkX graph produces the requests") describe the ten-tenant NetworkX graph as the source of requests for all scenarios. In the code that produced the reported numbers this is true only for S4, S6 and the Living System dashboard panel. In **S1, S2, S3 and S5 (which runs on S2)**:

1. `env/environment.py` `reset()` falls through to `random_request_generator` (line 659 before this change). Each request draws its tenant from four names (`hospital`, `fintech`, `logging`, `iot-telemetry`) and its `sensitivity_class` uniformly from S0–S3, **independently of the tenant** (`env/request_generator.py` lines 448–450 before this change), so a "hospital" request can be S0. The ten-tenant graph is built only for S4 and S6 (`environment.py` lines 558–565 before this change).
2. `hybrid_mandatory` is a per-request coin flip with probability 0.2 (`_HYBRID_MANDATORY_PROB`, `request_generator.py` line 362; drawn at lines 309 and 452), independent of class and floor. It is used in two places: the pre-screen in `environment.py` (line 862 before this change), which defers a flagged request whenever the pool cannot cover a draw even if its own floor is classical or PQC; and the harness's discretionary-hybrid counter (`experiments/harness.py` lines 207–228 and 544–574). It does not force a hybrid floor.
3. `pqc_capable` is generated (lines 166, 308, 451) but not read by the environment or the agents.

The published numbers are correct for the code that produced them; the description is not. (Line numbers refer to the code before this change; the new code adds lines above some of them.)

## 3. The profiles

`configs/tenant_profiles/india_sectors.yaml`: ten tenants, `tenant_0`…`tenant_9`, equal traffic weight 1.0 (**judgment**), `pqc_capable: true` for all (unused by the environment).

| id | name | sector | class | services | basis |
|---|---|---|---|---|---|
| tenant_0 | City Hospital A | healthcare | S3 | auth, export | **source**: MoHFW, EHR Standards for India 2016: records preserved for the lifetime of the person. |
| tenant_1 | Diagnostics Lab B | healthcare | S3 | ingest, export | **source**: MoHFW, EHR Standards for India 2016: records preserved for the lifetime of the person (same source as tenant_0). |
| tenant_2 | Retail Bank C | banking | S2 | auth, billing | **source**: Companies Act 2013 s.128(5), 8 years; PML (Maintenance of Records) Rules 2005, 5 years after the relationship ends. |
| tenant_3 | Payments Firm D | fintech | S2 | billing, notify | **source**: Companies Act 2013 s.128(5), 8 years; PML (Maintenance of Records) Rules 2005, 5 years after the relationship ends (same sources as tenant_2). |
| tenant_4 | Insurance Co E | insurance | S2 | auth, export | **judgment**: Regulated financial records, same retention basis as banking. |
| tenant_5 | E-commerce F | retail | S1 | billing, notify | **source**: CGST Act 2017 s.36, 72 months (proxy: a tax-record retention period). |
| tenant_6 | Logistics G | logistics | S1 | ingest, notify | **source**: CGST Act 2017 s.36, 72 months (proxy; same source as tenant_5). |
| tenant_7 | SaaS Vendor H | software | S1 | auth, ingest | **source**: CGST Act 2017 s.36, 72 months (proxy; same source as tenant_5). |
| tenant_8 | Smart-meter Telemetry I | IoT telemetry | S0 | ingest | **judgment**: Public/operational telemetry with no confidentiality value after use. |
| tenant_9 | App Logging J | logging | S0 | ingest, export | **judgment**: Public/operational logs with no confidentiality value after use (same as tenant_8). |

The sources are retention rules used as a proxy for confidentiality lifetime; they do not say which key tier a rule requires. The class mix (S3 20 %, S2 30 %, S1 30 %, S0 20 %; the random stream is 25 % each) is a **judgment**, as are the equal weights; the mix sweep is fix 2c.

Measured class shares of served requests (S1, Reuse-first, 8 seeds × 250 decisions): published S0/S1/S2/S3 = 25.6 / 25.6 / 23.4 / 25.4 %; profiles = 20.2 / 28.6 / 30.9 / 20.2 %.

## 4. Effect of each change

Four request configs: **published** (neither key), **profiles** (`tenant_profiles_path` only), **from_floor** (`hybrid_mandatory_mode: from_floor` only), **profiles + from_floor** (both). Cost is the mean total reward over 8 episodes (negative; closer to zero is cheaper), with the standard deviation across episodes in brackets; the ratio is the cost divided by the same policy's cost under `published` in the same setting (below 1 = cheaper than published). *\*Masked DQN: pooled over 3 checkpoints × 8 seeds. The DQN was trained on the random stream with coin-flip mandatory flags; under any other config it is that fixed policy evaluated off its training distribution.*

### S1, baseline (published replay offsets, all benign)

| policy | published | profiles | from_floor | profiles + from_floor |
|---|---|---|---|---|
| Reuse-first | -5,062.76 (±171) ×1.000 | -1,101.50 (±3) ×0.218 | -5,062.76 (±171) ×1.000 | -1,101.50 (±3) ×0.218 |
| Always-PQC | -16,939.03 (±1,552) ×1.000 | -13,683.76 (±2,401) ×0.808 | -16,939.03 (±1,552) ×1.000 | -13,683.76 (±2,401) ×0.808 |
| Threshold 0.9 | -64,648.45 (±210) ×1.000 | -64,693.43 (±148) ×1.001 | -64,648.45 (±210) ×1.000 | -64,693.43 (±148) ×1.001 |
| Always-hybrid | -64,776.61 (±43) ×1.000 | -64,789.55 (±61) ×1.000 | -64,776.61 (±43) ×1.000 | -64,789.55 (±61) ×1.000 |
| Masked DQN* | -11,524.57 (±1,096) ×1.000 | -1,384.11 (±37) ×0.120 | -11,524.57 (±1,096) ×1.000 | -1,384.11 (±37) ×0.120 |

Ranking, cheapest → costliest: **published**: Reuse-first < Masked DQN < Always-PQC < Threshold 0.9 < Always-hybrid; **profiles**: Reuse-first < Masked DQN < Always-PQC < Threshold 0.9 < Always-hybrid; **from_floor**: Reuse-first < Masked DQN < Always-PQC < Threshold 0.9 < Always-hybrid; **profiles_from_floor**: Reuse-first < Masked DQN < Always-PQC < Threshold 0.9 < Always-hybrid.

Regret events and waiting steps: all five policies had 0 regret events and 0 waiting steps in all four configs.

Other measures (Reuse-first / Masked DQN\*), published → profiles: forced-rekey ratio 0.504 → 1.000 / 0.099 → 0.144; fresh keys per episode 39.9 → 19.0 / 201.6 → 132.1. `from_floor` alone leaves these unchanged for every policy that never causes a deferral. Full action mixes, posture shares and class shares are in the JSON.

### S1, transition_t125 (real attack traffic arrives mid-episode)

| policy | published | profiles | from_floor | profiles + from_floor |
|---|---|---|---|---|
| Reuse-first | -5,192.77 (±107) ×1.000 | -2,673.79 (±5) ×0.515 | -5,192.77 (±107) ×1.000 | -2,673.79 (±5) ×0.515 |
| Always-PQC | -25,013.42 (±1,326) ×1.000 | -24,577.78 (±2,033) ×0.983 | -25,013.42 (±1,326) ×1.000 | -24,577.78 (±2,033) ×0.983 |
| Threshold 0.9 | -64,648.45 (±210) ×1.000 | -64,693.43 (±148) ×1.001 | -64,648.45 (±210) ×1.000 | -64,693.43 (±148) ×1.001 |
| Always-hybrid | -64,776.61 (±43) ×1.000 | -64,789.55 (±61) ×1.000 | -64,776.61 (±43) ×1.000 | -64,789.55 (±61) ×1.000 |
| Masked DQN* | -7,663.30 (±936) ×1.000 | -2,824.91 (±71) ×0.369 | -7,663.30 (±936) ×1.000 | -2,824.91 (±71) ×0.369 |

Ranking, cheapest → costliest: **published**: Reuse-first < Masked DQN < Always-PQC < Threshold 0.9 < Always-hybrid; **profiles**: Reuse-first < Masked DQN < Always-PQC < Threshold 0.9 < Always-hybrid; **from_floor**: Reuse-first < Masked DQN < Always-PQC < Threshold 0.9 < Always-hybrid; **profiles_from_floor**: Reuse-first < Masked DQN < Always-PQC < Threshold 0.9 < Always-hybrid.

Regret events and waiting steps: all five policies had 0 regret events and 0 waiting steps in all four configs.

Other measures (Reuse-first / Masked DQN\*), published → profiles: forced-rekey ratio 0.495 → 0.592 / 0.217 → 0.233; fresh keys per episode 40.6 → 32.1 / 94.1 → 90.3. `from_floor` alone leaves these unchanged for every policy that never causes a deferral. Full action mixes, posture shares and class shares are in the JSON.

### S3, baseline (published replay offsets, all benign)

| policy | published | profiles | from_floor | profiles + from_floor |
|---|---|---|---|---|
| Reuse-first | -5,062.76 (±171) ×1.000 | -1,101.50 (±3) ×0.218 | -5,062.76 (±171) ×1.000 | -1,101.50 (±3) ×0.218 |
| Always-PQC | -16,939.03 (±1,552) ×1.000 | -13,683.76 (±2,401) ×0.808 | -16,939.03 (±1,552) ×1.000 | -13,683.76 (±2,401) ×0.808 |
| Threshold 0.9 | -38,566.87 (±1,636) ×1.000 | -36,465.09 (±2,350) ×0.946 | -38,566.87 (±1,636) ×1.000 | -36,465.09 (±2,350) ×0.946 |
| Always-hybrid | -59,346.00 (±4,096) ×1.000 | -54,311.49 (±2,587) ×0.915 | -52,278.46 (±2,135) ×0.881 | -47,507.16 (±2,394) ×0.801 |
| Masked DQN* | -10,784.76 (±1,717) ×1.000 | -1,398.33 (±106) ×0.130 | -10,784.76 (±1,717) ×1.000 | -1,398.33 (±106) ×0.130 |

Ranking, cheapest → costliest: **published**: Reuse-first < Masked DQN < Always-PQC < Threshold 0.9 < Always-hybrid; **profiles**: Reuse-first < Masked DQN < Always-PQC < Threshold 0.9 < Always-hybrid; **from_floor**: Reuse-first < Masked DQN < Always-PQC < Threshold 0.9 < Always-hybrid; **profiles_from_floor**: Reuse-first < Masked DQN < Always-PQC < Threshold 0.9 < Always-hybrid.

Regret events and waiting steps (per episode, mean; policies not listed had 0 regret events and 0 waiting steps in all four configs: Reuse-first, Always-PQC, Threshold 0.9, Masked DQN):

| policy | metric | published | profiles | from_floor | profiles + from_floor |
|---|---|---|---|---|---|
| Always-hybrid | regret events | 23.375 | 14.875 | 11.250 | 0.000 |
| Always-hybrid | waiting steps | 779.38 | 507.75 | 330.62 | 0.00 |
| Always-hybrid | deferred, floor = SERVE_HYBRID | 12.875 | 2.125 | 11.250 | 0.000 |
| Always-hybrid | deferred, floor below hybrid | 10.500 | 12.750 | 0.000 | 0.000 |

Other measures (Reuse-first / Masked DQN\*), published → profiles: forced-rekey ratio 0.504 → 1.000 / 0.116 → 0.154; fresh keys per episode 39.9 → 19.0 / 180.6 → 134.8. `from_floor` alone leaves these unchanged for every policy that never causes a deferral. Full action mixes, posture shares and class shares are in the JSON.

### S3, transition_t125 (real attack traffic arrives mid-episode)

| policy | published | profiles | from_floor | profiles + from_floor |
|---|---|---|---|---|
| Reuse-first | -5,192.77 (±107) ×1.000 | -2,673.79 (±5) ×0.515 | -5,192.77 (±107) ×1.000 | -2,673.79 (±5) ×0.515 |
| Always-PQC | -25,013.42 (±1,326) ×1.000 | -24,577.78 (±2,033) ×0.983 | -25,013.42 (±1,326) ×1.000 | -24,577.78 (±2,033) ×0.983 |
| Threshold 0.9 | -42,988.56 (±1,492) ×1.000 | -42,296.59 (±2,220) ×0.984 | -42,988.56 (±1,492) ×1.000 | -42,296.59 (±2,220) ×0.984 |
| Always-hybrid | -61,329.77 (±3,732) ×1.000 | -54,934.83 (±2,944) ×0.896 | -55,605.09 (±2,630) ×0.907 | -47,676.04 (±2,915) ×0.777 |
| Masked DQN* | -9,410.85 (±2,760) ×1.000 | -2,839.28 (±75) ×0.302 | -9,410.85 (±2,760) ×1.000 | -2,839.28 (±75) ×0.302 |

Ranking, cheapest → costliest: **published**: Reuse-first < Masked DQN < Always-PQC < Threshold 0.9 < Always-hybrid; **profiles**: Reuse-first < Masked DQN < Always-PQC < Threshold 0.9 < Always-hybrid; **from_floor**: Reuse-first < Masked DQN < Always-PQC < Threshold 0.9 < Always-hybrid; **profiles_from_floor**: Reuse-first < Masked DQN < Always-PQC < Threshold 0.9 < Always-hybrid.

Regret events and waiting steps (per episode, mean; policies not listed had 0 regret events and 0 waiting steps in all four configs: Reuse-first, Always-PQC, Threshold 0.9, Masked DQN):

| policy | metric | published | profiles | from_floor | profiles + from_floor |
|---|---|---|---|---|---|
| Always-hybrid | regret events | 27.625 | 16.000 | 19.125 | 0.500 |
| Always-hybrid | waiting steps | 877.12 | 548.88 | 517.12 | 12.25 |
| Always-hybrid | deferred, floor = SERVE_HYBRID | 20.750 | 8.500 | 19.125 | 0.500 |
| Always-hybrid | deferred, floor below hybrid | 6.875 | 7.500 | 0.000 | 0.000 |

Other measures (Reuse-first / Masked DQN\*), published → profiles: forced-rekey ratio 0.495 → 0.592 / 0.204 → 0.212; fresh keys per episode 40.6 → 32.1 / 111.4 → 95.2. `from_floor` alone leaves these unchanged for every policy that never causes a deferral. Full action mixes, posture shares and class shares are in the JSON.

### Posture shares (ratcheted, share of decisions, Reuse-first)

| scenario | setting | config | CALM % | ELEVATED % | HIGH % |
|---|---|---|---|---|---|
| S1 | baseline | published | 100.0 | 0.0 | 0.0 |
| S1 | baseline | profiles | 100.0 | 0.0 | 0.0 |
| S1 | baseline | from_floor | 100.0 | 0.0 | 0.0 |
| S1 | baseline | profiles_from_floor | 100.0 | 0.0 | 0.0 |
| S1 | transition_t125 | published | 12.9 | 33.2 | 53.9 |
| S1 | transition_t125 | profiles | 11.9 | 33.5 | 54.6 |
| S1 | transition_t125 | from_floor | 12.9 | 33.2 | 53.9 |
| S1 | transition_t125 | profiles_from_floor | 11.9 | 33.5 | 54.6 |
| S3 | baseline | published | 100.0 | 0.0 | 0.0 |
| S3 | baseline | profiles | 100.0 | 0.0 | 0.0 |
| S3 | baseline | from_floor | 100.0 | 0.0 | 0.0 |
| S3 | baseline | profiles_from_floor | 100.0 | 0.0 | 0.0 |
| S3 | transition_t125 | published | 12.9 | 33.2 | 53.9 |
| S3 | transition_t125 | profiles | 11.9 | 33.5 | 54.6 |
| S3 | transition_t125 | from_floor | 12.9 | 33.2 | 53.9 |
| S3 | transition_t125 | profiles_from_floor | 11.9 | 33.5 | 54.6 |

Posture is driven by the replayed real traffic; the request config only changes which decisions are taken, so the shares barely move.

## 5. Deferred requests split by the floor they had

The floor of a deferred request is recomputed at the moment of deferral from its class and the current/ratcheted posture, independently of its `hybrid_mandatory` flag. Only Always-hybrid ever defers anything in this grid (the other four policies, including the DQN, have 0 regret events in all 64 cells), so the split is shown for Always-hybrid. Totals are over 8 episodes.

| scenario | setting | config | deferred (total) | floor = SERVE_HYBRID | floor below hybrid | share with floor below hybrid |
|---|---|---|---|---|---|---|
| S1 | baseline | published | 0 | 0 | 0 | n/a |
| S1 | baseline | profiles | 0 | 0 | 0 | n/a |
| S1 | baseline | from_floor | 0 | 0 | 0 | n/a |
| S1 | baseline | profiles_from_floor | 0 | 0 | 0 | n/a |
| S1 | transition_t125 | published | 0 | 0 | 0 | n/a |
| S1 | transition_t125 | profiles | 0 | 0 | 0 | n/a |
| S1 | transition_t125 | from_floor | 0 | 0 | 0 | n/a |
| S1 | transition_t125 | profiles_from_floor | 0 | 0 | 0 | n/a |
| S3 | baseline | published | 187 | 103 | 84 | 44.9 % |
| S3 | baseline | profiles | 119 | 17 | 102 | 85.7 % |
| S3 | baseline | from_floor | 90 | 90 | 0 | 0.0 % |
| S3 | baseline | profiles_from_floor | 0 | 0 | 0 | n/a |
| S3 | transition_t125 | published | 221 | 166 | 55 | 24.9 % |
| S3 | transition_t125 | profiles | 128 | 68 | 60 | 46.9 % |
| S3 | transition_t125 | from_floor | 153 | 153 | 0 | 0.0 % |
| S3 | transition_t125 | profiles_from_floor | 4 | 4 | 0 | 0.0 % |

- **S3 baseline, published config, Always-hybrid:** 84 of 187 regret events (44.9 %) came from requests whose own floor was below SERVE_HYBRID, i.e. they were deferred only because the coin flip marked them mandatory (all of them carried the coin-flip flag, as the pre-screen requires). Per episode: 23.375 events, of which 10.500 had a floor below hybrid.
- **S3 transition_t125, published config, Always-hybrid:** 55 of 221 regret events (24.9 %) came from requests whose own floor was below SERVE_HYBRID, i.e. they were deferred only because the coin flip marked them mandatory (all of them carried the coin-flip flag, as the pre-screen requires). Per episode: 27.625 events, of which 6.875 had a floor below hybrid.
- S1 has no regret events for any policy in any config (its pool never runs short in 250 decisions).

`from_floor` removes the below-hybrid deferrals by construction; what remains are requests whose floor is SERVE_HYBRID, the pool cannot cover a draw, and no hybrid key can be reused.

## 6. Reuse-first versus the masked DQN under each config

DQN cost over Reuse-first cost (both negative; above 1 = the DQN costs more). *The DQN was trained on the random stream.*

| scenario | setting | published | profiles | from_floor | profiles + from_floor |
|---|---|---|---|---|---|
| S1 | baseline | 2.276 | 1.257 | 2.276 | 1.257 |
| S1 | transition_t125 | 1.476 | 1.057 | 1.476 | 1.057 |
| S3 | baseline | 2.130 | 1.269 | 2.130 | 1.269 |
| S3 | transition_t125 | 1.812 | 1.062 | 1.812 | 1.062 |

**Accounting side effect of the coin flip.** The harness counts a hybrid serve as *discretionary* when the request's `hybrid_mandatory` flag is false. Under the published config Reuse-first is counted as 14.62 discretionary hybrid serves per episode (S1 baseline), but under `from_floor` 0.00, with identical actions and costs. Reuse-first only serves hybrid when the floor requires it, so the published count reflects the coin flip, not discretion.

## 7. What this shows

- **Named classes change costs a lot, and unevenly.** With the random stream a (tenant, service) session is asked for different classes over time, so its key is repeatedly below the floor of the next request and must be replaced (forced-rekey ratio 0.504 for Reuse-first, 39.9 fresh keys per episode). With a fixed class per tenant, Reuse-first's only fresh keys are the first key of each session (19.0 per episode, forced-rekey ratio 1.000). S1 baseline cost: Reuse-first -5,062.76 → -1,101.50 (×0.218); Masked DQN* -11,524.57 → -1,384.11 (×0.120); Always-PQC ×0.808; Threshold 0.9 and Always-hybrid ×1.001 and ×1.000 (they re-issue a key on every decision either way). The cost of the policies that reuse keys depends strongly on how often a session's class changes, which the random stream makes artificially high.
- **Policy ranking:** the cost ordering of the five policies is identical between `published` and `profiles` in all four scenario × setting cells (see the ranking lines in section 4). In every cell the order is Reuse-first < Masked DQN\* < Always-PQC < Threshold 0.9 < Always-hybrid, so named classes do not change who wins. The DQN-to-Reuse-first cost ratio falls from 2.28 to 1.26 (S1 baseline) and from 2.13 to 1.27 (S3 baseline).
- **Much of the published regret came from the coin flip.** On S3 under the published config, Always-hybrid's regret events were 84 of 187 (44.9 %) from requests whose own floor was below hybrid in the baseline setting, and 55 of 221 (24.9 %) in `transition_t125`. Switching to `from_floor` cuts Always-hybrid's S3 regret from 23.375 to 11.250 per episode and its cost by ×0.881; with both changes the regret is 0.000 (baseline) and 0.500 (transition_t125) per episode.
- **Safety held.** `floor_violations` = 0 in every cell, the shown floor matched the table cell at every decision, and from_floor deferred only requests whose floor was SERVE_HYBRID (tests, and the split above).
- The coin flip and the pre-screen are not what the published S1/S3 *ranking* rests on: only Always-hybrid is affected by `from_floor`, because no other policy in this grid ever causes a deferral.

## 8. What this does not show

- **The DQN was trained on the random stream** with coin-flip mandatory flags. Its numbers under `profiles` and `from_floor` are a fixed policy evaluated off its training distribution, not a retrained agent; retraining it on profiles is a later, optional step. The lower DQN cost under `profiles` should not be read as the DQN "doing better"; the whole request mix changed, and Reuse-first's cost fell too.
- **The class mix and the equal weights are judgments.** The sources justify the class of each sector only as a retention proxy. Different mixes would change the numbers; the mix sweep is fix 2c, planned with the pool sweep (3a). Nothing here is a claim about real Indian tenants' traffic.
- **Not a new headline.** The submitted report's numbers stay the official ones; these results say how sensitive they are to the request-stream design. Only 8 seeds × 250 decisions per cell; the transition setting is the T7 splice of benign and attack rows from one IoT testbed (RT-IoT2022), not a general detection result.
- **Most policies never exercise the change in 2b.** Only Always-hybrid defers requests in this grid, so `from_floor` has no effect on the other four policies' cost. The S2 scenario and the pool-size sweep were not run.
- `pqc_capable` is not used by the environment, so setting it `true` for all tenants has no effect; the profile file records it only so a later change can use it.

## Files

- `env/request_generator.py` (`load_tenant_profiles`, `build_tenant_graph_from_profiles`), `env/environment.py` (the two optional config keys), `configs/tenant_profiles/india_sectors.yaml`, `configs/tenant_profiles/README.md`, `tests/test_tenant_profiles.py`.
- `experiments/post_submission_tenant_profiles.py`, `docs/post_submission_tenant_profiles_results.json` (this note's source).
