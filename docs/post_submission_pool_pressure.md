# Pool-pressure sweep: does reuse-first fail when the QKD pool is scarce? (T11, fixes 3a / 3b / 2c)

**POST-SUBMISSION (2026-12-08): not part of the submitted report or paper.** The report, deck and paper are frozen; nothing here changes them.

## 1. What was run

- Branch `dev`, starting at `36058b5`. Phase A commits: `8ab956b` (refill key + tests) and `055d52f` (sweep script + results). `main` untouched at `203b785`.
- Code change (the only one): optional config key `pool.mean_skr_kbps` (float, finite, > 0; otherwise `ValueError`), passed to `SyntheticSKRQBERTrace(mean_skr_kbps=...)` in `SmartKeyNetEnv.reset()` (`env/environment.py`). Absent key: nothing is passed, so the 200 kbps default applies. Documented in a comment in `configs/default.yaml`; no config gained the key. `tests/test_pool_refill_config.py` (30 tests) compares the absent-key behaviour against golden values produced on the unmodified `36058b5` code, checks `200.0` = absent, checks that 0.256 kbps refills about 256 bits per tick, and checks that invalid values are rejected.
- Command: `python -m experiments.post_submission_pool_pressure` (full sweep, 8 eval seeds 900-907). Sweep duration 479.5 s (about 8 min); gate 15.4 s.
- **Gate result: all 10 published numbers MATCH to 2 decimals** (S1 and S3, four rules and the old DQN; S3 always-hybrid regret 23.375). Re-run before the sweep, at the end of Phase A and in Phase C. T9's own gate also still MATCHes.
- The sweep script was run from an uncommitted tree (the script and its output were committed right after), so `working_tree_clean: false` in the results provenance; `git_head_commit` is `36058b5`, and the script's SHA-256 is recorded in the JSON.
- Results: `docs/post_submission_pool_pressure_results.json`.

## 2. Grid and policies

Request config `profiles_from_floor` only (named tenants, floor-derived `hybrid_mandatory`); floor table `report`; `initial_fill_frac` 0.5; 250 decisions per episode; eval seeds 900-907; traffic settings `baseline` and `steady_attack` (from T7).

- **S1 (no blackout), 12 points:** refill {200 (published; key absent), 1.0, 0.256, 0.128} kbps x capacity {1,000,000 (published), 20,000, 2,560} bits. One step is 1 s, so 0.256 kbps refills exactly one 256-bit draw per step and 0.128 kbps half a draw.
- **S3 (blackout), 8 points:** capacity {20,000 (published), 10,000, 5,120, 2,560} x blackout length {150 (published), 200}.
- **Policies:** reuse_first, always_pqc, static_threshold_0.9, always_hybrid, old_dqn (published checkpoints, pooled over 3), new_dqn (T9 checkpoints trained on tenant profiles, pooled over 3; seed range shown).
- **Step 3 adjustments / caveats:** no point was replaced. At 200 kbps the pool refills fully every tick even at 2,560 bits, so those S1 cells are controls rather than stress points. The blackout is defined in ticks, not decisions: a decision can span several ticks, and episodes ran 266-270 ticks (not 250), so "blackout 200" (ticks 50-249) ends about 16-20 ticks before the episode does, not at its end. The scarcity order is lexicographic (S1: refill first, then capacity; S3: capacity first, then blackout), which is a convention.

## 3. Results, one table per scenario and traffic

All entries are cost divided by reuse-first's cost at the same point and traffic (> 1 = costlier). "RF" = reuse-first; regret / waiting / empty ticks are per episode (a pool-empty tick is one whose post-refill fill is below one 256-bit draw); "min fill" is the lowest pool level as a fraction of capacity over all episodes.

**S1, baseline traffic** (cost / reuse-first; > 1 = costlier). "RF" = reuse-first, per episode.

| point (least to most scarce) | always_pqc | static_0.9 | always_hybrid | old_dqn | new_dqn (seed range) | RF regret / wait / empty ticks | RF draws | RF min fill | always_hybrid regret / wait / empty ticks |
|---|---|---|---|---|---|---|---|---|---|
| refill 200 kbps, cap 1,000,000 (published) | 12.42 | 58.73 | 58.82 | 1.257 | 1.257 (1.26-1.26) | 0.0 / 0.0 / 0.0 | 4.0 | 0.67 | 0.0 / 0 / 0 |
| refill 200 kbps, cap 20,000 | 12.42 | 58.82 | 58.82 | 1.257 | 1.257 (1.26-1.26) | 0.0 / 0.0 / 0.0 | 4.0 | 0.99 | 0.0 / 0 / 0 |
| refill 200 kbps, cap 2,560 | 12.42 | 58.82 | 58.82 | 1.257 | 1.257 (1.26-1.26) | 0.0 / 0.0 / 0.0 | 4.0 | 0.90 | 0.0 / 0 / 0 |
| refill 1 kbps, cap 1,000,000 | 12.42 | 12.42 | 58.82 | 1.261 | 1.871 (1.25-2.20) | 0.0 / 0.0 / 0.0 | 4.0 | 0.50 | 0.0 / 0 / 0 |
| refill 1 kbps, cap 20,000 | 12.42 | 57.89 | 58.82 | 1.261 | 1.793 (1.25-2.17) | 0.0 / 0.0 / 0.0 | 4.0 | 0.54 | 0.0 / 0 / 0 |
| refill 1 kbps, cap 2,560 | 12.42 | 58.76 | 58.82 | 1.261 | 1.793 (1.25-2.17) | 0.0 / 0.0 / 0.0 | 4.0 | 0.82 | 0.0 / 0 / 0 |
| refill 0.256 kbps, cap 1,000,000 | 12.42 | 12.42 | 58.82 | 1.261 | 1.911 (1.24-2.30) | 0.0 / 0.0 / 0.0 | 4.0 | 0.50 | 0.0 / 0 / 0 |
| refill 0.256 kbps, cap 20,000 | 12.42 | 52.97 | 58.82 | 1.260 | 1.822 (1.25-2.20) | 0.0 / 0.0 / 0.0 | 4.0 | 0.50 | 0.0 / 0 / 0 |
| refill 0.256 kbps, cap 2,560 | 12.42 | 58.09 | 58.82 | 1.260 | 1.821 (1.25-2.20) | 0.0 / 0.0 / 0.0 | 4.0 | 0.51 | 0.0 / 0 / 0 |
| refill 0.128 kbps, cap 1,000,000 | 12.42 | 12.42 | 58.82 | 1.261 | 1.912 (1.24-2.30) | 0.0 / 0.0 / 0.0 | 4.0 | 0.50 | 0.0 / 0 / 0 |
| refill 0.128 kbps, cap 20,000 | 12.42 | 24.32 | 40.36 | 1.261 | 1.827 (1.25-2.20) | 0.0 / 0.0 / 0.0 | 4.0 | 0.49 | 0.1 / 0 / 82 |
| refill 0.128 kbps, cap 2,560 | 12.42 | 30.49 | 32.38 | 1.261 | 1.821 (1.25-2.20) | 0.0 / 0.0 / 0.0 | 4.0 | 0.40 | 0.6 / 1 / 117 |

**S1, steady attack** (cost / reuse-first; > 1 = costlier). "RF" = reuse-first, per episode.

| point (least to most scarce) | always_pqc | static_0.9 | always_hybrid | old_dqn | new_dqn (seed range) | RF regret / wait / empty ticks | RF draws | RF min fill | always_hybrid regret / wait / empty ticks |
|---|---|---|---|---|---|---|---|---|---|
| refill 200 kbps, cap 1,000,000 (published) | 12.68 | 24.50 | 24.53 | 1.051 | 1.000 (1.00-1.00) | 0.0 / 0.0 / 0.0 | 10.0 | 0.67 | 0.0 / 0 / 0 |
| refill 200 kbps, cap 20,000 | 12.68 | 24.53 | 24.53 | 1.051 | 1.000 (1.00-1.00) | 0.0 / 0.0 / 0.0 | 10.0 | 0.99 | 0.0 / 0 / 0 |
| refill 200 kbps, cap 2,560 | 12.68 | 24.53 | 24.53 | 1.051 | 1.000 (1.00-1.00) | 0.0 / 0.0 / 0.0 | 10.0 | 0.90 | 0.0 / 0 / 0 |
| refill 1 kbps, cap 1,000,000 | 12.68 | 12.68 | 24.53 | 1.005 | 1.526 (1.00-1.92) | 0.0 / 0.0 / 0.0 | 10.0 | 0.50 | 0.0 / 0 / 0 |
| refill 1 kbps, cap 20,000 | 12.68 | 24.27 | 24.53 | 1.005 | 1.414 (1.00-1.91) | 0.0 / 0.0 / 0.0 | 10.0 | 0.54 | 0.0 / 0 / 0 |
| refill 1 kbps, cap 2,560 | 12.68 | 24.50 | 24.53 | 1.005 | 1.414 (1.00-1.91) | 0.0 / 0.0 / 0.0 | 10.0 | 0.82 | 0.0 / 0 / 0 |
| refill 0.256 kbps, cap 1,000,000 | 12.68 | 12.68 | 24.53 | 1.005 | 1.584 (1.00-1.93) | 0.0 / 0.0 / 0.0 | 10.0 | 0.50 | 0.0 / 0 / 0 |
| refill 0.256 kbps, cap 20,000 | 12.68 | 22.19 | 24.53 | 1.005 | 1.443 (1.00-1.92) | 0.0 / 0.0 / 0.0 | 10.0 | 0.50 | 0.0 / 0 / 0 |
| refill 0.256 kbps, cap 2,560 | 12.68 | 24.25 | 24.53 | 1.005 | 1.443 (1.00-1.92) | 0.0 / 0.0 / 0.0 | 10.0 | 0.51 | 0.0 / 0 / 0 |
| refill 0.128 kbps, cap 1,000,000 | 12.68 | 12.68 | 24.53 | 1.005 | 1.590 (1.00-1.93) | 0.0 / 0.0 / 0.0 | 10.0 | 0.50 | 0.0 / 0 / 0 |
| refill 0.128 kbps, cap 20,000 | 12.68 | 12.68 | 16.81 | 1.004 | 1.443 (1.00-1.92) | 0.0 / 0.0 / 0.0 | 10.0 | 0.49 | 0.1 / 0 / 82 |
| refill 0.128 kbps, cap 2,560 | 12.54 | 13.11 | 13.47 | 1.005 | 1.447 (1.00-1.92) | 0.0 / 0.0 / 0.0 | 10.0 | 0.40 | 1.5 / 2 / 117 |

**S3, baseline traffic** (cost / reuse-first; > 1 = costlier). "RF" = reuse-first, per episode.

| point (least to most scarce) | always_pqc | static_0.9 | always_hybrid | old_dqn | new_dqn (seed range) | RF regret / wait / empty ticks | RF draws | RF min fill | always_hybrid regret / wait / empty ticks |
|---|---|---|---|---|---|---|---|---|---|
| cap 20,000, blackout 150 (published) | 12.42 | 33.10 | 43.13 | 1.269 | 1.355 (1.34-1.36) | 0.0 / 0.0 / 0.0 | 4.0 | 0.99 | 0.0 / 0 / 69 |
| cap 20,000, blackout 200 | 12.42 | 24.15 | 31.81 | 1.262 | 1.368 (1.30-1.40) | 0.0 / 0.0 / 0.0 | 4.0 | 0.99 | 0.0 / 0 / 119 |
| cap 10,000, blackout 150 | 12.42 | 32.23 | 34.03 | 1.269 | 1.355 (1.34-1.36) | 0.0 / 0.0 / 0.0 | 4.0 | 0.97 | 0.0 / 0 / 110 |
| cap 10,000, blackout 200 | 11.86 | 22.36 | 22.71 | 1.262 | 1.368 (1.30-1.40) | 0.0 / 0.0 / 0.0 | 4.0 | 0.97 | 0.0 / 0 / 160 |
| cap 5,120, blackout 150 | 10.51 | 29.65 | 30.00 | 1.270 | 1.355 (1.34-1.36) | 0.0 / 0.0 / 0.0 | 4.0 | 0.95 | 1.0 / 44 / 129 |
| cap 5,120, blackout 200 | 8.16 | 18.34 | 19.24 | 1.262 | 1.368 (1.30-1.40) | 0.0 / 0.0 / 0.0 | 4.0 | 0.95 | 1.4 / 105 / 179 |
| cap 2,560, blackout 150 | 8.16 | 27.30 | 27.66 | 1.270 | 1.355 (1.34-1.36) | 0.0 / 0.0 / 0.0 | 4.0 | 0.90 | 1.0 / 44 / 140 |
| cap 2,560, blackout 200 | 5.81 | 15.99 | 16.90 | 1.262 | 1.368 (1.30-1.40) | 0.0 / 0.0 / 0.0 | 4.0 | 0.90 | 1.4 / 105 / 190 |

**S3, steady attack** (cost / reuse-first; > 1 = costlier). "RF" = reuse-first, per episode.

| point (least to most scarce) | always_pqc | static_0.9 | always_hybrid | old_dqn | new_dqn (seed range) | RF regret / wait / empty ticks | RF draws | RF min fill | always_hybrid regret / wait / empty ticks |
|---|---|---|---|---|---|---|---|---|---|
| cap 20,000, blackout 150 (published) | 12.62 | 17.71 | 18.05 | 1.049 | 1.063 (1.04-1.07) | 0.0 / 0.0 / 0.0 | 10.0 | 0.96 | 0.5 / 12 / 69 |
| cap 20,000, blackout 200 | 10.69 | 13.27 | 13.49 | 1.053 | 1.071 (1.02-1.10) | 0.0 / 0.0 / 0.0 | 10.0 | 0.96 | 0.8 / 48 / 119 |
| cap 10,000, blackout 150 | 9.35 | 14.26 | 14.37 | 1.049 | 1.063 (1.04-1.07) | 0.0 / 0.0 / 0.0 | 10.0 | 0.92 | 1.1 / 46 / 110 |
| cap 10,000, blackout 200 | 6.86 | 9.70 | 9.97 | 1.053 | 1.071 (1.02-1.10) | 0.0 / 0.0 / 0.0 | 10.0 | 0.92 | 1.5 / 115 / 160 |
| cap 5,120, blackout 150 | 7.74 | 12.53 | 13.26 | 1.049 | 1.063 (1.04-1.07) | 0.0 / 0.0 / 0.0 | 10.0 | 0.85 | 4.2 / 211 / 129 |
| cap 5,120, blackout 200 | 5.56 | 8.13 | 9.60 | 1.049 | 1.071 (1.02-1.10) | 0.0 / 0.0 / 0.0 | 10.0 | 0.85 | 5.9 / 468 / 179 |
| cap 2,560, blackout 150 | 8.06 | 13.02 | 13.41 | 1.049 | 1.063 (1.04-1.07) | 0.0 / 0.0 / 0.0 | 10.0 | 0.70 | 7.6 / 467 / 140 |
| cap 2,560, blackout 200 | 6.77 | 9.90 | 10.56 | 1.049 | 1.071 (1.02-1.10) | 0.0 / 0.0 / 0.0 | 10.0 | 0.70 | 10.4 / 927 / 190 |

Reuse-first's mean total reward is the same at every point: -1,102 (baseline) and -2,642 (steady attack). It makes the same 4 / 10 hybrid draws per episode everywhere and never waits, so the pool setting does not change what it does.

## 4. Summary findings

1. **Where reuse-first starts to fail: nowhere in this grid.** Its regret events, waiting steps and deferred requests are 0.0 at all 20 points under both traffic settings, and its pool is never empty (0 pool-empty ticks). Its lowest pool level in any episode was 1,035 bits (about 4 draws) at S1 refill 0.128 kbps / capacity 2,560 / baseline traffic. *Why (interpretation):* reuse-first draws only 4 hybrid keys per episode on baseline traffic and 10 under steady attack, about 1,000 to 2,600 bits, set by the floor rather than by the policy. Even the smallest supply in the grid (128 bits per tick over about 266 ticks, about 34,000 bits) covers that.
2. **Cells where any policy's cost is below reuse-first's: none.** Checked for every policy, pooled and per checkpoint, at all 20 points x 2 settings.
3. **Cells where old_dqn or new_dqn has fewer regret/waiting events than reuse-first: none.** Both DQNs also have 0.0 regret and 0.0 waiting everywhere, so there was nothing to improve on. Their hybrid draw counts equal reuse-first's (4 / 10), and the extra cost comes from fresh PQC or classical rekeys: for example at S1 published / baseline both DQNs make 132.1 fresh keys per episode against reuse-first's 19.0.
4. **S1 points below the published fill range:** the published S1 point's lowest fill, over all policies and both settings, is 0.675 of capacity. Eight of the 12 S1 points fall below that: refill 1.0 kbps with capacity 1,000,000 or 20,000; all three refill-0.256 points; all three refill-0.128 points. The other four (the three 200 kbps points and refill 1.0 / capacity 2,560, lowest fill 0.742) are not flagged. For these 8 points the S1 DQNs, trained with an effectively full pool, are out of distribution. The low values are mostly the half-full start: with slow refill the pool never climbs back from 0.5 (reuse-first's own lowest fill is 0.50 at several of them).
5. **The sweep did create scarcity, just not for the policies that matter here.** always_hybrid reaches 190 pool-empty ticks per episode and up to 10.4 regret events and 927 waiting steps (S3 cap 2,560 / blackout 200 / steady attack), and the always-X rules' cost ratio to reuse-first narrows as the pool shrinks (always_hybrid from 58.8x at S1 published to 32.4x and 13.5x at S1 refill 0.128 / capacity 2,560; always_pqc from 12.4x to 5.6-8.2x at S3 capacity 5,120 or 2,560 with blackout 200). *Interpretation:* the narrowing comes from those rules being unable to draw as many keys, not from reuse-first getting worse; I did not isolate the cause.
6. **new_dqn degrades off its training distribution.** At the nine S1 points with refill below 200 kbps new_dqn costs 1.79-1.91x (baseline) and 1.41-1.59x (steady attack) reuse-first, with single seeds up to 2.30, against 1.26x (baseline) and 1.00-1.01x (steady attack) for old_dqn, and 1.26x / 1.00x for new_dqn itself at the published point. The S3 points stay at 1.06-1.07x (steady attack) and 1.36-1.37x (baseline) for new_dqn. Neither DQN gets worse relative to reuse-first because of regret; the change is in how often it rekeys at lower pool fractions (*interpretation:* `pool_fill` enters the state as a fraction, so a pool that sits near 0.5 instead of near 1.0 looks unfamiliar).

## 5. Phase B (retraining under scarcity): skipped

The mechanical rule (Step 7) needs candidate points where reuse-first's F (regret + waiting + deferred per episode, summed over baseline and steady attack) exceeds the published-point F by more than 1.0. F is 0.000 at every one of the 12 S1 points and 8 S3 points (published-point F is 0.000 in both), so there are **no candidates in either scenario**. **Phase B skipped: reuse-first never measurably failed in the grid.** No training was run, no checkpoint was written, and `scarce_dqn` was not evaluated. (I had drafted the retrain script and deleted it, unrun and uncommitted, once the rule gave no candidates.)

## 6. Limitations

- The old and new DQNs were not trained for these pool regimes; every point except the two published ones is off their training distribution.
- No scarce-trained DQN exists, so this sweep cannot say whether a learner that has seen scarcity would beat reuse-first.
- **The grid is not scarce enough for reuse-first.** Its demand is small (4-10 draws an episode) and fixed by the floor. A grid that stresses it would need a supply below about 1,000-2,600 bits per episode (refill roughly 0.01 kbps or less), a much lower `initial_fill_frac`, or a much higher hybrid demand (more hybrid-floor classes or a longer attack). That is a different grid from the one specified and was not run.
- Synthetic refill trace (Gaussian, 10 % noise); `initial_fill_frac` fixed at 0.5; one floor table (`report`); one request config; eval seeds 900-907 only; one traffic splice (T7).
- There is no oracle (best possible) baseline yet, so "no policy beats reuse-first" does not mean reuse-first is near-optimal.
- `deferred requests` equals regret events by construction, so F counts regret twice; this does not matter here because F is 0.

## 7. Answer

*Interpretation:* In this grid scarcity did not create any setting where learning beats the simple rule, because it never created any setting where the simple rule had to ration keys: reuse-first's hybrid demand (4-10 draws per episode) is far below even the smallest pool supply tested, so it had zero regret, zero waiting and zero empty-pool ticks everywhere, and no DQN was cheaper at any of the 40 cells. The question for a truly starved pool (supply below roughly 1,000-2,600 bits per episode) is still open and would need a new, harsher grid before any retraining.
