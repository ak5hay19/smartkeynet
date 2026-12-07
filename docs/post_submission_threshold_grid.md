**Post-submission result (7 December 2026). Not in the submitted report or paper; the report's numbers are unchanged.**

# Static-threshold grid extended to t = 1.0, plus a reuse-aware threshold

All numbers below are **post-submission (7 Dec 2026)** and are copied from
[`post_submission_threshold_grid_results.json`](./post_submission_threshold_grid_results.json),
except where a named existing file is cited.

## 1. Command, branch, commit, duration

- Command: `python -m experiments.post_submission_threshold_grid`
- Branch: `post-submission/threshold-grid` (from `post-submission/reproducibility` at `25950d8`)
- Script commit (committed before the run): `95a5862a9aa66e3cce4db4b145add839a83aace6`; working tree clean at run time
- Run duration (from the JSON): 32.12 s (30 evaluations, evaluation only)

## 2. Setup

- S1 (`configs/default.yaml`) and S3 (`configs/scenarios/s3_degradation.yaml`), eval seeds 900-907, 250 decisions per episode.
- Same forecaster wiring as `experiments/remeasure_baselines.py` (its helpers are imported, its `main()` is not called): real LSTM forecaster via `RTIoT2022ReplayProvider`.
- Step 1 gate: `StaticThresholdPolicy(0.9)` reproduces the Gate W3 reference exactly on S1 (-64,648.45) and S3 (-38,566.87): MATCH, abs diff 0.0. Nothing was trained.

`Ratio` = policy `total_reward` mean / published masked-DQN pooled reward (S1 -11,524.57, S3 -10,784.76; `DQN_PUBLISHED`). Above 1 means costlier than the DQN.

## 3. Table A: static threshold, t = 0.9 to 1.0

| t | S1 reward | S3 reward | S1 ratio | S3 ratio |
|---|---|---|---|---|
| 0.9 (Step 1 gate) | -64,648.45 | -38,566.87 | 5.61 | 3.58 |
| 0.95 | -64,488.24 | -37,829.92 | 5.60 | 3.51 |
| 0.99 | -64,488.24 | -37,285.22 | 5.60 | 3.46 |
| 1.0 | -16,939.03 | -16,939.03 | 1.47 | 1.57 |

Tuned over the extended grid t in {0.1, ..., 1.0}: **t = 1.0** on both scenarios. Values for t = 0.1-0.8 are from the Gate W3 log (`scratchpad/phase4b_gate_w3_results.json`, `grid_scores`, SHA-256 `45abcc58d7a299680f6cd4915427db7a25bd57594e79b26002e7ae51431921ad`), **not re-run**; t = 0.9 is the Step 1 gate value; t = 0.95, 0.99, 1.0 were measured here. Every policy in Table A has a below-floor rate of 0.0000 and 0.000 regret events.

## 4. Equivalence check B: `StaticThresholdPolicy(1.0)` vs `AlwaysPQCPolicy`

**Equal, exactly, on both S1 and S3.** Per-seed rewards for all 8 eval seeds are identical, and the per-episode action counts are identical (186.625 PQC, 63.375 HYBRID, 0 of everything else). The mean is -16,939.03, which equals the `docs/baselines_remeasured.md` Always-PQC figure (-16,939.03) to 2 decimals. The 63.4 hybrid serves per episode are floor-mandated (the mask removes PQC), not discretionary.

## 5. Table C: reuse-aware threshold (REUSE if legal, else `StaticThresholdPolicy(t)`)

| t | S1 reward | S3 reward | S1 ratio | S3 ratio |
|---|---|---|---|---|
| 0.1 | -5,207.38 | -5,207.38 | 0.45 | 0.48 |
| 0.2 | -5,207.38 | -5,207.38 | 0.45 | 0.48 |
| 0.3 | -5,207.38 | -5,207.38 | 0.45 | 0.48 |
| 0.4 | -5,207.38 | -5,207.38 | 0.45 | 0.48 |
| 0.5 | -5,207.38 | -5,207.38 | 0.45 | 0.48 |
| 0.6 | -5,207.38 | -5,207.38 | 0.45 | 0.48 |
| 0.7 | -5,207.65 | -5,207.38 | 0.45 | 0.48 |
| 0.8 | -5,208.20 | -5,207.38 | 0.45 | 0.48 |
| 0.9 | -5,208.46 | -5,207.38 | 0.45 | 0.48 |
| **1.0 (tuned)** | **-5,052.11** | **-5,052.11** | **0.44** | **0.47** |

Tuned t = 1.0 on both scenarios. At that t it takes 215.375 REUSE, 15.375 PQC and 19.25 HYBRID per episode, 34.6 fresh keys per episode, below-floor rate 0.0000, 0.000 regret events, std across eval seeds 171.35.

## 6. What this shows, and what it does not

**Shows**
- Extending the grid to t = 1.0 changes the tuned static threshold from t = 0.9 (5.61x / 3.58x the DQN's cost) to t = 1.0, which is identical to always-PQC: -16,939.03, **1.47x (S1) and 1.57x (S3)**. The grid-edge worry was real: the best plain threshold was past the edge, and it is a policy that never discretionarily serves hybrid.
- The DQN's margin over the best plain threshold on the extended grid: -11,524.57 vs -16,939.03 on S1 (5,414.46 cheaper) and -10,784.76 vs -16,939.03 on S3 (6,154.27 cheaper), i.e. the best threshold costs 1.47x / 1.57x as much. The margin is real but far smaller than the 5.61x / 3.58x the report quotes for t = 0.9.
- Between t = 0.99 and t = 1.0 the S1 reward jumps from -64,488.24 to -16,939.03 (hybrid serves fall from 248.875 to 63.375 per episode), so S1's `pool_fill` sits above 0.99 on almost every decision. I did not log `pool_fill` itself, so I did not verify that it sits at exactly 1.0.
- A threshold rule that also reuses keys (best: t = 1.0, -5,052.11 on both scenarios) is **cheaper than the DQN**: 0.44x (S1) / 0.47x (S3) of its cost. It is also 10.65 better than reuse-first (-5,062.76, `docs/baselines_remeasured.md`); the two differ only in the fallback when REUSE is illegal (this policy falls back to PQC at t = 1.0, reuse-first to the lowest legal tier). With t < 1 the hybrid branch only costs reward here (-5,207.38 and below).

**Does not show**
- S3 does not stress policies that rarely draw on the pool, as `docs/baselines_remeasured.md` already notes. Always-PQC, t = 1.0 and the reuse-aware policy have the same reward on S1 and S3, so S3 adds no information about them. The Table A S1/S3 ratio difference at t = 1.0 comes only from the DQN denominators.
- Nothing was retrained or retuned for the DQN, and the DQN was not re-evaluated here; its figures are the published constants.
- This is `total_reward` on 8 eval seeds on two scenarios, with the same single reward definition; it says nothing about risk posture beyond the 0.0000 below-floor rate, and nothing about S2, S5 or S6.
- It does not explain why the DQN under-reuses; that remains open.

## 7. Report numbers

The report's H3 numbers (5.61x / 3.58x) are unchanged and still correct for the grid the report describes (t in {0.1, ..., 0.9}); this note only extends that grid.
