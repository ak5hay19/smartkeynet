**Post-submission work (T16 Item 4, 8 December 2026), branch `dev`. Analysis only: nothing trained, no environment episode run. Not in the submitted report or paper.**

# Are the high scores on benign rows a splice artifact? (T7 / T12 question)

T7 called the early ELEVATED on benign rows near the benign-to-attack splice "likely a splice artifact". T12 then found benign rows scoring 0.31-0.32 (replay row 2412: 0.3105; row 2491: 0.323), above the first attack row (0.306). This check scores **every window made only of benign held-out rows**. Script: `experiments/post_submission_benign_score_check.py`; numbers: `docs/post_submission_benign_score_check_results.json`.

## Method

- Same code as the environment: `RTIoT2022ReplayProvider` on `checkpoints/lstm_threat_forecaster.pt` (hash checked against `docs/checkpoints_sha256.txt`), with its own persisted scaler and warm start, on `held_out_replay_rows().benign_features` (2,496 rows; one contiguous held-out span). Started at offset = window (64), the warm start fills the buffer with the 64 real rows before it, so the first score is the window of rows 0-63; each `update()` slides the window by one row.
- The score "at row r" is the score after consuming row r (window = rows r-63..r), the same convention as T7 (row index = `_replay_pos - 1` at the decision). 2,433 windows (rows 63-2495) are scored. No window contains an attack row.

**Consistency checks (all as reported in the JSON):**

- The same provider over the combined benign + attack stream gives an identical score at every row below 2,496 (max absolute difference 0.0).
- It reproduces the scores quoted in earlier notes to within 0.0008: row 2411 0.2534 (quoted 0.253), 2412 0.3105 (0.3105), 2491 0.3226 (0.323), and the first attack rows 2496-2499 0.3055 / 0.4707 / 0.6456 / 0.7882 (0.306 / 0.471 / 0.646 / 0.788).
- Every one of the 2,496 rows of the span has a benign `Attack_type` in the raw CSV (0 rows with another type): 2,270 `Thing_Speak` rows (stream rows 0-2269) then 226 `Wipro_bulb` rows (2270-2495).

## Results

Threat score of the 2,433 purely benign windows:

| min | mean | p90 | p99 | max |
|---|---|---|---|---|
| 0.0421 | 0.0767 | 0.0912 | 0.1742 | 0.4656 (row 1676) |

| threshold | windows at or above | share | where |
|---|---|---|---|
| >= 0.25 | 11 | 0.45 % | 3 separate runs: rows 1671-1678 (8 windows), rows 2411-2412 (2), row 2491 (1) |
| >= 0.40 | 1 | 0.04 % | row 1676 (0.4656) |

By position (10 equal bins over the scored rows), windows at or above 0.25 per bin: 0 in the first six bins (rows 63-1521), 8 in rows 1522-1765, 0 in rows 1766-2251, 3 in rows 2252-2495. The only window at or above 0.40 is in rows 1522-1765, about 820 rows before the end of the span (the splice). Windows at or above 0.25 within the last 64 rows of the span: 1; within the last 256 rows: 3; before the last 256 rows: 8.

Label composition of the high windows (from the raw CSV `Attack_type`):

| run | peak row (score) | rows in the peak window |
|---|---|---|
| 1671-1678 | 1676 (0.4656) | 64 x `Thing_Speak` |
| 2411-2412 | 2412 (0.3105) | 64 x `Wipro_bulb` |
| 2491 | 2491 (0.3226) | 64 x `Wipro_bulb` |

Mean score by the `Attack_type` of the window's last row: `Thing_Speak` 0.0759 (max 0.4656), `Wipro_bulb` 0.0839 (max 0.3226).

**The windows behind T7's / T12's early ELEVATED** (rows 2411, 2412, 2488-2491): window rows 2348-2411, 2349-2412, 2425-2488, 2426-2489, 2427-2490, 2428-2491. Each contains **0 attack rows** by stream index (all are below the splice at row 2496) and **0 rows with a non-benign `Attack_type`**. Scores 0.2534, 0.3105, 0.1362, 0.1834, 0.2372, 0.3226. Only 2411, 2412 and 2491 reach 0.25; the rows 2488-2490 are the rise towards it.

## Conclusion

*Interpretation (not a measured fact):* **these are genuine benign false positives of the LSTM, not a splice artifact.** Reasons from the numbers above: (1) no window in this analysis touches the splice or any attack row, so the splice cannot be what pushes them up; (2) the highest benign score in the whole span (0.4656) is in the middle of the `Thing_Speak` part, about 820 rows before the splice, and 8 of the 11 windows at or above 0.25 are more than 256 rows from it; (3) the same pattern (a short burst scoring 0.25-0.47 on windows of pure benign device traffic) appears in both benign device types.

*What is true in T7's remark:* the high-scoring benign windows are rare (11 of 2,433, 0.45 %, in three bursts), so they are not "spread throughout" either; they are sparse and clustered. Three of the 11, the ones T7 and T12 hit, happen to sit in the last 226 rows of the span, which is why they land near the splice in the combined stream. The splice only decides *when* they are seen in a transition episode, not whether they score high. Why those particular windows score high (which of the 64 rows or which features drive it) was not investigated here.

Consequence for earlier results *(judgement)*: the T12 statement that every HIGH threshold at or below 0.306 also fires on benign rows is a property of the model on this benign span, not of the splice construction. This analysis does not change any stored number.

## Limitations

- One dataset (RT-IoT2022), one held-out benign span of 2,496 rows from two device types, so "throughout" means "across this span". The 11 high windows come from 3 bursts, so there are effectively 3 independent events, not 11.
- Row labels are the project's reasoned benign/attack split (`BENIGN_ATTACK_TYPES`), not a verified one; "benign" here means that label.
- Only windows made of benign rows are scored; the cold-start windows (rows 0-62) are not.
