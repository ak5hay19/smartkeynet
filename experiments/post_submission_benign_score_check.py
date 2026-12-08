"""
experiments/post_submission_benign_score_check.py  (T16, Item 4)

POST-SUBMISSION WORK on branch `dev`. READ-ONLY ANALYSIS: no training, no environment episode, nothing is
written except docs/post_submission_benign_score_check_results.json.

Question: T7 called the early ELEVATED on benign rows near the benign->attack splice "likely a splice
artifact"; T12 then found benign rows scoring 0.31-0.32 (replay row 2412: 0.3105; row 2491: 0.323), above the
first attack row (0.306). Do high-scoring purely-benign windows appear only next to the splice, or throughout?

Method: the LSTM threat score of every 64-row window made only of benign held-out rows, from the same provider
code the environment uses, imported and not reimplemented: `RTIoT2022ReplayProvider` (checkpoint
checkpoints/lstm_threat_forecaster.pt, its own persisted scaler, its own warm start) on the benign held-out rows
(`held_out_replay_rows().benign_features`, 2,496 rows). Started at offset = window, the warm start fills the
buffer with the 64 real rows before it, so the first score is the window of rows 0..63 and each `update()` slides
the window by one row. The score "at row r" is the score after consuming row r, i.e. the window of rows
r-63..r -- the same convention as T7 (row index = _replay_pos - 1 at the decision).

Consistency checks (reported, not assumed): (1) the same provider over the combined benign+attack stream gives the
identical score at every row < 2496; (2) it reproduces the stored T7/T12 scores at rows 2411, 2412, 2491 and the
first attack rows 2496-2499; (3) every row of every scored window carries a benign `Attack_type` in the raw CSV.

Usage (repo root):  python -m experiments.post_submission_benign_score_check
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from env.contracts import ForecastObservation
from forecaster.rt_iot_features import BENIGN_ATTACK_TYPES, LABEL_COLUMN, load_rt_iot2022
from forecaster.rt_iot_replay import DEFAULT_CSV, RTIoT2022ReplayProvider, held_out_replay_rows

REPO = Path(__file__).resolve().parent.parent
LSTM_CKPT = REPO / "checkpoints" / "lstm_threat_forecaster.pt"
HASHES = REPO / "docs" / "checkpoints_sha256.txt"
OUT = REPO / "docs" / "post_submission_benign_score_check_results.json"

THRESHOLDS = (0.25, 0.40)
# Scores quoted in earlier notes (docs/post_submission_posture_rule.md, post_submission_real_transition.md).
QUOTED = {2411: 0.253, 2412: 0.3105, 2488: 0.137, 2489: 0.183, 2490: 0.237, 2491: 0.323, 2496: 0.306, 2497: 0.471, 2498: 0.646, 2499: 0.788}
EARLY_ELEVATED_ROWS = (2411, 2412, 2488, 2489, 2490, 2491)  # benign rows near the splice that T7/T12 flagged


def _obs() -> ForecastObservation:
    return ForecastObservation(qber=0.0, skr=0.0, pool_fill=0.0, arrivals_per_class=[0, 0, 0, 0], hybrid_serves=0, threat_features=[])


def score_stream(features: np.ndarray, window: int, last_row: int) -> dict[int, float]:
    """Score after consuming each row r = window-1 .. last_row (window rows r-window+1..r)."""
    prov = RTIoT2022ReplayProvider(str(LSTM_CKPT), features, start_offset=window)
    out = {window - 1: float(prov.get_threat_forecast().threat_score)}  # warm-started buffer = rows 0..window-1
    for r in range(window, last_row + 1):
        prov.update(_obs())
        out[r] = float(prov.get_threat_forecast().threat_score)
    return out


def runs_at_or_above(rows: list[int]) -> list[dict]:
    """Maximal runs of consecutive row indices."""
    runs, start, prev = [], None, None
    for r in rows:
        if start is None:
            start = prev = r
        elif r == prev + 1:
            prev = r
        else:
            runs.append((start, prev))
            start = prev = r
    if start is not None:
        runs.append((start, prev))
    return [{"first_row": a, "last_row": b, "n_windows": b - a + 1} for a, b in runs]


def main() -> int:
    for line in HASHES.read_text().splitlines():
        if "checkpoints/lstm_threat_forecaster.pt" in line:
            expected = line.split()[0]
            actual = hashlib.sha256(LSTM_CKPT.read_bytes()).hexdigest()
            if actual != expected:
                print("STOP: lstm checkpoint hash mismatch")
                return 4
            break
    else:
        print("STOP: lstm checkpoint hash not listed")
        return 4

    held = held_out_replay_rows()
    window = int(held.window)
    benign = held.benign_features
    attack = held.attack_features
    n_benign = len(benign)

    scores = score_stream(benign, window, n_benign - 1)
    rows_sorted = sorted(scores)
    s = np.array([scores[r] for r in rows_sorted])

    # (1) combined-stream consistency and (2) quoted-score reproduction
    combined = np.concatenate([benign, attack], axis=0)
    comb_scores = score_stream(combined, window, n_benign + 3)
    max_abs_diff = max(abs(comb_scores[r] - scores[r]) for r in rows_sorted)
    quoted_check = {str(r): {"quoted": q, "measured": round(comb_scores[r], 4), "abs_diff": round(abs(comb_scores[r] - q), 4)} for r, q in QUOTED.items()}

    # (3) raw per-row labels of every row used
    df = load_rt_iot2022(DEFAULT_CSV)
    lo, hi = held.benign_row_range
    labels = df[LABEL_COLUMN].iloc[lo:hi].astype(str)
    all_benign_labelled = bool(labels.isin(BENIGN_ATTACK_TYPES).all())
    n_rows_not_benign = int((~labels.isin(BENIGN_ATTACK_TYPES)).sum())

    # position of high scores
    result_by_thr = {}
    for thr in THRESHOLDS:
        hi_rows = [r for r in rows_sorted if scores[r] >= thr]
        result_by_thr[str(thr)] = {
            "n_windows": len(hi_rows),
            "share": len(hi_rows) / len(rows_sorted),
            "runs": runs_at_or_above(hi_rows),
            "n_in_last_64_rows_of_span": sum(1 for r in hi_rows if r >= n_benign - window),
            "n_in_last_256_rows_of_span": sum(1 for r in hi_rows if r >= n_benign - 4 * window),
            "n_before_last_256_rows": sum(1 for r in hi_rows if r < n_benign - 4 * window),
            "rows": hi_rows if len(hi_rows) <= 200 else None,
        }

    # distribution by position (10 equal bins over the scored rows)
    edges = np.linspace(rows_sorted[0], rows_sorted[-1] + 1, 11)
    bins = []
    for i in range(10):
        sel = [scores[r] for r in rows_sorted if edges[i] <= r < edges[i + 1]]
        bins.append(
            {
                "rows": [int(edges[i]), int(edges[i + 1]) - 1],
                "n": len(sel),
                "max": round(max(sel), 4),
                "mean": round(float(np.mean(sel)), 4),
                "n_ge_0.25": sum(1 for x in sel if x >= 0.25),
                "n_ge_0.40": sum(1 for x in sel if x >= 0.40),
            }
        )

    early = {
        str(r): {
            "score": round(scores[r], 4),
            "window_rows": [r - window + 1, r],
            "n_attack_rows_in_window_by_stream_index": int(sum(1 for i in range(r - window + 1, r + 1) if i >= n_benign)),
            "n_non_benign_Attack_type_rows_in_window": int((~labels.iloc[r - window + 1 : r + 1].isin(BENIGN_ATTACK_TYPES)).sum()),
        }
        for r in EARLY_ELEVATED_ROWS
    }

    # label composition: which benign Attack_type rows make up the high-scoring windows vs the whole span
    span_mix = {str(k): int(v) for k, v in labels.value_counts().items()}

    def window_mix(r: int) -> dict[str, int]:
        return {str(k): int(v) for k, v in labels.iloc[r - window + 1 : r + 1].value_counts().items()}

    high_runs = runs_at_or_above([r for r in rows_sorted if scores[r] >= THRESHOLDS[0]])
    composition = {
        "whole_benign_span_rows_by_Attack_type": span_mix,
        "high_runs": [
            {
                **run,
                "peak_row": max(range(run["first_row"], run["last_row"] + 1), key=lambda r: scores[r]),
                "peak_score": round(max(scores[r] for r in range(run["first_row"], run["last_row"] + 1)), 4),
                "peak_window_rows_by_Attack_type": window_mix(max(range(run["first_row"], run["last_row"] + 1), key=lambda r: scores[r])),
                "peak_row_own_Attack_type": str(labels.iloc[max(range(run["first_row"], run["last_row"] + 1), key=lambda r: scores[r])]),
            }
            for run in high_runs
        ],
        "mean_score_by_Attack_type_of_window_last_row": {
            k: round(float(np.mean([scores[r] for r in rows_sorted if labels.iloc[r] == k])), 4) for k in span_mix
        },
        "max_score_by_Attack_type_of_window_last_row": {
            k: round(float(np.max([scores[r] for r in rows_sorted if labels.iloc[r] == k])), 4) for k in span_mix
        },
    }

    top = sorted(rows_sorted, key=lambda r: -scores[r])[:10]
    payload = {
        "label": "POST-SUBMISSION WORK (T16 item 4), branch dev - analysis only, nothing trained or written but this file",
        "provider": "forecaster.rt_iot_replay.RTIoT2022ReplayProvider on checkpoints/lstm_threat_forecaster.pt (hash checked against docs/checkpoints_sha256.txt)",
        "window": window,
        "benign_rows": n_benign,
        "benign_row_range_in_csv": [int(lo), int(hi)],
        "n_windows_scored": len(rows_sorted),
        "scored_rows": [rows_sorted[0], rows_sorted[-1]],
        "benign_span_is_single_contiguous_run": "held_out_replay_rows docstring: exactly one contiguous held-out span per class",
        "score_distribution": {
            "min": float(s.min()),
            "mean": float(s.mean()),
            "p90": float(np.percentile(s, 90)),
            "p99": float(np.percentile(s, 99)),
            "max": float(s.max()),
            "argmax_row": int(rows_sorted[int(s.argmax())]),
        },
        "at_or_above": result_by_thr,
        "by_position_bins": bins,
        "top10_rows": [{"row": int(r), "score": round(scores[r], 4)} for r in top],
        "early_elevated_windows": early,
        "label_composition": composition,
        "consistency": {
            "combined_stream_vs_benign_only_max_abs_diff_rows_lt_2496": max_abs_diff,
            "quoted_vs_measured": quoted_check,
            "all_rows_of_benign_span_have_benign_Attack_type_in_csv": all_benign_labelled,
            "n_csv_rows_in_span_not_benign_Attack_type": n_rows_not_benign,
        },
    }
    OUT.write_text(json.dumps(payload, indent=1))
    print(json.dumps({k: payload[k] for k in ("n_windows_scored", "score_distribution")}, indent=1))
    for thr in THRESHOLDS:
        r = result_by_thr[str(thr)]
        print(thr, r["n_windows"], r["n_in_last_64_rows_of_span"], r["n_in_last_256_rows_of_span"], r["runs"][:12])
    print("combined vs benign max diff", max_abs_diff)
    print("quoted", quoted_check)
    print("labels benign:", all_benign_labelled, n_rows_not_benign)
    print("composition", json.dumps(composition, indent=1))
    print("early", early)
    print("bins", bins)
    return 0


if __name__ == "__main__":
    sys.exit(main())
