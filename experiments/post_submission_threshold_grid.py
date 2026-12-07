"""
experiments/post_submission_threshold_grid.py

POST-SUBMISSION (7 Dec 2026). NOT part of the submitted report or paper;
the report's numbers are frozen and unchanged by this script.

What it measures (evaluation only -- nothing is trained, no checkpoint is
written, no attack sweep):
  A. `StaticThresholdPolicy(t)` for t in {0.95, 0.99, 1.0} on S1 and S3
     (t = 0.9 is the Step 1 gate value, recorded from the gate itself).
  B. Equivalence check: `AlwaysPQCPolicy` vs `StaticThresholdPolicy(1.0)`
     (per-seed rewards identical? mean == -16,939.03 to 2 decimals?).
  C. `ReuseThenThresholdPolicy(t)` (defined in this file only): REUSE if
     legal, else `StaticThresholdPolicy(t)`; t in {0.1, ..., 1.0}; best t by
     mean total_reward (the report's tuning rule).
  The tuned threshold over the extended plain-threshold grid {0.1..1.0}
  uses t = 0.1-0.8 read (read-only) from scratchpad/phase4b_gate_w3_results.json
  ("from the Gate W3 log, not re-run"), t = 0.9 from the Step 1 gate, and
  0.95 / 0.99 / 1.0 measured here.

Setup is exactly experiments/remeasure_baselines.py's: S1 -> default config,
S3 -> configs/scenarios/s3_degradation.yaml, eval seeds 900-907, real
RTIoT2022 replay forecaster. Its helpers are imported; its main() is never
called. The Step 1 gate (StaticThresholdPolicy(0.9) must reproduce the Gate
W3 reference) runs first; on failure only
docs/post_submission_threshold_grid_STEP1_FAILED.json is written (exit 2).

Run (from the repo root):
    python -m experiments.post_submission_threshold_grid
    python -m experiments.post_submission_threshold_grid --step1-only   # gate + timing, writes nothing

Reads, but never writes, existing result files. Writes only
docs/post_submission_threshold_grid_results.json; refuses (exit 3) if that
file already exists. Exit codes: 0 ok, 2 gate failed, 3 refused / missing input.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from agents.baselines import AlwaysPQCPolicy, StaticThresholdPolicy
from env.contracts import Action, ActionMask, StateDict
from experiments.remeasure_baselines import (
    DQN_PUBLISHED,
    EVAL_SEEDS,
    LSTM_CHECKPOINT,
    SCENARIOS,
    _evaluate,
    replay_provider_factory,
    step1_reference_check,
)
from experiments.train import load_full_config

_REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_PATH = _REPO_ROOT / "docs" / "post_submission_threshold_grid_results.json"
STEP1_FAILED_PATH = _REPO_ROOT / "docs" / "post_submission_threshold_grid_STEP1_FAILED.json"
GATE_W3_PATH = _REPO_ROOT / "scratchpad" / "phase4b_gate_w3_results.json"
CSV_PATH = _REPO_ROOT / "data" / "raw" / "rt_iot2022" / "RT_IOT2022.csv"

LABEL = "POST-SUBMISSION (2026-12-07): not part of the submitted report or paper"
COMMAND = "python -m experiments.post_submission_threshold_grid"

EXTENDED_T = [0.95, 0.99, 1.0]
REUSE_AWARE_T = [round(0.1 * i, 1) for i in range(1, 11)]  # 0.1 .. 1.0
ALWAYS_PQC_S1_S3_REFERENCE = -16939.03  # docs/baselines_remeasured.md (Always-PQC, both scenarios)
REUSE_FIRST_REFERENCE = -5062.76  # docs/baselines_remeasured.md (Reuse-first, both scenarios)


class ReuseThenThresholdPolicy:
    """REUSE whenever the mask allows it, else the static-threshold rule.

    Legality is inherited from the mask: it only ever returns an action
    whose mask entry is True (REUSE is checked; the fallback is
    StaticThresholdPolicy, which only returns legal actions)."""

    def __init__(self, pool_fill_threshold: float) -> None:
        self.inner = StaticThresholdPolicy(pool_fill_threshold)

    def act(self, state: StateDict, mask: ActionMask) -> Action:
        if mask[int(Action.REUSE)]:
            return Action.REUSE
        return self.inner.act(state, mask)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=_REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()


def _ratio(summary: dict[str, Any], scenario: str) -> float:
    return summary["total_reward_mean"] / DQN_PUBLISHED[scenario]


def _eval_with_ratio(policy: Any, scenario: str, config: dict[str, Any], factory) -> dict[str, Any]:
    row = _evaluate(policy, scenario, config, factory)
    row["cost_ratio_vs_published_masked_dqn"] = _ratio(row, scenario)
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--step1-only", action="store_true", help="run only the Step 1 gate, print its duration, write nothing")
    args = parser.parse_args()

    start_dt = datetime.now(timezone.utc)
    started = time.time()

    for needed in (Path(LSTM_CHECKPOINT), CSV_PATH, GATE_W3_PATH):
        if not needed.exists():
            print(f"MISSING required file: {needed}", file=sys.stderr)
            return 3
    if not args.step1_only and RESULTS_PATH.exists():
        print(f"REFUSING to run: {RESULTS_PATH} already exists (nothing written).", file=sys.stderr)
        return 3

    configs = {s: (load_full_config(p) if p else load_full_config()) for s, p in SCENARIOS.items()}
    factory = replay_provider_factory()

    t0 = time.time()
    step1 = step1_reference_check(configs, factory)
    step1_seconds = time.time() - t0
    print(f"[gate] duration {step1_seconds:.1f}s for 2 evaluations (~{step1_seconds / 2:.1f}s each)")

    if args.step1_only:
        print(f"[gate] all_match={step1['all_match']}; estimated full run (30 evaluations) = {step1_seconds / 2 * 30:.0f}s")
        return 0 if step1["all_match"] else 2

    if not step1["all_match"]:
        print("STEP 1 FAILED: reference not reproduced; refusing to measure anything else.", file=sys.stderr)
        STEP1_FAILED_PATH.write_text(json.dumps({"label": LABEL, "step1": step1, "status": "STEP1_FAILED"}, indent=2))
        return 2

    with open(GATE_W3_PATH, "r", encoding="utf-8") as f:
        gate_w3 = json.load(f)

    scenarios_out: dict[str, Any] = {}
    for scenario, config in configs.items():
        sc: dict[str, Any] = {}

        # A. extended plain-threshold grid
        sc["static_threshold_extended"] = {
            str(t): _eval_with_ratio(StaticThresholdPolicy(t), scenario, config, factory) for t in EXTENDED_T
        }
        # t = 0.9: value recorded from the Step 1 gate itself (same evaluation, not repeated)
        g = step1[scenario]["measured_total_reward_mean"]
        sc["static_threshold_t0.9_from_step1_gate"] = {
            "total_reward_mean": g,
            "cost_ratio_vs_published_masked_dqn": g / DQN_PUBLISHED[scenario],
        }

        # B. equivalence check
        pqc = _eval_with_ratio(AlwaysPQCPolicy(), scenario, config, factory)
        sc["always_pqc"] = pqc
        t1 = sc["static_threshold_extended"]["1.0"]
        sc["equivalence_check_t1_vs_always_pqc"] = {
            "per_seed_rewards_identical": t1["total_reward_per_seed"] == pqc["total_reward_per_seed"],
            "action_counts_identical": t1["action_counts_per_episode_mean"] == pqc["action_counts_per_episode_mean"],
            "static_t1_mean": t1["total_reward_mean"],
            "always_pqc_mean": pqc["total_reward_mean"],
            "always_pqc_mean_equals_reference_to_2dp": round(pqc["total_reward_mean"], 2) == ALWAYS_PQC_S1_S3_REFERENCE,
            "reference_always_pqc_from_baselines_remeasured_md": ALWAYS_PQC_S1_S3_REFERENCE,
        }

        # C. reuse-aware threshold, every t
        sc["reuse_then_threshold"] = {
            str(t): _eval_with_ratio(ReuseThenThresholdPolicy(t), scenario, config, factory) for t in REUSE_AWARE_T
        }
        best_t = max(REUSE_AWARE_T, key=lambda t: sc["reuse_then_threshold"][str(t)]["total_reward_mean"])
        sc["reuse_then_threshold_best_t"] = best_t
        sc["reuse_then_threshold_best"] = sc["reuse_then_threshold"][str(best_t)]

        # tuned plain threshold over the EXTENDED grid {0.1 .. 1.0}
        grid: dict[str, dict[str, Any]] = {}
        for k, v in gate_w3[scenario]["grid_scores"].items():
            grid[k] = {"total_reward_mean": v, "source": "from the Gate W3 log, not re-run"}
        grid["0.9"] = {"total_reward_mean": g, "source": "Step 1 gate, measured in this run"}
        for t in EXTENDED_T:
            grid[str(t)] = {
                "total_reward_mean": sc["static_threshold_extended"][str(t)]["total_reward_mean"],
                "source": "measured in this run",
            }
        best_plain_t = max(grid, key=lambda k: grid[k]["total_reward_mean"])
        for k in grid:
            grid[k]["cost_ratio_vs_published_masked_dqn"] = grid[k]["total_reward_mean"] / DQN_PUBLISHED[scenario]
        sc["extended_grid_plain_threshold"] = grid
        sc["extended_grid_plain_threshold_best_t"] = float(best_plain_t)
        sc["extended_grid_plain_threshold_best_total_reward_mean"] = grid[best_plain_t]["total_reward_mean"]

        scenarios_out[scenario] = sc
        print(f"[{scenario}] done (elapsed {time.time() - started:.0f}s)")
        print(f"  plain-threshold best t over extended grid = {best_plain_t}  reward={grid[best_plain_t]['total_reward_mean']:.2f}")
        for t in EXTENDED_T:
            r = sc["static_threshold_extended"][str(t)]
            print(f"  static t={t:<5} reward={r['total_reward_mean']:>11.2f}  x_dqn={r['cost_ratio_vs_published_masked_dqn']:.2f}")
        print(f"  always_pqc    reward={pqc['total_reward_mean']:>11.2f}  x_dqn={pqc['cost_ratio_vs_published_masked_dqn']:.2f}  "
              f"equal_to_t1_per_seed={sc['equivalence_check_t1_vs_always_pqc']['per_seed_rewards_identical']}")
        for t in REUSE_AWARE_T:
            r = sc["reuse_then_threshold"][str(t)]
            print(f"  reuse+thr t={t:<4} reward={r['total_reward_mean']:>11.2f}  x_dqn={r['cost_ratio_vs_published_masked_dqn']:.2f}")
        print(f"  reuse+thr best t = {best_t}")

    end_dt = datetime.now(timezone.utc)
    status_porcelain = _git("status", "--porcelain")
    script_path = Path(__file__).resolve()
    scenario_configs = {s: (p if p else "configs/default.yaml (load_full_config() default)") for s, p in SCENARIOS.items()}
    hash_targets = {
        "checkpoints/lstm_threat_forecaster.pt": Path(LSTM_CHECKPOINT),
        "data/raw/rt_iot2022/RT_IOT2022.csv": CSV_PATH,
        "configs/default.yaml": _REPO_ROOT / "configs" / "default.yaml",
        "configs/scenarios/s3_degradation.yaml": _REPO_ROOT / "configs" / "scenarios" / "s3_degradation.yaml",
        "experiments/post_submission_threshold_grid.py": script_path,
        "experiments/remeasure_baselines.py": _REPO_ROOT / "experiments" / "remeasure_baselines.py",
        "agents/baselines.py": _REPO_ROOT / "agents" / "baselines.py",
        "scratchpad/phase4b_gate_w3_results.json": GATE_W3_PATH,
    }
    payload = {
        "label": LABEL,
        "provenance": {
            "command": COMMAND,
            "git_branch": _git("branch", "--show-current"),
            "git_head_commit": _git("rev-parse", "HEAD"),
            "working_tree_clean": status_porcelain == "",
            "git_status_porcelain": status_porcelain,
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "eval_seeds": EVAL_SEEDS,
            "scenario_config_paths": scenario_configs,
            "sha256": {name: _sha256(p) for name, p in hash_targets.items()},
            "start_time_utc": start_dt.isoformat(),
            "end_time_utc": end_dt.isoformat(),
            "duration_seconds": time.time() - started,
        },
        "published_masked_dqn_total_reward": DQN_PUBLISHED,
        "reuse_first_reference_from_baselines_remeasured_md": REUSE_FIRST_REFERENCE,
        "ratio_definition": "policy total_reward_mean / published masked-DQN pooled total_reward (both negative; >1 means costlier than the DQN)",
        "step1": step1,
        "scenarios": scenarios_out,
    }
    RESULTS_PATH.write_text(json.dumps(payload, indent=2))
    print(f"Wrote {RESULTS_PATH}  (elapsed {time.time() - started:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
