"""
experiments/post_submission_retrain_profiles.py

POST-SUBMISSION (8 Dec 2026). NOT part of the submitted report or paper; the report's numbers
are frozen and unchanged by this script. THIS SCRIPT TRAINS NEW CHECKPOINTS (it is the only
post-submission script that does); it never overwrites an existing checkpoint.

What it trains. The masked DQN, on S1 and S3, training seeds 1, 4, 7, 75,000 steps each
(6 runs), with the Phase 4b recipe (experiments/phase4b_train_all.py) reproduced exactly:
  * train() from experiments/train.py, config = load_full_config() (S1: configs/default.yaml;
    S3: configs/scenarios/s3_degradation.yaml), training_overrides = {total_steps: 75000,
    eval_every: 75000 (final snapshot only), seed, checkpoint_path},
  * forecast_provider_factory = replay_provider_factory() (RTIoT2022ReplayProvider on the real
    held-out benign-then-attack rows, start offset = episode seed), imported from
    experiments/phase4b_common.py (the committed copy of scratchpad/phase4b_common.py; the two
    differ only in line endings).
The ONLY change to the configs is two keys (post-submission fixes 2a + 2b):
    tenant_profiles_path: configs/tenant_profiles/india_sectors.yaml
    hybrid_mandatory_mode: from_floor
(floor table: default / `report`; no floor_table_path key). No soft-reward agent, no S2, no
hyperparameter change.

Why. T8 (docs/post_submission_tenant_profiles.md) found the published DQN, trained on the random
per-request stream, costs only ~1.06x reuse-first under real attack traffic with named tenant
profiles and floor-derived hybrid_mandatory. Question: does a DQN trained on that realistic
setup close or reverse the gap?

Targets (the driver refuses to start if any exists, or if the train log exists):
    checkpoints/post_submission/profiles_dqn_s1_seed{1,4,7}.pt
    checkpoints/post_submission/profiles_s3_masked_seed{1,4,7}.pt
Writes docs/post_submission_dqn_retrain_profiles_train_log.json (per run: scenario, seed, steps,
config keys, checkpoint path, duration, reward-window averages, checkpoint SHA-256; plus provenance).

Run (from the repo root):
    python -m experiments.post_submission_retrain_profiles --pilot   # 2,000 steps, S1 seed 1; checkpoint to
                                                                      # capstone_docs/claude_code_prompts/T9_work/pilot.pt; no log
    python -m experiments.post_submission_retrain_profiles           # all 6 runs
    python -m experiments.post_submission_retrain_profiles --only S3 4   # resume one run (still refuses to overwrite)

Exit codes: 0 ok, 3 refused (a target / log / pilot file already exists, or a required input is missing).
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

from experiments.phase4b_common import LSTM_CHECKPOINT, replay_provider_factory
from experiments.train import load_full_config, train

_REPO_ROOT = Path(__file__).resolve().parent.parent
LOG_PATH = _REPO_ROOT / "docs" / "post_submission_dqn_retrain_profiles_train_log.json"
CSV_PATH = _REPO_ROOT / "data" / "raw" / "rt_iot2022" / "RT_IOT2022.csv"
PILOT_PATH = Path(r"C:\Placements\capstone_docs\claude_code_prompts\T9_work\pilot.pt")

LABEL = "POST-SUBMISSION (2026-12-08): not part of the submitted report or paper"
COMMAND = "python -m experiments.post_submission_retrain_profiles"

PROFILES_PATH = "configs/tenant_profiles/india_sectors.yaml"
EXTRA_CONFIG_KEYS: dict[str, str] = {"tenant_profiles_path": PROFILES_PATH, "hybrid_mandatory_mode": "from_floor"}

SEEDS = [1, 4, 7]
STEPS = 75_000
PILOT_STEPS = 2_000

# scenario -> (base config path or None for configs/default.yaml, checkpoint filename format)
SCENARIOS: dict[str, tuple[str | None, str]] = {
    "S1": (None, "profiles_dqn_s1_seed{seed}.pt"),
    "S3": ("configs/scenarios/s3_degradation.yaml", "profiles_s3_masked_seed{seed}.pt"),
}
CKPT_DIR_REL = "checkpoints/post_submission"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=_REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()


def target_rel(scenario: str, seed: int) -> str:
    return f"{CKPT_DIR_REL}/{SCENARIOS[scenario][1].format(seed=seed)}"


def all_runs() -> list[tuple[str, int]]:
    return [(sc, s) for sc in SCENARIOS for s in SEEDS]


def build_config(scenario: str) -> dict[str, Any]:
    path = SCENARIOS[scenario][0]
    cfg = load_full_config(path) if path else load_full_config()
    for k in EXTRA_CONFIG_KEYS:
        assert k not in cfg, f"{k} unexpectedly already in the base {scenario} config"
    cfg = {**cfg, **EXTRA_CONFIG_KEYS}
    return cfg


def train_one(scenario: str, seed: int, steps: int, checkpoint_path: str) -> tuple[float, list[float]]:
    """The Phase 4b run_one(), with the extra config keys. Returns (seconds, reward_window_avgs)."""
    cfg = build_config(scenario)
    overrides = {
        "total_steps": steps,
        "eval_every": steps,  # suppress mid-run snapshots, as Phase 4b did
        "seed": seed,
        "checkpoint_path": checkpoint_path,
    }
    t0 = time.time()
    _agent, record = train(
        cfg, training_overrides=overrides, scenario=scenario, forecast_provider_factory=replay_provider_factory()
    )
    return time.time() - t0, list(record.reward_window_avgs)


def provenance(start_dt: datetime) -> dict[str, Any]:
    status = _git("status", "--porcelain")
    hash_targets: dict[str, Path] = {
        "configs/default.yaml": _REPO_ROOT / "configs" / "default.yaml",
        "configs/scenarios/s3_degradation.yaml": _REPO_ROOT / "configs" / "scenarios" / "s3_degradation.yaml",
        PROFILES_PATH: _REPO_ROOT / PROFILES_PATH,
        "data/raw/rt_iot2022/RT_IOT2022.csv": CSV_PATH,
        "checkpoints/lstm_threat_forecaster.pt": Path(LSTM_CHECKPOINT),
        "experiments/post_submission_retrain_profiles.py": Path(__file__).resolve(),
        "experiments/train.py": _REPO_ROOT / "experiments" / "train.py",
        "experiments/phase4b_common.py": _REPO_ROOT / "experiments" / "phase4b_common.py",
    }
    return {
        "command": " ".join([COMMAND, *sys.argv[1:]]),
        "git_branch": _git("branch", "--show-current"),
        "git_head_commit": _git("rev-parse", "HEAD"),
        "working_tree_clean": status == "",
        "git_status_porcelain": status,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "start_time_utc": start_dt.isoformat(),
        "sha256": {name: _sha256(p) for name, p in hash_targets.items()},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pilot", action="store_true", help="one S1 seed-1 run of 2,000 steps -> T9_work/pilot.pt; print duration; no log")
    parser.add_argument("--only", nargs=2, metavar=("SCENARIO", "SEED"), help="train a single run (S1|S3 and 1|4|7); still refuses to overwrite")
    args = parser.parse_args()

    for needed in [CSV_PATH, Path(LSTM_CHECKPOINT), _REPO_ROOT / PROFILES_PATH]:
        if not needed.exists():
            print(f"MISSING required file: {needed}", file=sys.stderr)
            return 3

    if args.pilot:
        if PILOT_PATH.exists():
            print(f"REFUSING: pilot checkpoint {PILOT_PATH} already exists.", file=sys.stderr)
            return 3
        print(f"[pilot] S1 seed 1, {PILOT_STEPS} steps, config keys {EXTRA_CONFIG_KEYS}")
        secs, avgs = train_one("S1", 1, PILOT_STEPS, str(PILOT_PATH))
        print(f"[pilot] done in {secs:.1f}s ({secs / PILOT_STEPS * 1000:.2f} ms/step) reward_window_avgs={avgs}")
        est = secs / PILOT_STEPS * STEPS * len(all_runs())
        print(f"[pilot] linear estimate for {len(all_runs())} x {STEPS} steps: {est:.0f}s = {est / 60:.1f} min "
              f"(pilot includes one fixed-size final eval snapshot, so this slightly over-estimates)")
        return 0

    if args.only:
        sc, seed = args.only[0], int(args.only[1])
        if sc not in SCENARIOS or seed not in SEEDS:
            print(f"--only expects SCENARIO in {list(SCENARIOS)} and SEED in {SEEDS}", file=sys.stderr)
            return 3
        runs = [(sc, seed)]
    else:
        runs = all_runs()
        if LOG_PATH.exists():
            print(f"REFUSING: {LOG_PATH} already exists (use --only to add a missing run).", file=sys.stderr)
            return 3

    existing = [target_rel(sc, s) for sc, s in all_runs() if (_REPO_ROOT / target_rel(sc, s)).exists()]
    blocked = [t for t in existing if (args.only is None) or t in [target_rel(*r) for r in runs]]
    if blocked:
        print("REFUSING to start: target checkpoint(s) already exist (nothing written):\n  " + "\n  ".join(blocked), file=sys.stderr)
        return 3

    start_dt = datetime.now(timezone.utc)
    t_all = time.time()
    if args.only and LOG_PATH.exists():
        log = json.loads(LOG_PATH.read_text(encoding="utf-8"))
        log["provenance_additional_runs"] = log.get("provenance_additional_runs", []) + [provenance(start_dt)]
    else:
        log = {
            "label": LABEL,
            "description": "Masked DQN retrained on tenant profiles + floor-derived hybrid_mandatory; Phase 4b recipe, only the two config keys changed.",
            "provenance": provenance(start_dt),
            "recipe": {
                "function": "experiments.train.train",
                "training_overrides": {"total_steps": STEPS, "eval_every": STEPS, "seed": "<seed>", "checkpoint_path": "<target>"},
                "forecast_provider_factory": "experiments.phase4b_common.replay_provider_factory()  (RTIoT2022ReplayProvider, start_offset = episode seed)",
                "base_configs": {sc: (p or "configs/default.yaml") for sc, (p, _) in SCENARIOS.items()},
                "config_keys_added": EXTRA_CONFIG_KEYS,
                "floor_table": "default / report (no floor_table_path)",
                "seeds": SEEDS,
                "steps": STEPS,
                "reference": "experiments/phase4b_train_all.py; original durations in scratchpad/phase4b_train_log.json",
            },
            "runs": {},
        }

    for sc, seed in runs:
        rel = target_rel(sc, seed)
        print(f"[train] {sc} seed {seed}: {STEPS} steps -> {rel}", flush=True)
        secs, avgs = train_one(sc, seed, STEPS, rel)
        ckpt = _REPO_ROOT / rel
        entry = {
            "scenario": sc,
            "seed": seed,
            "steps": STEPS,
            "config_keys": EXTRA_CONFIG_KEYS,
            "checkpoint": rel,
            "seconds": round(secs, 1),
            "reward_window_avgs": avgs,
            "checkpoint_sha256": _sha256(ckpt),
        }
        log["runs"][f"{sc}_seed{seed}"] = entry
        log["total_seconds_this_invocation"] = round(time.time() - t_all, 1)
        LOG_PATH.write_text(json.dumps(log, indent=1), encoding="utf-8")
        print(f"[train] {sc} seed {seed} done in {secs:.1f}s | reward_window_avgs={avgs} | sha256={entry['checkpoint_sha256']}", flush=True)

    log["end_time_utc"] = datetime.now(timezone.utc).isoformat()
    log["total_seconds_this_invocation"] = round(time.time() - t_all, 1)
    LOG_PATH.write_text(json.dumps(log, indent=1), encoding="utf-8")
    print(f"ALL DONE in {time.time() - t_all:.0f}s; log -> {LOG_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
