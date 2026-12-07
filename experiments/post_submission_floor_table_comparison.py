"""
experiments/post_submission_floor_table_comparison.py

POST-SUBMISSION (8 Dec 2026). NOT part of the submitted report or paper;
the report's numbers are frozen and unchanged by this script.

Fix 1b, parts A + B. Evaluation only -- nothing is trained, no checkpoint
is written (checkpoints are loaded read-only, exactly as
experiments/remeasure_baselines.py::dqn_profile loads them).

  A. For every evaluation episode of S1, S2 and S3, record at every decision
     the threat score, the sensitivity class, the floor the environment
     showed the policy (`state["policy_floor"]`) and the action taken, via a
     transparent wrapper that never changes a decision. From these: the
     instantaneous posture (nearest of the anchors 0 / 0.5 / 1, boundaries
     0.25 and 0.75), the ratcheted posture (running maximum within the
     episode), the first decision at which each level is reached, threat
     score min / mean / max, and the 12-cell visit count
     (class x ratcheted posture). Consistency check: every recorded
     `policy_floor` must equal `table[(class, ratcheted posture)]` for the
     table in use; on any disagreement the script prints examples, writes
     nothing and exits 4.
  B. The same policies under four floor tables:
       report         the submitted table (no `floor_table_path`; built-in default)
       mosca          configs/floor_tables/mosca_table.yaml
       mosca_y0       configs/floor_tables/variants/mosca_y0.yaml
       mosca_z_plus5  configs/floor_tables/variants/mosca_z_plus5.yaml
     Policies: ReuseFirst, AlwaysPQC, StaticThreshold(0.9), AlwaysHybrid and
     the masked DQN (S1: checkpoints/dqn_s1_seed{1,4,7}.pt, S3:
     checkpoints/s3_masked_seed{1,4,7}.pt, pooled over the three as
     published; S2: checkpoints/dqn_s2.pt, one seed). The DQN checkpoints
     were trained under the `report` table; DQN numbers under any other
     table are that fixed policy evaluated under a different table.

Setup (imported, not restated): S1 -> configs/default.yaml, S3 ->
configs/scenarios/s3_degradation.yaml, forecaster
`experiments.remeasure_baselines.replay_provider_factory()`; S2 ->
configs/scenarios/s2_hndl.yaml, forecaster
`experiments.phase4b_common.lstm_provider_factory()` (bare
LSTMForecastProvider, wrapped to the one-argument factory shape exactly as
phase4b_train_all.py does). Eval seeds 900-907, 250 decisions per episode.

Reproduction gate (runs first): under `report`, S1 and S3 must reproduce the
published numbers to 2 decimals (docs/baselines_remeasured.md, report Table
8.1). On failure only docs/post_submission_floor_table_comparison_GATE_FAILED.json
is written and the exit status is 2. The gate evaluations are the
`report`-table S1/S3 evaluations and are reused, not repeated.

Run (from the repo root):
    python -m experiments.post_submission_floor_table_comparison
    python -m experiments.post_submission_floor_table_comparison --gate-only   # gate + timing, writes nothing

Reads (never writes) checkpoints, data/raw/rt_iot2022/RT_IOT2022.csv, configs
and docs/checkpoints_sha256.txt. Writes only
docs/post_submission_floor_table_comparison_results.json; refuses (exit 3) if
it already exists. Exit codes: 0 ok, 2 gate failed, 3 refused / missing input
or checkpoint hash mismatch, 4 policy_floor inconsistent with the table,
5 floor_violations != 0.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from agents.baselines import AlwaysHybridPolicy, AlwaysPQCPolicy, StaticThresholdPolicy
from agents.dqn import DQNAgent, flatten_state, load_dqn_config
from agents.reuse_first import ReuseFirstPolicy
from env.contracts import Action, SensitivityClass, ThreatPosture
from env.environment import SmartKeyNetEnv
from env.masking import _PLACEHOLDER_FLOOR_TABLE, load_floor_table
from experiments.harness import ScenarioResult, run_scenario
from experiments.phase4b_common import lstm_provider_factory
from experiments.remeasure_baselines import (
    DQN_CHECKPOINT_FMT,
    DQN_TRAIN_SEEDS,
    EPISODE_STEPS,
    EVAL_SEEDS,
    LSTM_CHECKPOINT,
    replay_provider_factory,
)
from experiments.train import GreedyDQNPolicy, load_full_config
from forecaster.rt_iot_replay import held_out_replay_rows

_REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_PATH = _REPO_ROOT / "docs" / "post_submission_floor_table_comparison_results.json"
GATE_FAILED_PATH = _REPO_ROOT / "docs" / "post_submission_floor_table_comparison_GATE_FAILED.json"
CHECKPOINT_HASHES_PATH = _REPO_ROOT / "docs" / "checkpoints_sha256.txt"
CSV_PATH = _REPO_ROOT / "data" / "raw" / "rt_iot2022" / "RT_IOT2022.csv"

LABEL = "POST-SUBMISSION (2026-12-08): not part of the submitted report or paper"
COMMAND = "python -m experiments.post_submission_floor_table_comparison"

SCENARIO_CONFIGS: dict[str, str | None] = {
    "S1": None,  # configs/default.yaml via load_full_config()
    "S2": "configs/scenarios/s2_hndl.yaml",
    "S3": "configs/scenarios/s3_degradation.yaml",
}
S2_DQN_CHECKPOINT = "checkpoints/dqn_s2.pt"

# table name -> floor_table_path (None = the config unchanged = built-in default)
TABLES: dict[str, str | None] = {
    "report": None,
    "mosca": "configs/floor_tables/mosca_table.yaml",
    "mosca_y0": "configs/floor_tables/variants/mosca_y0.yaml",
    "mosca_z_plus5": "configs/floor_tables/variants/mosca_z_plus5.yaml",
}

POLICY_NAMES = ["reuse_first", "always_pqc", "static_threshold_0.9", "always_hybrid", "masked_dqn"]

# Published reference numbers, to 2 decimals (docs/baselines_remeasured.md; report Table 8.1).
GATE_PUBLISHED: dict[str, dict[str, float]] = {
    "S1": {
        "reuse_first": -5062.76,
        "always_pqc": -16939.03,
        "static_threshold_0.9": -64648.45,
        "always_hybrid": -64776.61,
        "masked_dqn": -11524.57,
    },
    "S3": {
        "reuse_first": -5062.76,
        "always_pqc": -16939.03,
        "static_threshold_0.9": -38566.87,
        "always_hybrid": -59346.00,
        "masked_dqn": -10784.76,
    },
}

_ANCHORS = np.array((0.0, 0.5, 1.0))  # CALM, ELEVATED, HIGH (env/forecast_provider.py::_POSTURE_ANCHORS)
_TEMPERATURE = 0.15  # env/forecast_provider.py::_POSTURE_TEMPERATURE
_POSTURES = list(ThreatPosture)
_CLASSES = list(SensitivityClass)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=_REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()


def posture_of(threat_score: float) -> int:
    """Instantaneous posture exactly as env/environment.py::_prepare_decision computes it:
    argmax of the RBF-softmax over anchors (0, 0.5, 1); softmax is monotone in its logits, so
    this is the argmax of the logits, i.e. the nearest anchor."""
    return int(np.argmax(-((threat_score - _ANCHORS) ** 2) / _TEMPERATURE))


def _nearest_anchor(threat_score: float) -> int:
    return int(np.argmin(np.abs(threat_score - _ANCHORS)))


def _cell_name(cls: int, posture: int) -> str:
    return f"{SensitivityClass(cls).name}/{ThreatPosture(posture).name}"


def _num_summary(values: list[float]) -> dict[str, float]:
    return {"mean": float(np.mean(values)), "std": float(np.std(values))}


# ---------------------------------------------------------------------------
# Recording wrapper (Part A) and replay tracker
# ---------------------------------------------------------------------------


class RecordingPolicy:
    """Transparent wrapper: returns exactly the inner policy's action and only appends one row
    (threat_score, sensitivity_class, policy_floor, action) per decision. Changes no decision."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.rows: list[tuple[float, int, int, int]] = []

    def start_episode(self) -> None:
        self.rows = []

    def act(self, state, mask):  # type: ignore[no-untyped-def]
        action = self.inner.act(state, mask)
        self.rows.append(
            (float(state["threat_score"]), int(state["sensitivity_class"]), int(state["policy_floor"]), int(action))
        )
        return action


class ProviderTracker:
    """Wraps a one-argument forecast-provider factory and remembers the last provider it built,
    so the replay position after an episode can be read (S1/S3 replay provider only)."""

    def __init__(self, factory: Callable[[int | None], Any]) -> None:
        self.factory = factory
        self.last: Any = None

    def __call__(self, episode_seed: int | None):
        self.last = self.factory(episode_seed)
        return self.last


# ---------------------------------------------------------------------------
# One policy entry = one or more concrete policies (DQN: 3 checkpoints on S1/S3) x 8 eval seeds
# ---------------------------------------------------------------------------


def _episode_part_a(rows: list[tuple[float, int, int, int]], table: dict, table_name: str) -> dict[str, Any]:
    ts = np.array([r[0] for r in rows])
    cls = [r[1] for r in rows]
    floors = [r[2] for r in rows]
    inst = [posture_of(t) for t in ts]
    nearest = [_nearest_anchor(t) for t in ts]
    ratch: list[int] = []
    running = 0
    for p in inst:
        running = max(running, p)
        ratch.append(running)

    mismatches = []
    for i, (c, rp, f) in enumerate(zip(cls, ratch, floors)):
        expected = int(table[(SensitivityClass(c), ThreatPosture(rp))])
        if f != expected:
            mismatches.append(
                {
                    "decision": i,
                    "threat_score": float(ts[i]),
                    "class": SensitivityClass(c).name,
                    "instant_posture": ThreatPosture(inst[i]).name,
                    "ratcheted_posture": ThreatPosture(rp).name,
                    "recorded_policy_floor": Action(f).name,
                    "table_floor": Action(expected).name,
                    "table": table_name,
                }
            )

    def first_reach(level: int) -> int | None:
        for i, p in enumerate(ratch):
            if p >= level:
                return i
        return None

    return {
        "n_decisions": len(rows),
        "threat_score_min": float(ts.min()),
        "threat_score_mean": float(ts.mean()),
        "threat_score_max": float(ts.max()),
        "instant_counts": [inst.count(int(p)) for p in _POSTURES],
        "ratcheted_counts": [ratch.count(int(p)) for p in _POSTURES],
        "first_decision_reaching_ELEVATED": first_reach(1),
        "first_decision_reaching_HIGH": first_reach(2),
        "cell_visits": {_cell_name(c, p): n for (c, p), n in Counter(zip(cls, ratch)).items()},
        "n_floor_mismatches": len(mismatches),
        "mismatch_examples": mismatches[:5],
        "n_nearest_anchor_disagreements": sum(1 for a, b in zip(inst, nearest) if a != b),
    }


def _aggregate_part_a(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    n = sum(e["n_decisions"] for e in episodes)
    inst = np.sum([e["instant_counts"] for e in episodes], axis=0)
    ratch = np.sum([e["ratcheted_counts"] for e in episodes], axis=0)
    cells: Counter[str] = Counter()
    for e in episodes:
        cells.update(e["cell_visits"])
    all_cells = [_cell_name(int(c), int(p)) for c in _CLASSES for p in _POSTURES]

    def first(level: str) -> dict[str, Any]:
        vals = [e[f"first_decision_reaching_{level}"] for e in episodes]
        reached = [v for v in vals if v is not None]
        return {
            "episodes_reaching": len(reached),
            "n_episodes": len(vals),
            "min": min(reached) if reached else None,
            "median": float(np.median(reached)) if reached else None,
            "max": max(reached) if reached else None,
        }

    return {
        "n_episodes": len(episodes),
        "n_decisions": n,
        "threat_score_min": float(min(e["threat_score_min"] for e in episodes)),
        "threat_score_mean": float(sum(e["threat_score_mean"] * e["n_decisions"] for e in episodes) / n),
        "threat_score_max": float(max(e["threat_score_max"] for e in episodes)),
        "instant_counts": {p.name: int(c) for p, c in zip(_POSTURES, inst)},
        "instant_pct": {p.name: float(100.0 * c / n) for p, c in zip(_POSTURES, inst)},
        "ratcheted_counts": {p.name: int(c) for p, c in zip(_POSTURES, ratch)},
        "ratcheted_pct": {p.name: float(100.0 * c / n) for p, c in zip(_POSTURES, ratch)},
        "first_decision_reaching_ELEVATED": first("ELEVATED"),
        "first_decision_reaching_HIGH": first("HIGH"),
        "cell_visits_12": {c: int(cells.get(c, 0)) for c in all_cells},
        "cells_visited": [c for c in all_cells if cells.get(c, 0) > 0],
        "n_floor_mismatches": int(sum(e["n_floor_mismatches"] for e in episodes)),
        "n_nearest_anchor_disagreements": int(sum(e["n_nearest_anchor_disagreements"] for e in episodes)),
    }


def _metrics(results: list[ScenarioResult], rows_per_episode: list[list[tuple]]) -> dict[str, Any]:
    n_eps = len(results)
    counts: Counter[int] = Counter()
    for rows in rows_per_episode:
        assert len(rows) == EPISODE_STEPS, f"expected {EPISODE_STEPS} decisions, got {len(rows)}"
        counts.update(r[3] for r in rows)
    fresh = [r.episode_metrics.rekeys_per_100_requests * EPISODE_STEPS / 100.0 for r in results]
    fresh_from_counts = (n_eps * EPISODE_STEPS - counts[int(Action.REUSE)]) / n_eps
    if abs(float(np.mean(fresh)) - fresh_from_counts) > 1e-9:
        raise RuntimeError("harness rekeys_per_100_requests disagrees with directly counted non-REUSE decisions")
    rewards = [r.total_reward for r in results]
    regret = [r.episode_metrics.regret_events for r in results]
    waiting = [r.episode_metrics.deferred_critical_steps for r in results]
    forced = [r.episode_metrics.forced_rekey_ratio for r in results]
    return {
        "n_episodes": n_eps,
        "total_reward_mean": float(np.mean(rewards)),
        "total_reward_std": float(np.std(rewards)),
        "regret_events": _num_summary(regret),
        "deferred_critical_steps": _num_summary(waiting),
        "forced_rekey_ratio": _num_summary(forced),
        "fresh_key_issuances_per_episode": _num_summary(fresh),
        "discretionary_hybrid_serves_mean": float(np.mean([r.episode_metrics.discretionary_hybrid_serves for r in results])),
        "action_counts_per_episode_mean": {a.name: counts[int(a)] / n_eps for a in Action},
        "floor_violations_total": int(sum(r.floor_violations for r in results)),
        "below_floor_rate_mean": float(np.mean([r.floor_violations / EPISODE_STEPS for r in results])),
    }


def _build_dqn_policy(scenario: str, config: dict[str, Any], factory, path: Path) -> GreedyDQNPolicy:
    """Loaded read-only, exactly as remeasure_baselines.dqn_profile does."""
    env = SmartKeyNetEnv({**config, "scenario": scenario, "seed": 0}, forecast_provider_factory=factory)
    state, _ = env.reset(seed=0)
    has_forecast = config.get("use_foresight", "off") != "off"
    agent = DQNAgent(
        state_dim=flatten_state(state, has_forecast).shape[0],
        has_forecast=has_forecast,
        config=load_dqn_config(),
        seed=0,
    )
    agent.load(str(path))
    return GreedyDQNPolicy(agent)


def dqn_checkpoint_paths(scenario: str) -> list[Path]:
    if scenario == "S2":
        return [_REPO_ROOT / S2_DQN_CHECKPOINT]
    return [_REPO_ROOT / DQN_CHECKPOINT_FMT[scenario].format(seed=s) for s in DQN_TRAIN_SEEDS]


def evaluate_entry(
    policy_name: str,
    scenario: str,
    table_name: str,
    config: dict[str, Any],
    tracker: ProviderTracker,
    n_benign_rows: int,
    table: dict,
    dqn_cache: dict[tuple[str, str], GreedyDQNPolicy],
) -> dict[str, Any]:
    """Evaluate one policy entry (all its concrete policies) on 8 eval seeds, one episode at a time."""
    if policy_name == "masked_dqn":
        paths = dqn_checkpoint_paths(scenario)
        concrete: list[tuple[str, Any]] = []
        for p in paths:
            key = (scenario, str(p))
            if key not in dqn_cache:
                dqn_cache[key] = _build_dqn_policy(scenario, config, tracker, p)
            concrete.append((p.name, dqn_cache[key]))
    else:
        inner = {
            "reuse_first": ReuseFirstPolicy,
            "always_pqc": AlwaysPQCPolicy,
            "static_threshold_0.9": lambda: StaticThresholdPolicy(0.9),
            "always_hybrid": AlwaysHybridPolicy,
        }[policy_name]()
        concrete = [(policy_name, inner)]

    all_results: list[ScenarioResult] = []
    all_rows: list[list[tuple]] = []
    part_a_eps: list[dict[str, Any]] = []
    per_checkpoint: dict[str, Any] = {}
    replay_info: list[dict[str, Any]] = []
    per_seed_rewards: dict[str, dict[str, float]] = {}

    for label, inner_policy in concrete:
        rec = RecordingPolicy(inner_policy)
        ck_results: list[ScenarioResult] = []
        for seed in EVAL_SEEDS:
            rec.start_episode()
            res = run_scenario(rec, scenario, config, seed, forecast_provider_factory=tracker)
            rows = list(rec.rows)
            ck_results.append(res)
            all_results.append(res)
            all_rows.append(rows)
            ep = _episode_part_a(rows, table, table_name)
            ep["seed"] = seed
            ep["checkpoint"] = label
            part_a_eps.append(ep)
            pos = getattr(tracker.last, "_replay_pos", None)
            if pos is not None and scenario in ("S1", "S3"):
                start = seed % len(tracker.last._replay_features)  # replay_provider_factory: start_offset = episode seed
                replay_info.append(
                    {
                        "seed": seed,
                        "checkpoint": label,
                        "replay_start_row": int(start),
                        "replay_end_row_exclusive": int(pos),
                        "rows_consumed": int(pos - start),
                        "all_rows_in_benign_span": bool(pos <= n_benign_rows),
                    }
                )
        per_checkpoint[label] = {
            "total_reward_mean": float(np.mean([r.total_reward for r in ck_results])),
            "total_reward_std": float(np.std([r.total_reward for r in ck_results])),
        }
        per_seed_rewards[label] = {str(r.seed): float(r.total_reward) for r in ck_results}

    metrics = _metrics(all_results, all_rows)
    # Pooled headline number: mean of the per-checkpoint means (the published pooling; identical to the
    # mean over all pooled episodes because every checkpoint contributes the same number of episodes).
    pooled_mean = float(np.mean([v["total_reward_mean"] for v in per_checkpoint.values()]))
    assert abs(pooled_mean - metrics["total_reward_mean"]) < 1e-6
    out = {
        "policy": policy_name,
        "n_concrete_policies": len(concrete),
        "checkpoints": [label for label, _ in concrete] if policy_name == "masked_dqn" else None,
        "metrics": metrics,
        "per_checkpoint": per_checkpoint if policy_name == "masked_dqn" else None,
        "std_of_checkpoint_means": (
            float(np.std([v["total_reward_mean"] for v in per_checkpoint.values()])) if policy_name == "masked_dqn" else None
        ),
        "total_reward_per_seed": per_seed_rewards,
        "part_a": _aggregate_part_a(part_a_eps),
        "part_a_per_episode": part_a_eps,
        "replay_rows": replay_info or None,
    }
    return out


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------


def _config_for(scenario_cfg: dict[str, Any], table_path: str | None) -> dict[str, Any]:
    if table_path is None:
        return scenario_cfg  # `report`: the config unchanged, no floor_table_path key
    assert "floor_table_path" not in scenario_cfg
    return {**scenario_cfg, "floor_table_path": table_path}


def _table_for(table_name: str) -> dict:
    path = TABLES[table_name]
    return _PLACEHOLDER_FLOOR_TABLE if path is None else load_floor_table(path)[0]


def check_checkpoint_hashes(paths: list[Path]) -> dict[str, str]:
    expected: dict[str, str] = {}
    for line in CHECKPOINT_HASHES_PATH.read_text(encoding="utf-8").replace("\r", "").splitlines():
        line = line.strip()
        if line:
            h, name = line.split(None, 1)
            expected[name.strip().lstrip("*")] = h
    seen: dict[str, str] = {}
    for p in paths:
        rel = p.relative_to(_REPO_ROOT).as_posix()
        actual = _sha256(p)
        if expected.get(rel) != actual:
            raise RuntimeError(f"checkpoint hash mismatch or unlisted: {rel}")
        seen[rel] = actual
    return seen


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gate-only", action="store_true", help="run only the reproduction gate, print its duration, write nothing")
    args = parser.parse_args()

    start_dt = datetime.now(timezone.utc)
    started = time.time()

    ckpts: list[Path] = [Path(LSTM_CHECKPOINT)]
    for sc in SCENARIO_CONFIGS:
        ckpts.extend(dqn_checkpoint_paths(sc))
    for needed in [*ckpts, CSV_PATH, CHECKPOINT_HASHES_PATH]:
        if not needed.exists():
            print(f"MISSING required file: {needed}", file=sys.stderr)
            return 3
    if not args.gate_only and RESULTS_PATH.exists():
        print(f"REFUSING to run: {RESULTS_PATH} already exists (nothing written).", file=sys.stderr)
        return 3
    try:
        ckpt_hashes = check_checkpoint_hashes(ckpts)
    except RuntimeError as exc:
        print(f"STOP: {exc}", file=sys.stderr)
        return 3

    base_configs = {s: (load_full_config(p) if p else load_full_config()) for s, p in SCENARIO_CONFIGS.items()}
    tables = {name: _table_for(name) for name in TABLES}
    report_yaml_equals_builtin = load_floor_table("configs/floor_tables/report_table.yaml")[0] == _PLACEHOLDER_FLOOR_TABLE

    rows_obj = held_out_replay_rows()
    n_benign_rows = int(len(rows_obj.benign_features))
    replay_factory = replay_provider_factory()
    lstm_zero_arg = lstm_provider_factory()
    lstm_factory = lambda seed: lstm_zero_arg()  # noqa: E731  one-argument shape, as in phase4b_train_all.py
    factories = {"S1": replay_factory, "S3": replay_factory, "S2": lstm_factory}

    dqn_cache: dict[tuple[str, str], GreedyDQNPolicy] = {}
    results: dict[str, dict[str, dict[str, Any]]] = {s: {t: {} for t in TABLES} for s in SCENARIO_CONFIGS}

    def run_cell(scenario: str, table_name: str, policy_name: str) -> dict[str, Any]:
        cfg = _config_for(base_configs[scenario], TABLES[table_name])
        tracker = ProviderTracker(factories[scenario])
        entry = evaluate_entry(policy_name, scenario, table_name, cfg, tracker, n_benign_rows, tables[table_name], dqn_cache)
        results[scenario][table_name][policy_name] = entry
        return entry

    def check_stops() -> int:
        """Exit codes 4 / 5 on a consistency or safety failure, with examples."""
        for sc, by_t in results.items():
            for tn, by_p in by_t.items():
                for pn, e in by_p.items():
                    if e["part_a"]["n_floor_mismatches"] > 0:
                        ex = [m for ep in e["part_a_per_episode"] for m in ep["mismatch_examples"]][:5]
                        print(f"STOP: policy_floor inconsistent with table {tn} ({sc}/{pn}): {e['part_a']['n_floor_mismatches']} decisions", file=sys.stderr)
                        print(json.dumps(ex, indent=2), file=sys.stderr)
                        return 4
                    if e["metrics"]["floor_violations_total"] != 0:
                        print(f"STOP: floor_violations={e['metrics']['floor_violations_total']} in {sc}/{tn}/{pn}", file=sys.stderr)
                        return 5
        return 0

    # ---- Reproduction gate: `report` table, S1 and S3, every policy ----
    t0 = time.time()
    gate: dict[str, Any] = {}
    gate_ok = True
    for scenario in ("S1", "S3"):
        gate[scenario] = {}
        for pn in POLICY_NAMES:
            e = run_cell(scenario, "report", pn)
            got = e["metrics"]["total_reward_mean"]
            published = GATE_PUBLISHED[scenario][pn]
            match = abs(round(got, 2) - published) < 1e-6
            gate_ok = gate_ok and match
            gate[scenario][pn] = {"measured_total_reward_mean": got, "published": published, "match": bool(match)}
            print(f"[gate] {scenario} {pn:22s} measured={got:>12.4f} published={published:>12.2f} -> {'MATCH' if match else 'MISMATCH'}")
    gate["all_match"] = gate_ok
    gate_seconds = time.time() - t0
    n_gate_evals = 2 * (4 + len(DQN_TRAIN_SEEDS))
    n_full_evals = sum(
        len(TABLES) * (4 + len(dqn_checkpoint_paths(sc))) for sc in SCENARIO_CONFIGS
    )
    print(f"[gate] duration {gate_seconds:.1f}s for {n_gate_evals} evaluations (~{gate_seconds / n_gate_evals:.1f}s each); "
          f"full run = {n_full_evals} evaluations (~{gate_seconds / n_gate_evals * n_full_evals:.0f}s)")

    if args.gate_only:
        print(f"[gate] all_match={gate_ok}")
        return 0 if gate_ok else 2
    if not gate_ok:
        print("GATE FAILED: published numbers not reproduced; refusing to measure anything else.", file=sys.stderr)
        GATE_FAILED_PATH.write_text(json.dumps({"label": LABEL, "gate": gate, "status": "GATE_FAILED"}, indent=2))
        return 2
    rc = check_stops()
    if rc:
        return rc

    # ---- Everything else ----
    for scenario in SCENARIO_CONFIGS:
        for table_name in TABLES:
            for pn in POLICY_NAMES:
                if pn in results[scenario][table_name]:
                    continue  # the gate already evaluated the S1/S3 `report` entries
                run_cell(scenario, table_name, pn)
        print(f"[{scenario}] done (elapsed {time.time() - started:.0f}s)")
    rc = check_stops()
    if rc:
        return rc

    # ---- Ratios vs `report`, table comparison ----
    for scenario in SCENARIO_CONFIGS:
        for pn in POLICY_NAMES:
            base = results[scenario]["report"][pn]["metrics"]["total_reward_mean"]
            for tn in TABLES:
                m = results[scenario][tn][pn]["metrics"]
                m["ratio_to_report_table"] = m["total_reward_mean"] / base
                m["delta_vs_report_table"] = m["total_reward_mean"] - base

    tables_out: dict[str, Any] = {}
    for tn in TABLES:
        tables_out[tn] = {
            "path": TABLES[tn] or "(built-in default, env/masking.py::_PLACEHOLDER_FLOOR_TABLE)",
            "sha256": _sha256(_REPO_ROOT / TABLES[tn]) if TABLES[tn] else None,
            "cells": {
                sc.name: {p.name: tables[tn][(sc, p)].name for p in _POSTURES} for sc in _CLASSES
            },
            "cells_differing_from_report": [
                _cell_name(int(sc), int(p)) for sc in _CLASSES for p in _POSTURES if tables[tn][(sc, p)] != tables["report"][(sc, p)]
            ],
        }
    # which differing cells were actually visited, per scenario and table (union over all policies; DQN separately)
    differing_visited: dict[str, Any] = {}
    for scenario in SCENARIO_CONFIGS:
        differing_visited[scenario] = {}
        for tn in TABLES:
            if tn == "report":
                continue
            diff = tables_out[tn]["cells_differing_from_report"]
            by_policy = {
                pn: [c for c in diff if results[scenario][tn][pn]["part_a"]["cell_visits_12"][c] > 0] for pn in POLICY_NAMES
            }
            differing_visited[scenario][tn] = {"differing_cells": diff, "visited_by_policy": by_policy}

    end_dt = datetime.now(timezone.utc)
    status_porcelain = _git("status", "--porcelain")
    script_path = Path(__file__).resolve()
    hash_targets: dict[str, Path] = {
        "data/raw/rt_iot2022/RT_IOT2022.csv": CSV_PATH,
        "configs/default.yaml": _REPO_ROOT / "configs" / "default.yaml",
        "configs/scenarios/s2_hndl.yaml": _REPO_ROOT / "configs" / "scenarios" / "s2_hndl.yaml",
        "configs/scenarios/s3_degradation.yaml": _REPO_ROOT / "configs" / "scenarios" / "s3_degradation.yaml",
        "configs/floor_tables/report_table.yaml": _REPO_ROOT / "configs" / "floor_tables" / "report_table.yaml",
        "configs/floor_tables/mosca_parameters.yaml": _REPO_ROOT / "configs" / "floor_tables" / "mosca_parameters.yaml",
        "experiments/post_submission_floor_table_comparison.py": script_path,
        "experiments/remeasure_baselines.py": _REPO_ROOT / "experiments" / "remeasure_baselines.py",
        "experiments/phase4b_common.py": _REPO_ROOT / "experiments" / "phase4b_common.py",
        "experiments/harness.py": _REPO_ROOT / "experiments" / "harness.py",
        "env/environment.py": _REPO_ROOT / "env" / "environment.py",
        "env/masking.py": _REPO_ROOT / "env" / "masking.py",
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
            "episode_steps": EPISODE_STEPS,
            "scenario_config_paths": {s: (p if p else "configs/default.yaml (load_full_config() default)") for s, p in SCENARIO_CONFIGS.items()},
            "forecasters": {
                "S1": "RTIoT2022ReplayProvider via experiments.remeasure_baselines.replay_provider_factory()",
                "S3": "RTIoT2022ReplayProvider via experiments.remeasure_baselines.replay_provider_factory()",
                "S2": "bare LSTMForecastProvider via experiments.phase4b_common.lstm_provider_factory() (scripted threat_schedule through the placeholder threat_features channel)",
            },
            "table_paths": {tn: (TABLES[tn] or "(none: built-in default)") for tn in TABLES},
            "table_sha256": {tn: tables_out[tn]["sha256"] for tn in TABLES},
            "report_table_yaml_equals_builtin_default": bool(report_yaml_equals_builtin),
            "checkpoint_sha256": ckpt_hashes,
            "checkpoint_hashes_verified_against": "docs/checkpoints_sha256.txt",
            "sha256": {name: _sha256(p) for name, p in hash_targets.items()},
            "n_benign_rows_in_combined_replay_stream": n_benign_rows,
            "n_evaluations": n_full_evals,
            "start_time_utc": start_dt.isoformat(),
            "end_time_utc": end_dt.isoformat(),
            "duration_seconds": time.time() - started,
            "gate_duration_seconds": gate_seconds,
        },
        "dqn_note": (
            "DQN checkpoints were trained under the `report` floor table. DQN numbers under any other table are "
            "that fixed policy evaluated under a different table, not a DQN retrained for it. "
            "S1/S3 DQN rows pool 3 checkpoints x 8 seeds (headline = mean of the 3 checkpoint means, as published); "
            "S2 is one checkpoint x 8 seeds."
        ),
        "ratio_definition": "total_reward_mean under the table / total_reward_mean of the same policy under `report` (both negative; >1 means costlier than under `report`)",
        "threat_posture_rule": "instantaneous posture = argmax of RBF-softmax over anchors (0, 0.5, 1) = nearest anchor (boundaries 0.25, 0.75); ratcheted posture = running maximum within the episode over recorded decisions",
        "gate": gate,
        "tables": tables_out,
        "differing_cells_visited": differing_visited,
        "scenarios": results,
    }
    RESULTS_PATH.write_text(json.dumps(payload, indent=2))
    print(f"Wrote {RESULTS_PATH}  (elapsed {time.time() - started:.0f}s)")
    for scenario in SCENARIO_CONFIGS:
        for pn in POLICY_NAMES:
            line = "  ".join(
                f"{tn}={results[scenario][tn][pn]['metrics']['total_reward_mean']:>10.2f}(x{results[scenario][tn][pn]['metrics']['ratio_to_report_table']:.3f})"
                for tn in TABLES
            )
            print(f"[{scenario}] {pn:22s} {line}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
