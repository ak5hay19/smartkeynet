"""
experiments/post_submission_real_transition.py

POST-SUBMISSION (8 Dec 2026). NOT part of the submitted report or paper;
the report's numbers are frozen and unchanged by this script.

Option D. In the reported S1/S3 evaluations the real-data replay starts at
combined-stream row = eval seed (900-907), inside the benign span, so the
threat level stays CALM throughout (T6, docs/post_submission_floor_table_comparison.md).
This script re-runs S1 and S3 with the replay starting just before the real
benign -> attack boundary (row B = number of benign rows in the combined
stream), so real attack traffic arrives inside the episode. Evaluation only:
nothing is trained, no checkpoint is written (checkpoints are loaded
read-only exactly as T6's script loads them).

Settings (replay start offset for eval seed s; seeds 900-907, 250 decisions):
    baseline        s                      as published (all benign)
    transition_t50  B - 50  + (s - 900)    attack traffic from about tick 50
    transition_t125 B - 125 + (s - 900)    about tick 125
    transition_t200 B - 200 + (s - 900)    about tick 200
    steady_attack   B + 200 + (s - 900)    attack traffic throughout
Tables: `report` (no floor_table_path) and `mosca` (configs/floor_tables/mosca_table.yaml).
Policies: ReuseFirst, AlwaysPQC, StaticThreshold(0.9), AlwaysHybrid, masked DQN
(S1: dqn_s1_seed{1,4,7}.pt; S3: s3_masked_seed{1,4,7}.pt; pooled), all trained
under the `report` table.

Row index per decision. The replay provider consumes one real row per internal
simulator tick, and a decision can take more than one tick, so rows != decisions.
At the moment a policy is asked to act, the provider's last fed row is
`_replay_pos - 1` (rt_iot_replay.py update(): read row, then increment), and no
forecaster update happens between the environment preparing the decision and the
policy acting. The recording wrapper therefore reads `_replay_pos` of the
episode's provider inside act(); row index = (_replay_pos - 1) mod stream length;
label = benign if row index < B else attack.

Per decision it records: step, threat_score, instantaneous and ratcheted posture,
sensitivity class, shown policy_floor, action, replay row index, row label and the
delivered tier. The harness does not expose the delivered tier per decision
(ScenarioResult carries only the floor_violations count), so the wrapper
recomputes it with the harness's own `_delivered_tier` from the public state the
policy receives (key_type_onehot, policy_floor) and the chosen action.

Label floor (an ASSUMPTION made for this measurement): the floor the traffic's
true label would require = table[(class, HIGH if label is attack else CALM)].

Imported from experiments.post_submission_floor_table_comparison (T6): recording
wrapper, provider tracker, posture rule, consistency check / Part A aggregation,
metrics, DQN loading, checkpoint-hash check, hashing, git helper, gate constants.

Reproduction gate (runs first): `baseline` under `report` must reproduce the
published S1/S3 numbers to 2 decimals. On failure only
docs/post_submission_real_transition_GATE_FAILED.json is written and the exit
status is 2. The gate evaluations are reused as the baseline/report entries.

Run (from the repo root):
    python -m experiments.post_submission_real_transition
    python -m experiments.post_submission_real_transition --gate-only   # gate + timing, writes nothing

Reads (never writes) checkpoints, data/raw/rt_iot2022/RT_IOT2022.csv, configs and
docs/checkpoints_sha256.txt. Writes only docs/post_submission_real_transition_results.json;
refuses (exit 3) if it exists. Exit codes: 0 ok, 2 gate failed, 3 refused / missing
input / checkpoint hash mismatch, 4 policy_floor inconsistent with the table,
5 floor_violations != 0.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from agents.baselines import AlwaysHybridPolicy, AlwaysPQCPolicy, StaticThresholdPolicy
from agents.reuse_first import ReuseFirstPolicy
from env.contracts import Action, SensitivityClass, ThreatPosture
from experiments.harness import ScenarioResult, _delivered_tier, run_scenario
from experiments.post_submission_floor_table_comparison import (
    GATE_PUBLISHED,
    POLICY_NAMES,
    CHECKPOINT_HASHES_PATH,
    CSV_PATH,
    ProviderTracker,
    RecordingPolicy,
    _aggregate_part_a,
    _build_dqn_policy,
    _cell_name,
    _episode_part_a,
    _git,
    _metrics,
    _sha256,
    _table_for,
    check_checkpoint_hashes,
    dqn_checkpoint_paths,
)
from experiments.remeasure_baselines import EPISODE_STEPS, EVAL_SEEDS, LSTM_CHECKPOINT, combined_replay_features
from experiments.train import GreedyDQNPolicy, load_full_config
from forecaster.rt_iot_replay import RTIoT2022ReplayProvider, held_out_replay_rows

_REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_PATH = _REPO_ROOT / "docs" / "post_submission_real_transition_results.json"
GATE_FAILED_PATH = _REPO_ROOT / "docs" / "post_submission_real_transition_GATE_FAILED.json"

LABEL = "POST-SUBMISSION (2026-12-08): not part of the submitted report or paper"
COMMAND = "python -m experiments.post_submission_real_transition"

SCENARIO_CONFIGS: dict[str, str | None] = {"S1": None, "S3": "configs/scenarios/s3_degradation.yaml"}
TABLES: dict[str, str | None] = {"report": None, "mosca": "configs/floor_tables/mosca_table.yaml"}

# setting -> offset formula for eval seed s, as (anchor, delta): offset = B + delta + (s - 900); baseline is special (offset = s)
SETTINGS: dict[str, dict[str, Any]] = {
    "baseline": {"kind": "seed", "delta": None, "meaning": "replay starts at row = eval seed (as published; all benign)"},
    "transition_t50": {"kind": "from_B", "delta": -50, "meaning": "attack traffic starts around tick 50"},
    "transition_t125": {"kind": "from_B", "delta": -125, "meaning": "attack traffic starts around tick 125"},
    "transition_t200": {"kind": "from_B", "delta": -200, "meaning": "attack traffic starts around tick 200"},
    "steady_attack": {"kind": "from_B", "delta": 200, "meaning": "attack traffic throughout"},
}
S3_BLACKOUT_NOTE = (
    "S3's QKD blackout runs at internal ticks 50-199 (configs/scenarios/s3_degradation.yaml: spike_start 50, "
    "spike_duration 150). transition_t50 and transition_t125 put the first attack row inside the blackout; "
    "transition_t200 puts it right after the blackout ends; steady_attack is attack throughout, including the blackout."
)

ASSUMPTIONS = [
    "Label -> posture mapping: an attack-labelled replay row is assumed to require posture HIGH and a benign row posture CALM; "
    "the 'label floor' is table[(class, HIGH if attack else CALM)]. This mapping is an assumption of this measurement, not a "
    "property of the report's design.",
    "The masked-DQN checkpoints were trained under the `report` floor table; results under `mosca` evaluate that fixed policy under another table.",
    "Replay offsets shift by one row per eval seed (offset = B + delta + (seed - 900)), so the first attack row arrives one tick later per seed.",
    "The combined stream is benign held-out rows followed by attack held-out rows from different parts of the raw CSV; the boundary at row B "
    "is a splice, not a chronological transition in the original capture.",
    "RT-IoT2022 is a single IoT testbed; nothing here is a general detection claim.",
    "Decisions are not ticks: the replay consumes one row per internal tick and a decision can span several ticks, so 'tick 50' is approximate in decision units.",
]


# ---------------------------------------------------------------------------
# Recording (extends T6's wrapper with row index, label and delivered tier)
# ---------------------------------------------------------------------------


class TransitionRecordingPolicy(RecordingPolicy):
    """T6's transparent recorder plus, per decision: step, replay row index, row label and delivered tier.
    Rows are tuples (threat_score, class, shown_floor, action, step, row_index, is_attack, delivered_tier); the first four
    fields have T6's layout so T6's helpers (_episode_part_a, _metrics) apply unchanged. Never changes a decision."""

    def __init__(self, inner: Any, tracker: ProviderTracker, stream_len: int, n_benign: int) -> None:
        super().__init__(inner)
        self.tracker = tracker
        self.stream_len = stream_len
        self.n_benign = n_benign

    def act(self, state, mask):  # type: ignore[no-untyped-def]
        action = self.inner.act(state, mask)
        pos = self.tracker.last._replay_pos  # rows consumed so far; last fed row = pos - 1
        row_index = (pos - 1) % self.stream_len
        delivered = _delivered_tier(action, state["key_type_onehot"], Action(int(state["policy_floor"])))
        self.rows.append(
            (
                float(state["threat_score"]),
                int(state["sensitivity_class"]),
                int(state["policy_floor"]),
                int(action),
                len(self.rows),
                int(row_index),
                bool(row_index >= self.n_benign),
                int(delivered),
            )
        )
        return action


def _episode_transition(rows: list[tuple], table: dict, table_name: str, start_row: int, end_pos: int, n_benign: int) -> dict[str, Any]:
    ep = _episode_part_a(rows, table, table_name)
    attack = [r[6] for r in rows]
    first_attack = next((i for i, a in enumerate(attack) if a), None)
    first_e = ep["first_decision_reaching_ELEVATED"]
    first_h = ep["first_decision_reaching_HIGH"]

    def lag(first: int | None) -> int | None:
        return None if (first is None or first_attack is None) else int(first - first_attack)

    shown_below = delivered_below = shown_below_attack = delivered_below_attack = 0
    shown_below_benign = 0
    for r in rows:
        label_posture = ThreatPosture.HIGH if r[6] else ThreatPosture.CALM
        lab_floor = int(table[(SensitivityClass(r[1]), label_posture)])
        sb = r[2] < lab_floor
        db = r[7] < lab_floor
        shown_below += sb
        delivered_below += db
        if r[6]:
            shown_below_attack += sb
            delivered_below_attack += db
        else:
            shown_below_benign += sb
    n_attack = sum(attack)
    ep.update(
        {
            "replay_start_row": int(start_row),
            "replay_end_row_exclusive": int(end_pos),
            "rows_consumed": int(end_pos - start_row),
            "n_attack_labelled_decisions": int(n_attack),
            "n_benign_labelled_decisions": int(len(rows) - n_attack),
            "first_attack_labelled_decision": first_attack,
            "ticks_consumed_at_first_attack_labelled_decision": (None if first_attack is None else int(rows[first_attack][5] - start_row + 1)),
            "detection_lag_to_ELEVATED": lag(first_e),
            "detection_lag_to_HIGH": lag(first_h),
            "n_shown_floor_below_label_floor": int(shown_below),
            "n_delivered_tier_below_label_floor": int(delivered_below),
            "n_shown_below_label_floor_on_attack_decisions": int(shown_below_attack),
            "n_delivered_below_label_floor_on_attack_decisions": int(delivered_below_attack),
            "n_shown_below_label_floor_on_benign_decisions": int(shown_below_benign),
        }
    )
    return ep


def _aggregate_transition(eps: list[dict[str, Any]]) -> dict[str, Any]:
    out = _aggregate_part_a(eps)
    n = out["n_decisions"]
    n_att = sum(e["n_attack_labelled_decisions"] for e in eps)

    def lag_stats(key: str) -> dict[str, Any]:
        vals = [e[key] for e in eps if e[key] is not None]
        applicable = [e for e in eps if e["first_attack_labelled_decision"] is not None]
        return {
            "episodes_with_attack_rows": len(applicable),
            "episodes_reached": len(vals),
            "episodes_not_reached": len(applicable) - len(vals),
            "mean": float(np.mean(vals)) if vals else None,
            "min": int(min(vals)) if vals else None,
            "max": int(max(vals)) if vals else None,
            "n_episodes_reached_before_first_attack_row": int(sum(1 for v in vals if v < 0)),
        }

    sb = sum(e["n_shown_floor_below_label_floor"] for e in eps)
    db = sum(e["n_delivered_tier_below_label_floor"] for e in eps)
    sba = sum(e["n_shown_below_label_floor_on_attack_decisions"] for e in eps)
    dba = sum(e["n_delivered_below_label_floor_on_attack_decisions"] for e in eps)
    out.update(
        {
            "n_attack_labelled_decisions": int(n_att),
            "attack_labelled_share": float(n_att / n),
            "detection_lag_to_ELEVATED": lag_stats("detection_lag_to_ELEVATED"),
            "detection_lag_to_HIGH": lag_stats("detection_lag_to_HIGH"),
            "under_protected": {
                "shown_floor_below_label_floor_count": int(sb),
                "shown_floor_below_label_floor_share_of_all_decisions": float(sb / n),
                "shown_floor_below_label_floor_on_attack_decisions": int(sba),
                "shown_floor_below_label_floor_share_of_attack_decisions": float(sba / n_att) if n_att else None,
                "delivered_tier_below_label_floor_count": int(db),
                "delivered_tier_below_label_floor_share_of_all_decisions": float(db / n),
                "delivered_tier_below_label_floor_on_attack_decisions": int(dba),
                "delivered_tier_below_label_floor_share_of_attack_decisions": float(dba / n_att) if n_att else None,
                "shown_floor_below_label_floor_on_benign_decisions": int(sum(e["n_shown_below_label_floor_on_benign_decisions"] for e in eps)),
            },
        }
    )
    return out


def _trace(rows: list[tuple]) -> dict[str, list]:
    """Compact per-decision trace of one episode (columnar)."""
    cols = ["step", "threat_score", "class", "shown_floor", "action", "replay_row", "is_attack", "delivered_tier"]
    return {
        "columns": cols,
        "step": [r[4] for r in rows],
        "threat_score": [round(r[0], 6) for r in rows],
        "class": [SensitivityClass(r[1]).name for r in rows],
        "shown_floor": [Action(r[2]).name for r in rows],
        "action": [Action(r[3]).name for r in rows],
        "replay_row": [r[5] for r in rows],
        "is_attack": [r[6] for r in rows],
        "delivered_tier": [Action(r[7]).name for r in rows],
    }


# ---------------------------------------------------------------------------
# One policy entry
# ---------------------------------------------------------------------------


def evaluate_entry(
    policy_name: str,
    scenario: str,
    config: dict[str, Any],
    tracker: ProviderTracker,
    table: dict,
    table_name: str,
    n_benign: int,
    stream_len: int,
    dqn_cache: dict[tuple[str, str], GreedyDQNPolicy],
) -> dict[str, Any]:
    if policy_name == "masked_dqn":
        concrete: list[tuple[str, Any]] = []
        for p in dqn_checkpoint_paths(scenario):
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

    results: list[ScenarioResult] = []
    all_rows: list[list[tuple]] = []
    eps: list[dict[str, Any]] = []
    per_ckpt: dict[str, Any] = {}
    per_seed: dict[str, dict[str, float]] = {}
    example_trace = None
    for label, inner_policy in concrete:
        rec = TransitionRecordingPolicy(inner_policy, tracker, stream_len, n_benign)
        ck: list[ScenarioResult] = []
        for seed in EVAL_SEEDS:
            rec.start_episode()
            res = run_scenario(rec, scenario, config, seed, forecast_provider_factory=tracker)
            rows = list(rec.rows)
            prov = tracker.last
            end_pos = int(prov._replay_pos)
            # start row of this episode's replay = the provider's start_offset (recomputed from the factory contract)
            start_row = int(tracker.factory.start_row(seed))  # type: ignore[attr-defined]
            ck.append(res)
            results.append(res)
            all_rows.append(rows)
            ep = _episode_transition(rows, table, table_name, start_row, end_pos, n_benign)
            ep["seed"] = seed
            ep["checkpoint"] = label
            eps.append(ep)
            if example_trace is None and seed == EVAL_SEEDS[0]:
                example_trace = {"checkpoint": label, "seed": seed, **_trace(rows)}
        per_ckpt[label] = {
            "total_reward_mean": float(np.mean([r.total_reward for r in ck])),
            "total_reward_std": float(np.std([r.total_reward for r in ck])),
        }
        per_seed[label] = {str(r.seed): float(r.total_reward) for r in ck}

    metrics = _metrics(results, all_rows)
    pooled = float(np.mean([v["total_reward_mean"] for v in per_ckpt.values()]))
    assert abs(pooled - metrics["total_reward_mean"]) < 1e-6
    return {
        "policy": policy_name,
        "n_concrete_policies": len(concrete),
        "metrics": metrics,
        "per_checkpoint": per_ckpt if policy_name == "masked_dqn" else None,
        "total_reward_per_seed": per_seed,
        "analysis": _aggregate_transition(eps),
        "per_episode": eps,
        "example_trace_first_seed": example_trace,
    }


class SettingFactory:
    """One-argument forecast-provider factory for one setting. Offset for seed s:
    baseline -> s; others -> B + delta + (s - 900). Uses combined_replay_features() and RTIoT2022ReplayProvider."""

    def __init__(self, features: np.ndarray, n_benign: int, setting: str) -> None:
        self.features = features
        self.n_benign = n_benign
        self.setting = setting

    def start_row(self, seed: int | None) -> int:
        s = SETTINGS[self.setting]
        offset = (seed or 0) if s["kind"] == "seed" else self.n_benign + s["delta"] + ((seed or 0) - 900)
        return offset % len(self.features)

    def __call__(self, episode_seed: int | None):
        return RTIoT2022ReplayProvider(LSTM_CHECKPOINT, self.features, start_offset=self.start_row(episode_seed))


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
    features = combined_replay_features()
    rows_obj = held_out_replay_rows()
    n_benign = int(len(rows_obj.benign_features))
    stream_len = int(len(features))
    assert stream_len == n_benign + int(len(rows_obj.attack_features))
    factories = {name: SettingFactory(features, n_benign, name) for name in SETTINGS}
    offsets = {name: {str(s): factories[name].start_row(s) for s in EVAL_SEEDS} for name in SETTINGS}

    dqn_cache: dict[tuple[str, str], GreedyDQNPolicy] = {}
    results: dict[str, dict[str, dict[str, dict[str, Any]]]] = {sc: {st: {t: {} for t in TABLES} for st in SETTINGS} for sc in SCENARIO_CONFIGS}

    def run_cell(scenario: str, setting: str, table_name: str, policy_name: str) -> dict[str, Any]:
        cfg = dict(base_configs[scenario])
        if TABLES[table_name] is not None:
            assert "floor_table_path" not in cfg
            cfg["floor_table_path"] = TABLES[table_name]
        tracker = ProviderTracker(factories[setting])
        e = evaluate_entry(policy_name, scenario, cfg, tracker, tables[table_name], table_name, n_benign, stream_len, dqn_cache)
        results[scenario][setting][table_name][policy_name] = e
        return e

    def check_stops() -> int:
        for sc, by_s in results.items():
            for st, by_t in by_s.items():
                for tn, by_p in by_t.items():
                    for pn, e in by_p.items():
                        a = e["analysis"]
                        if a["n_floor_mismatches"] > 0:
                            ex = [m for ep in e["per_episode"] for m in ep["mismatch_examples"]][:5]
                            print(f"STOP: policy_floor inconsistent with table {tn} ({sc}/{st}/{pn}): {a['n_floor_mismatches']} decisions", file=sys.stderr)
                            print(json.dumps(ex, indent=2), file=sys.stderr)
                            return 4
                        if e["metrics"]["floor_violations_total"] != 0:
                            print(f"STOP: floor_violations={e['metrics']['floor_violations_total']} in {sc}/{st}/{tn}/{pn}", file=sys.stderr)
                            return 5
        return 0

    # ---- Reproduction gate: baseline setting, report table ----
    t0 = time.time()
    gate: dict[str, Any] = {}
    gate_ok = True
    for scenario in SCENARIO_CONFIGS:
        gate[scenario] = {}
        for pn in POLICY_NAMES:
            e = run_cell(scenario, "baseline", "report", pn)
            got = e["metrics"]["total_reward_mean"]
            pub = GATE_PUBLISHED[scenario][pn]
            match = abs(round(got, 2) - pub) < 1e-6
            gate_ok = gate_ok and match
            gate[scenario][pn] = {"measured_total_reward_mean": got, "published": pub, "match": bool(match)}
            print(f"[gate] {scenario} {pn:22s} measured={got:>12.4f} published={pub:>12.2f} -> {'MATCH' if match else 'MISMATCH'}")
    gate["all_match"] = gate_ok
    gate_seconds = time.time() - t0
    n_gate_evals = len(SCENARIO_CONFIGS) * (4 + 3)
    n_full_evals = len(SCENARIO_CONFIGS) * len(SETTINGS) * len(TABLES) * (4 + 3)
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
        for setting in SETTINGS:
            for table_name in TABLES:
                for pn in POLICY_NAMES:
                    if pn in results[scenario][setting][table_name]:
                        continue  # gate entries (baseline / report) reused
                    run_cell(scenario, setting, table_name, pn)
            print(f"[{scenario}/{setting}] done (elapsed {time.time() - started:.0f}s)")
    rc = check_stops()
    if rc:
        return rc

    # ---- Ratios: vs baseline (same scenario/table/policy) and mosca vs report (same setting) ----
    for scenario in SCENARIO_CONFIGS:
        for setting in SETTINGS:
            for tn in TABLES:
                for pn in POLICY_NAMES:
                    m = results[scenario][setting][tn][pn]["metrics"]
                    base = results[scenario]["baseline"][tn][pn]["metrics"]["total_reward_mean"]
                    m["ratio_to_baseline_setting"] = m["total_reward_mean"] / base
                    rep = results[scenario][setting]["report"][pn]["metrics"]["total_reward_mean"]
                    m["ratio_to_report_table_same_setting"] = m["total_reward_mean"] / rep

    # Reuse-first vs DQN per scenario/setting/table (cost ratio DQN / reuse-first; both negative)
    rf_vs_dqn: dict[str, Any] = {}
    for scenario in SCENARIO_CONFIGS:
        rf_vs_dqn[scenario] = {}
        for setting in SETTINGS:
            rf_vs_dqn[scenario][setting] = {}
            for tn in TABLES:
                rf = results[scenario][setting][tn]["reuse_first"]["metrics"]["total_reward_mean"]
                dq = results[scenario][setting][tn]["masked_dqn"]["metrics"]["total_reward_mean"]
                rf_vs_dqn[scenario][setting][tn] = {"reuse_first": rf, "masked_dqn": dq, "dqn_cost_over_reuse_first": dq / rf}

    end_dt = datetime.now(timezone.utc)
    status = _git("status", "--porcelain")
    script_path = Path(__file__).resolve()
    hash_targets: dict[str, Path] = {
        "data/raw/rt_iot2022/RT_IOT2022.csv": CSV_PATH,
        "configs/default.yaml": _REPO_ROOT / "configs" / "default.yaml",
        "configs/scenarios/s3_degradation.yaml": _REPO_ROOT / "configs" / "scenarios" / "s3_degradation.yaml",
        "configs/floor_tables/mosca_table.yaml": _REPO_ROOT / "configs" / "floor_tables" / "mosca_table.yaml",
        "configs/floor_tables/report_table.yaml": _REPO_ROOT / "configs" / "floor_tables" / "report_table.yaml",
        "experiments/post_submission_real_transition.py": script_path,
        "experiments/post_submission_floor_table_comparison.py": _REPO_ROOT / "experiments" / "post_submission_floor_table_comparison.py",
        "experiments/harness.py": _REPO_ROOT / "experiments" / "harness.py",
        "forecaster/rt_iot_replay.py": _REPO_ROOT / "forecaster" / "rt_iot_replay.py",
        "env/environment.py": _REPO_ROOT / "env" / "environment.py",
    }
    payload = {
        "label": LABEL,
        "provenance": {
            "command": COMMAND,
            "git_branch": _git("branch", "--show-current"),
            "git_head_commit": _git("rev-parse", "HEAD"),
            "working_tree_clean": status == "",
            "git_status_porcelain": status,
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "eval_seeds": EVAL_SEEDS,
            "episode_steps": EPISODE_STEPS,
            "n_benign_rows_B": n_benign,
            "stream_length": stream_len,
            "settings": {k: v["meaning"] for k, v in SETTINGS.items()},
            "replay_start_offsets_by_setting_and_seed": offsets,
            "scenario_config_paths": {s: (p if p else "configs/default.yaml (load_full_config() default)") for s, p in SCENARIO_CONFIGS.items()},
            "table_paths": {tn: (TABLES[tn] or "(none: built-in default)") for tn in TABLES},
            "checkpoint_sha256": ckpt_hashes,
            "checkpoint_hashes_verified_against": "docs/checkpoints_sha256.txt",
            "sha256": {name: _sha256(p) for name, p in hash_targets.items()},
            "n_evaluations": n_full_evals,
            "start_time_utc": start_dt.isoformat(),
            "end_time_utc": end_dt.isoformat(),
            "duration_seconds": time.time() - started,
            "gate_duration_seconds": gate_seconds,
        },
        "assumptions": ASSUMPTIONS,
        "s3_blackout_note": S3_BLACKOUT_NOTE,
        "row_index_rule": "row index at a decision = (provider._replay_pos - 1) mod stream_length, read inside act(); label = benign if row index < B else attack",
        "dqn_note": "DQN checkpoints were trained under the `report` table; S1/S3 DQN rows pool 3 checkpoints x 8 seeds (headline = mean of the 3 checkpoint means, as published).",
        "ratio_definitions": {
            "ratio_to_baseline_setting": "total_reward_mean / total_reward_mean of the same policy, scenario and table in the `baseline` setting (both negative; >1 = costlier)",
            "ratio_to_report_table_same_setting": "total_reward_mean under the table / same policy under `report` in the same setting",
            "dqn_cost_over_reuse_first": "masked-DQN total_reward_mean / Reuse-first total_reward_mean (both negative; >1 = DQN costlier)",
        },
        "gate": gate,
        "tables": {
            tn: {
                "cells": {sc.name: {p.name: tables[tn][(sc, p)].name for p in ThreatPosture} for sc in SensitivityClass},
            }
            for tn in TABLES
        },
        "reuse_first_vs_dqn": rf_vs_dqn,
        "scenarios": results,
    }
    RESULTS_PATH.write_text(json.dumps(payload, indent=1))
    print(f"Wrote {RESULTS_PATH}  (elapsed {time.time() - started:.0f}s)")
    for scenario in SCENARIO_CONFIGS:
        for setting in SETTINGS:
            a = results[scenario][setting]["report"]["masked_dqn"]["analysis"]
            print(f"[{scenario}/{setting}] DQN/report ratcheted%={ {k: round(v, 1) for k, v in a['ratcheted_pct'].items()} } "
                  f"lagE={a['detection_lag_to_ELEVATED']['mean']} lagH={a['detection_lag_to_HIGH']['mean']} "
                  f"under_protected(attack)={a['under_protected']['shown_floor_below_label_floor_share_of_attack_decisions']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
