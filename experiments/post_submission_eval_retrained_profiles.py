"""
experiments/post_submission_eval_retrained_profiles.py

POST-SUBMISSION (8 Dec 2026). NOT part of the submitted report or paper; the report's numbers are
frozen and unchanged by this script. Evaluation only: nothing is trained, no checkpoint is written
(all 12 DQN checkpoints are loaded read-only).

Question (T9). T8 found the published masked DQN (trained on the random per-request stream) costs
only ~1.06x reuse-first under real attack traffic with named tenant profiles and
`hybrid_mandatory_mode: from_floor`. Does a DQN RETRAINED on that realistic setup
(experiments/post_submission_retrain_profiles.py) close or reverse the gap?

Grid: scenarios S1 and S3; eval seeds 900-907 (250 decisions each); floor table `report`.
  Request configs: `profiles_from_floor` (what the new DQN was trained on) and `published` (the old random
    stream, to see whether the new DQN generalises back).
  Traffic settings (imported from T7): baseline, transition_t50, transition_t125, transition_t200, steady_attack.
  Policies: ReuseFirst, AlwaysPQC, StaticThreshold(0.9), AlwaysHybrid, old DQN (the published checkpoints,
    pooled: S1 dqn_s1_seed{1,4,7}.pt, S3 s3_masked_seed{1,4,7}.pt) and new DQN (the 3 retrained checkpoints per
    scenario, checkpoints/post_submission/profiles_*_seed{1,4,7}.pt, pooled; each seed also reported separately).
  Pooling: headline = mean of the three checkpoint means over 8 eval seeds, as published.

Key outputs per cell: new-DQN cost / reuse-first cost and old-DQN cost / reuse-first cost (all costs are
negative total rewards; ratio > 1 means the DQN is costlier than reuse-first, < 1 cheaper), the per-seed
spread of the new DQN, REUSE counts, regret events and waiting steps, deferred requests split by floor,
class and posture shares, fresh keys, forced-rekey ratio, action mix, floor_violations, and T6's
consistency check (recorded policy_floor == table cell).

Stops: policy_floor inconsistent with the table (exit 4), floor_violations != 0 (exit 5), deferral
bookkeeping disagreeing with the harness regret count (exit 6), gate failure (exit 2).

Reproduction gate (runs first): `published` x `baseline` must reproduce the published S1/S3 numbers to 2 decimals
for the four rules and the OLD DQN (as T8). On failure only
docs/post_submission_dqn_retrain_profiles_GATE_FAILED.json is written and the exit status is 2.

Imported (not restated) from T6/T7/T8: recording wrapper, provider tracker, setting factory and offsets, DQN
loading, checkpoint-hash check, hashing, git helper, gate constants, metrics, deferral spy and summaries.
The only logic restated here is the entry loop over an explicit list of checkpoints (T8's evaluate_entry reads
a fixed checkpoint list); it follows T8's line by line.

Run (from the repo root):
    python -m experiments.post_submission_eval_retrained_profiles
    python -m experiments.post_submission_eval_retrained_profiles --gate-only   # gate + timing, writes nothing

Reads (never writes) checkpoints, data/raw/rt_iot2022/RT_IOT2022.csv, configs, docs/checkpoints_sha256.txt,
docs/post_submission_profiles_checkpoints_sha256.txt and the train log. Writes only
docs/post_submission_dqn_retrain_profiles_results.json; refuses (exit 3) if it exists. Exit codes: 0 ok,
2 gate failed, 3 refused / missing input / checkpoint hash mismatch, 4, 5, 6 as above.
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
from env.contracts import Action
from experiments.harness import ScenarioResult, run_scenario
from experiments.post_submission_floor_table_comparison import (
    CHECKPOINT_HASHES_PATH,
    CSV_PATH,
    GATE_PUBLISHED,
    ProviderTracker,
    _build_dqn_policy,
    _git,
    _metrics,
    _sha256,
    _table_for,
    check_checkpoint_hashes,
    dqn_checkpoint_paths,
)
from experiments.post_submission_real_transition import (
    SETTINGS as T7_SETTINGS,
    SettingFactory,
    TransitionRecordingPolicy,
    _aggregate_transition,
    _episode_transition,
)
from experiments.post_submission_retrain_profiles import LOG_PATH as TRAIN_LOG_PATH
from experiments.post_submission_retrain_profiles import SEEDS as NEW_SEEDS
from experiments.post_submission_retrain_profiles import target_rel
from experiments.post_submission_tenant_profiles import (
    PROFILES_PATH,
    REQUEST_CONFIGS as T8_REQUEST_CONFIGS,
    SCENARIO_CONFIGS,
    DeferralSpy,
    _deferral_summary,
    _shares,
)
from experiments.remeasure_baselines import EPISODE_STEPS, EVAL_SEEDS, LSTM_CHECKPOINT, combined_replay_features
from experiments.train import GreedyDQNPolicy, load_full_config
from env.request_generator import load_tenant_profiles
from forecaster.rt_iot_replay import held_out_replay_rows

_REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_PATH = _REPO_ROOT / "docs" / "post_submission_dqn_retrain_profiles_results.json"
GATE_FAILED_PATH = _REPO_ROOT / "docs" / "post_submission_dqn_retrain_profiles_GATE_FAILED.json"
NEW_HASHES_PATH = _REPO_ROOT / "docs" / "post_submission_profiles_checkpoints_sha256.txt"

LABEL = "POST-SUBMISSION (2026-12-08): not part of the submitted report or paper"
COMMAND = "python -m experiments.post_submission_eval_retrained_profiles"

REQUEST_CONFIGS = {k: T8_REQUEST_CONFIGS[k] for k in ("profiles_from_floor", "published")}
SETTINGS = {k: T7_SETTINGS[k] for k in ("baseline", "transition_t50", "transition_t125", "transition_t200", "steady_attack")}
RULES = ["reuse_first", "always_pqc", "static_threshold_0.9", "always_hybrid"]
POLICY_NAMES = [*RULES, "old_dqn", "new_dqn"]
GATE_POLICY_NAMES = [*RULES, "old_dqn"]  # published gate numbers exist for these

ASSUMPTIONS = [
    "The new DQN used exactly the Phase 4b recipe (experiments/phase4b_train_all.py: train(), 75,000 steps, seeds 1/4/7, "
    "RTIoT2022ReplayProvider with start offset = episode seed, replay buffer / epsilon / network from configs/default.yaml and "
    "the DQN config unchanged) with only `tenant_profiles_path` and `hybrid_mandatory_mode: from_floor` added. One recipe, no tuning, "
    "no longer training, no reward or network change: a negative result here does not show that no training recipe can beat reuse-first.",
    "Training consumed the real replay stream cyclically from its training offset (start offset = seed 1/4/7; RTIoT2022ReplayProvider wraps by modulo "
    "once a run exceeds the stream length), one row per internal tick, so 75,000 steps pass through the benign and the attack span repeatedly; "
    "evaluation uses T7's settings with fixed offsets (B - 125 etc.) in 250-decision episodes. Which part of the stream the agent sees when is "
    "therefore not the same in training and in evaluation.",
    "The class mix of the named tenants (S3 20 %, S2 30 %, S1 30 %, S0 20 %) and the equal traffic weight 1.0 are judgments, not data "
    "(configs/tenant_profiles/india_sectors.yaml); the mix / pool sweeps are later steps.",
    "Label -> posture mapping, replay offsets and the benign/attack splice are as in T7 (docs/post_submission_real_transition.md): an "
    "attack-labelled replay row is assumed to need posture HIGH, a benign row CALM. The splice at row B is not a chronological transition in the original capture.",
    "Deferred-request floor: recomputed at the moment of deferral as table[(class, max(current posture, ratcheted posture))], independently of the "
    "request's hybrid_mandatory flag (as T8). Under from_floor a request is deferred only when its mask is empty.",
    "`published` request config = neither new key (random per-request stream, coin-flip mandatory flags).",
    "RT-IoT2022 is a single IoT testbed; nothing here is a general detection claim.",
]


# ---------------------------------------------------------------------------
# One policy entry over an explicit list of concrete policies (follows T8's evaluate_entry)
# ---------------------------------------------------------------------------


def evaluate_concrete(
    policy_name: str,
    concrete: list[tuple[str, Any]],
    scenario: str,
    config: dict[str, Any],
    tracker: ProviderTracker,
    table: dict,
    n_benign: int,
    stream_len: int,
    spy: DeferralSpy,
) -> dict[str, Any]:
    results: list[ScenarioResult] = []
    all_rows: list[list[tuple]] = []
    eps: list[dict[str, Any]] = []
    deferrals: list[list[tuple[int, int, bool]]] = []
    per_ckpt: dict[str, Any] = {}
    per_seed: dict[str, dict[str, float]] = {}
    is_dqn = policy_name.endswith("_dqn")
    for label, inner_policy in concrete:
        rec = TransitionRecordingPolicy(inner_policy, tracker, stream_len, n_benign)
        ck: list[ScenarioResult] = []
        ck_rows: list[list[tuple]] = []
        for seed in EVAL_SEEDS:
            rec.start_episode()
            spy.take()
            res = run_scenario(rec, scenario, config, seed, forecast_provider_factory=tracker)
            rows = list(rec.rows)
            recs = spy.take()
            if len(recs) != res.episode_metrics.regret_events:
                raise RuntimeError(
                    f"deferral bookkeeping ({len(recs)}) != harness regret_events ({res.episode_metrics.regret_events}) "
                    f"for {scenario}/{policy_name}/{label}/seed {seed}"
                )
            deferrals.append(recs)
            ck.append(res)
            ck_rows.append(rows)
            results.append(res)
            all_rows.append(rows)
            end_pos = int(tracker.last._replay_pos)
            start_row = int(tracker.factory.start_row(seed))  # type: ignore[attr-defined]
            ep = _episode_transition(rows, table, "report", start_row, end_pos, n_benign)
            ep["seed"] = seed
            ep["checkpoint"] = label
            eps.append(ep)
        reuse_per_ep = float(np.mean([sum(1 for r in rows if r[3] == int(Action.REUSE)) for rows in ck_rows]))
        per_ckpt[label] = {
            "total_reward_mean": float(np.mean([r.total_reward for r in ck])),
            "total_reward_std": float(np.std([r.total_reward for r in ck])),
            "reuse_per_episode_mean": reuse_per_ep,
            "regret_events_mean": float(np.mean([r.episode_metrics.regret_events for r in ck])),
            "deferred_critical_steps_mean": float(np.mean([r.episode_metrics.deferred_critical_steps for r in ck])),
        }
        per_seed[label] = {str(r.seed): float(r.total_reward) for r in ck}

    metrics = _metrics(results, all_rows)
    pooled = float(np.mean([v["total_reward_mean"] for v in per_ckpt.values()]))
    assert abs(pooled - metrics["total_reward_mean"]) < 1e-6
    analysis = _aggregate_transition(eps)
    return {
        "policy": policy_name,
        "n_concrete_policies": len(concrete),
        "metrics": metrics,
        "per_checkpoint": per_ckpt if is_dqn else None,
        "std_of_checkpoint_means": float(np.std([v["total_reward_mean"] for v in per_ckpt.values()])) if is_dqn else None,
        "total_reward_per_seed": per_seed,
        "deferrals": _deferral_summary(deferrals),
        "shares": _shares(all_rows),
        "posture": {
            "ratcheted_pct": analysis["ratcheted_pct"],
            "instant_pct": analysis["instant_pct"],
            "n_floor_mismatches": analysis["n_floor_mismatches"],
            "cells_visited": analysis["cells_visited"],
            "n_attack_labelled_decisions": analysis["n_attack_labelled_decisions"],
            "detection_lag_to_ELEVATED": analysis["detection_lag_to_ELEVATED"],
            "detection_lag_to_HIGH": analysis["detection_lag_to_HIGH"],
            "under_protected": analysis["under_protected"],
        },
    }


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------


def new_checkpoint_paths(scenario: str) -> list[Path]:
    return [_REPO_ROOT / target_rel(scenario, s) for s in NEW_SEEDS]


def check_new_checkpoint_hashes(paths: list[Path]) -> dict[str, str]:
    """Verify the new checkpoints against BOTH docs/post_submission_profiles_checkpoints_sha256.txt and the train log."""
    expected: dict[str, str] = {}
    for line in NEW_HASHES_PATH.read_text(encoding="utf-8").replace("\r", "").splitlines():
        line = line.strip()
        if line:
            h, name = line.split(None, 1)
            expected[name.strip().lstrip("*")] = h
    log = json.loads(TRAIN_LOG_PATH.read_text(encoding="utf-8"))
    logged = {r["checkpoint"]: r["checkpoint_sha256"] for r in log["runs"].values()}
    seen: dict[str, str] = {}
    for p in paths:
        rel = p.relative_to(_REPO_ROOT).as_posix()
        actual = _sha256(p)
        if expected.get(rel) != actual:
            raise RuntimeError(f"new checkpoint hash mismatch or unlisted in {NEW_HASHES_PATH.name}: {rel}")
        if logged.get(rel) != actual:
            raise RuntimeError(f"new checkpoint hash differs from the train log: {rel}")
        seen[rel] = actual
    return seen


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gate-only", action="store_true", help="run only the reproduction gate, print its duration, write nothing")
    args = parser.parse_args()

    start_dt = datetime.now(timezone.utc)
    started = time.time()

    old_paths = {sc: dqn_checkpoint_paths(sc) for sc in SCENARIO_CONFIGS}
    new_paths = {sc: new_checkpoint_paths(sc) for sc in SCENARIO_CONFIGS}
    old_all = [p for ps in old_paths.values() for p in ps]
    new_all = [p for ps in new_paths.values() for p in ps]
    for needed in [Path(LSTM_CHECKPOINT), *old_all, *new_all, CSV_PATH, CHECKPOINT_HASHES_PATH, NEW_HASHES_PATH, TRAIN_LOG_PATH,
                   _REPO_ROOT / PROFILES_PATH]:
        if not Path(needed).exists():
            print(f"MISSING required file: {needed}", file=sys.stderr)
            return 3
    if not args.gate_only and RESULTS_PATH.exists():
        print(f"REFUSING to run: {RESULTS_PATH} already exists (nothing written).", file=sys.stderr)
        return 3
    try:
        old_hashes = check_checkpoint_hashes([Path(LSTM_CHECKPOINT), *old_all])
        new_hashes = check_new_checkpoint_hashes(new_all)
    except RuntimeError as exc:
        print(f"STOP: {exc}", file=sys.stderr)
        return 3

    base_configs = {s: (load_full_config(p) if p else load_full_config()) for s, p in SCENARIO_CONFIGS.items()}
    table = _table_for("report")
    features = combined_replay_features()
    rows_obj = held_out_replay_rows()
    n_benign = int(len(rows_obj.benign_features))
    stream_len = int(len(features))
    assert stream_len == n_benign + int(len(rows_obj.attack_features))
    factories = {name: SettingFactory(features, n_benign, name) for name in SETTINGS}
    offsets = {name: {str(s): factories[name].start_row(s) for s in EVAL_SEEDS} for name in SETTINGS}

    dqn_cache: dict[str, GreedyDQNPolicy] = {}
    results: dict[str, dict[str, dict[str, dict[str, Any]]]] = {
        sc: {rc: {st: {} for st in SETTINGS} for rc in REQUEST_CONFIGS} for sc in SCENARIO_CONFIGS
    }

    with DeferralSpy() as spy:

        def run_cell(scenario: str, req_cfg: str, setting: str, policy_name: str) -> dict[str, Any]:
            cfg = dict(base_configs[scenario])
            for k in ("tenant_profiles_path", "hybrid_mandatory_mode", "floor_table_path"):
                assert k not in cfg, k
            cfg.update(REQUEST_CONFIGS[req_cfg])
            tracker = ProviderTracker(factories[setting])
            if policy_name in ("old_dqn", "new_dqn"):
                paths = old_paths[scenario] if policy_name == "old_dqn" else new_paths[scenario]
                concrete: list[tuple[str, Any]] = []
                for p in paths:
                    key = str(p)
                    if key not in dqn_cache:
                        dqn_cache[key] = _build_dqn_policy(scenario, cfg, tracker, p)
                    concrete.append((p.name, dqn_cache[key]))
            else:
                inner = {
                    "reuse_first": ReuseFirstPolicy,
                    "always_pqc": AlwaysPQCPolicy,
                    "static_threshold_0.9": lambda: StaticThresholdPolicy(0.9),
                    "always_hybrid": AlwaysHybridPolicy,
                }[policy_name]()
                concrete = [(policy_name, inner)]
            e = evaluate_concrete(policy_name, concrete, scenario, cfg, tracker, table, n_benign, stream_len, spy)
            results[scenario][req_cfg][setting][policy_name] = e
            return e

        def check_stops() -> int:
            for sc, by_r in results.items():
                for rc, by_s in by_r.items():
                    for st, by_p in by_s.items():
                        for pn, e in by_p.items():
                            if e["posture"]["n_floor_mismatches"] > 0:
                                print(f"STOP: policy_floor inconsistent with the table ({sc}/{rc}/{st}/{pn}): "
                                      f"{e['posture']['n_floor_mismatches']} decisions", file=sys.stderr)
                                return 4
                            if e["metrics"]["floor_violations_total"] != 0:
                                print(f"STOP: floor_violations={e['metrics']['floor_violations_total']} in {sc}/{rc}/{st}/{pn}", file=sys.stderr)
                                return 5
            return 0

        # ---- Reproduction gate: published x baseline, rules + old DQN ----
        t0 = time.time()
        gate: dict[str, Any] = {}
        gate_ok = True
        try:
            for scenario in SCENARIO_CONFIGS:
                gate[scenario] = {}
                for pn in GATE_POLICY_NAMES:
                    e = run_cell(scenario, "published", "baseline", pn)
                    got = e["metrics"]["total_reward_mean"]
                    pub = GATE_PUBLISHED[scenario]["masked_dqn" if pn == "old_dqn" else pn]
                    match = abs(round(got, 2) - pub) < 1e-6
                    gate_ok = gate_ok and match
                    gate[scenario][pn] = {"measured_total_reward_mean": got, "published": pub, "match": bool(match)}
                    print(f"[gate] {scenario} {pn:22s} measured={got:>12.4f} published={pub:>12.2f} -> {'MATCH' if match else 'MISMATCH'}")
        except RuntimeError as exc:
            print(f"STOP: {exc}", file=sys.stderr)
            return 6
        regret_s3_ah = results["S3"]["published"]["baseline"]["always_hybrid"]["metrics"]["regret_events"]["mean"]
        gate["S3_always_hybrid_regret_events_mean"] = {"measured": regret_s3_ah, "published": 23.375, "match": abs(regret_s3_ah - 23.375) < 1e-9}
        print(f"[gate] S3 always_hybrid regret_events mean = {regret_s3_ah} (published 23.375)")
        gate_ok = gate_ok and gate["S3_always_hybrid_regret_events_mean"]["match"]
        gate["all_match"] = gate_ok
        gate_seconds = time.time() - t0
        n_gate_evals = len(SCENARIO_CONFIGS) * (len(RULES) + 3)
        n_full_evals = len(SCENARIO_CONFIGS) * len(REQUEST_CONFIGS) * len(SETTINGS) * (len(RULES) + 3 + 3)
        est = gate_seconds / n_gate_evals * n_full_evals
        print(f"[gate] duration {gate_seconds:.1f}s for {n_gate_evals} evaluations (~{gate_seconds / n_gate_evals:.1f}s each); "
              f"full run = {n_full_evals} evaluations (~{est:.0f}s)")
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
        try:
            for scenario in SCENARIO_CONFIGS:
                for req_cfg in REQUEST_CONFIGS:
                    for setting in SETTINGS:
                        for pn in POLICY_NAMES:
                            if pn in results[scenario][req_cfg][setting]:
                                continue  # gate entries (published / baseline) reused
                            run_cell(scenario, req_cfg, setting, pn)
                        print(f"[{scenario}/{req_cfg}/{setting}] done (elapsed {time.time() - started:.0f}s)", flush=True)
        except RuntimeError as exc:
            print(f"STOP: {exc}", file=sys.stderr)
            return 6
        rc = check_stops()
        if rc:
            return rc

    # ---- Ratios to reuse-first (all costs negative; > 1 = costlier than reuse-first) ----
    ratios: dict[str, Any] = {}
    for scenario in SCENARIO_CONFIGS:
        ratios[scenario] = {}
        for req_cfg in REQUEST_CONFIGS:
            ratios[scenario][req_cfg] = {}
            for setting in SETTINGS:
                cell = results[scenario][req_cfg][setting]
                rf = cell["reuse_first"]["metrics"]["total_reward_mean"]
                od = cell["old_dqn"]["metrics"]["total_reward_mean"]
                nd = cell["new_dqn"]["metrics"]["total_reward_mean"]
                per_new = {k: v["total_reward_mean"] / rf for k, v in cell["new_dqn"]["per_checkpoint"].items()}
                per_old = {k: v["total_reward_mean"] / rf for k, v in cell["old_dqn"]["per_checkpoint"].items()}
                ratios[scenario][req_cfg][setting] = {
                    "reuse_first": rf,
                    "old_dqn": od,
                    "new_dqn": nd,
                    "old_dqn_cost_over_reuse_first": od / rf,
                    "new_dqn_cost_over_reuse_first": nd / rf,
                    "new_dqn_cost_over_old_dqn": nd / od,
                    "new_dqn_per_checkpoint_cost_over_reuse_first": per_new,
                    "old_dqn_per_checkpoint_cost_over_reuse_first": per_old,
                    "new_dqn_min_max_checkpoint_ratio": [min(per_new.values()), max(per_new.values())],
                    "new_dqn_beats_reuse_first_pooled": bool(nd / rf < 1.0),
                    "n_new_checkpoints_beating_reuse_first": int(sum(1 for v in per_new.values() if v < 1.0)),
                    "reuse_per_episode_mean": {
                        "reuse_first": cell["reuse_first"]["metrics"]["action_counts_per_episode_mean"]["REUSE"],
                        "old_dqn": cell["old_dqn"]["metrics"]["action_counts_per_episode_mean"]["REUSE"],
                        "new_dqn": cell["new_dqn"]["metrics"]["action_counts_per_episode_mean"]["REUSE"],
                    },
                }

    end_dt = datetime.now(timezone.utc)
    status = _git("status", "--porcelain")
    script_path = Path(__file__).resolve()
    hash_targets: dict[str, Path] = {
        "data/raw/rt_iot2022/RT_IOT2022.csv": CSV_PATH,
        "configs/default.yaml": _REPO_ROOT / "configs" / "default.yaml",
        "configs/scenarios/s3_degradation.yaml": _REPO_ROOT / "configs" / "scenarios" / "s3_degradation.yaml",
        PROFILES_PATH: _REPO_ROOT / PROFILES_PATH,
        "configs/floor_tables/report_table.yaml": _REPO_ROOT / "configs" / "floor_tables" / "report_table.yaml",
        "docs/post_submission_dqn_retrain_profiles_train_log.json": TRAIN_LOG_PATH,
        "docs/post_submission_profiles_checkpoints_sha256.txt": NEW_HASHES_PATH,
        "experiments/post_submission_eval_retrained_profiles.py": script_path,
        "experiments/post_submission_retrain_profiles.py": _REPO_ROOT / "experiments" / "post_submission_retrain_profiles.py",
        "experiments/post_submission_tenant_profiles.py": _REPO_ROOT / "experiments" / "post_submission_tenant_profiles.py",
        "experiments/post_submission_real_transition.py": _REPO_ROOT / "experiments" / "post_submission_real_transition.py",
        "experiments/post_submission_floor_table_comparison.py": _REPO_ROOT / "experiments" / "post_submission_floor_table_comparison.py",
        "experiments/harness.py": _REPO_ROOT / "experiments" / "harness.py",
        "env/environment.py": _REPO_ROOT / "env" / "environment.py",
        "env/request_generator.py": _REPO_ROOT / "env" / "request_generator.py",
        "forecaster/rt_iot_replay.py": _REPO_ROOT / "forecaster" / "rt_iot_replay.py",
    }
    profiles_doc = [
        {k: (list(v) if isinstance(v, tuple) else v) for k, v in p.items()} for p in load_tenant_profiles(PROFILES_PATH)
    ]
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
            "request_configs": REQUEST_CONFIGS,
            "tenant_profiles_path": PROFILES_PATH,
            "floor_table": "report (no floor_table_path; built-in default)",
            "old_dqn_checkpoints": {sc: [p.relative_to(_REPO_ROOT).as_posix() for p in ps] for sc, ps in old_paths.items()},
            "new_dqn_checkpoints": {sc: [p.relative_to(_REPO_ROOT).as_posix() for p in ps] for sc, ps in new_paths.items()},
            "checkpoint_sha256_old_and_lstm": old_hashes,
            "checkpoint_sha256_new": new_hashes,
            "checkpoint_sha256_all_12_dqn": {**{k: v for k, v in old_hashes.items() if "lstm" not in k}, **new_hashes},
            "old_hashes_verified_against": "docs/checkpoints_sha256.txt",
            "new_hashes_verified_against": "docs/post_submission_profiles_checkpoints_sha256.txt and the train log",
            "sha256": {name: _sha256(p) for name, p in hash_targets.items()},
            "n_evaluations": n_full_evals,
            "start_time_utc": start_dt.isoformat(),
            "end_time_utc": end_dt.isoformat(),
            "duration_seconds": time.time() - started,
            "gate_duration_seconds": gate_seconds,
        },
        "assumptions": ASSUMPTIONS,
        "ratio_definitions": {
            "x_cost_over_reuse_first": "policy total_reward_mean / Reuse-first total_reward_mean in the same scenario, request config and setting "
                                       "(both negative; > 1 = costlier than reuse-first, < 1 = cheaper)",
            "dqn_pooling": "mean of the three checkpoint means, each over 8 eval seeds (= mean over the 24 pooled episodes)",
        },
        "tenant_profiles": profiles_doc,
        "gate": gate,
        "ratios": ratios,
        "scenarios": results,
    }
    RESULTS_PATH.write_text(json.dumps(payload, indent=1))
    print(f"Wrote {RESULTS_PATH}  (elapsed {time.time() - started:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
