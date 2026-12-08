"""
experiments/post_submission_tenant_profiles.py

POST-SUBMISSION (8 Dec 2026). NOT part of the submitted report or paper;
the report's numbers are frozen and unchanged by this script. Evaluation only:
nothing is trained, no checkpoint is written (checkpoints are loaded read-only
exactly as T6/T7 load them).

Fixes 2a + 2b. The published S1/S2/S3 request stream draws each request's tenant
and sensitivity class independently, and flags a request `hybrid_mandatory` with a
coin flip (probability 0.2). This script measures what changes when
  * `tenant_profiles_path` (2a): requests come from ten named tenants with a fixed,
    sourced class (configs/tenant_profiles/india_sectors.yaml), and
  * `hybrid_mandatory_mode: from_floor` (2b): a request counts as
    hybrid-mandatory iff its own floor (class x ratcheted posture) is SERVE_HYBRID.

Grid: scenarios S1 and S3; eval seeds 900-907 (250 decisions each); floor table `report`.
  Request configs: published (neither key), profiles, from_floor, profiles_from_floor.
  Traffic settings (imported from T7): baseline (published replay offsets, all benign) and
    transition_t125 (the replay starts 125 rows before the real benign->attack boundary).
  Policies: ReuseFirst, AlwaysPQC, StaticThreshold(0.9), AlwaysHybrid, masked DQN
    (S1 dqn_s1_seed{1,4,7}.pt; S3 s3_masked_seed{1,4,7}.pt; pooled, headline = mean of the
    three checkpoint means, as published). The DQN was trained on the random stream with
    coin-flip mandatory flags; every DQN number under another config is that fixed policy
    evaluated off its training distribution.

Per scenario x config x setting x policy: total reward mean/std and ratio to the same policy
under `published` (same setting); regret events and waiting steps; deferred requests split
by the floor they had (SERVE_HYBRID vs lower; the floor is recomputed independently of the
flag at the moment of deferral, from class and current/ratcheted posture); class and posture
shares; forced-rekey ratio; fresh keys; action mix; floor_violations; T6's consistency check
(recorded policy_floor == table cell).

Reproduction gate (runs first): `published` x `baseline` must reproduce the published S1/S3
numbers to 2 decimals. On failure only docs/post_submission_tenant_profiles_GATE_FAILED.json is
written and the exit status is 2.

Imported (not restated) from T6/T7: recording wrapper, provider tracker, setting factory and
offsets, DQN loading, checkpoint-hash check, hashing, git helper, gate constants, metrics.

Run (from the repo root):
    python -m experiments.post_submission_tenant_profiles
    python -m experiments.post_submission_tenant_profiles --gate-only   # gate + timing, writes nothing

Reads (never writes) checkpoints, data/raw/rt_iot2022/RT_IOT2022.csv, configs and
docs/checkpoints_sha256.txt. Writes only docs/post_submission_tenant_profiles_results.json;
refuses (exit 3) if it exists. Exit codes: 0 ok, 2 gate failed, 3 refused / missing input /
checkpoint hash mismatch, 4 policy_floor inconsistent with the table, 5 floor_violations != 0,
6 deferral bookkeeping disagrees with the harness's regret count.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from agents.baselines import AlwaysHybridPolicy, AlwaysPQCPolicy, StaticThresholdPolicy
from agents.reuse_first import ReuseFirstPolicy
from env.contracts import Action, SensitivityClass, ThreatPosture
from env.deferral_queue import DeferralQueue
from env.environment import SmartKeyNetEnv
from env.request_generator import load_tenant_profiles
from experiments.harness import ScenarioResult, run_scenario
from experiments.post_submission_floor_table_comparison import (
    CHECKPOINT_HASHES_PATH,
    CSV_PATH,
    GATE_PUBLISHED,
    POLICY_NAMES,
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
from experiments.remeasure_baselines import EPISODE_STEPS, EVAL_SEEDS, LSTM_CHECKPOINT, combined_replay_features
from experiments.train import GreedyDQNPolicy, load_full_config
from forecaster.rt_iot_replay import held_out_replay_rows

_REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_PATH = _REPO_ROOT / "docs" / "post_submission_tenant_profiles_results.json"
GATE_FAILED_PATH = _REPO_ROOT / "docs" / "post_submission_tenant_profiles_GATE_FAILED.json"

LABEL = "POST-SUBMISSION (2026-12-08): not part of the submitted report or paper"
COMMAND = "python -m experiments.post_submission_tenant_profiles"

SCENARIO_CONFIGS: dict[str, str | None] = {"S1": None, "S3": "configs/scenarios/s3_degradation.yaml"}
PROFILES_PATH = "configs/tenant_profiles/india_sectors.yaml"

# request config name -> extra config keys
REQUEST_CONFIGS: dict[str, dict[str, str]] = {
    "published": {},
    "profiles": {"tenant_profiles_path": PROFILES_PATH},
    "from_floor": {"hybrid_mandatory_mode": "from_floor"},
    "profiles_from_floor": {"tenant_profiles_path": PROFILES_PATH, "hybrid_mandatory_mode": "from_floor"},
}
SETTINGS = {k: T7_SETTINGS[k] for k in ("baseline", "transition_t125")}

ASSUMPTIONS = [
    "The class mix of the named tenants (S3 20 %, S2 30 %, S1 30 %, S0 20 %) and the equal traffic weight 1.0 are judgments, "
    "not data; the mix sweep is a later step (fix 2c). Class assignments cite retention rules (source) or the author's judgment "
    "(judgment), tagged per tenant in configs/tenant_profiles/india_sectors.yaml; retention periods are a proxy for confidentiality lifetime.",
    "The masked-DQN checkpoints were trained on the random per-request stream with coin-flip hybrid_mandatory flags under the `report` "
    "floor table; every DQN number under profiles / from_floor is that fixed policy evaluated off its training distribution.",
    "pqc_capable is set true for all named tenants; it is generated but not used by the environment or the agents.",
    "Label -> posture mapping, replay offsets and the benign/attack splice are as in T7 (docs/post_submission_real_transition.md); "
    "`transition_t125` is T7's setting of the same name (replay start B - 125 + (seed - 900)).",
    "Deferred-request floor: recomputed at the moment of deferral as table[(class, max(current posture, ratcheted posture))], independently of "
    "the request's hybrid_mandatory flag. For pre-screen deferrals (published / profiles) this is the floor the request would have been given.",
    "from_floor skips the coin-flip pre-screen; a request is deferred only when its mask is empty (floor SERVE_HYBRID, pool cannot cover a draw, "
    "no reusable key). A hybrid-floor request that has a reusable hybrid key is served by REUSE instead of being deferred.",
    "RT-IoT2022 is a single IoT testbed; nothing here is a general detection claim.",
]


# ---------------------------------------------------------------------------
# Deferral spy: records, for every request that enters the deferral queue, the floor it had.
# ---------------------------------------------------------------------------


class DeferralSpy:
    """Context manager. Wraps SmartKeyNetEnv.reset (to remember the live env) and DeferralQueue.enqueue
    (to record (floor, class, flag) for every enqueue). Changes no behaviour: the wrapped calls return
    exactly what the originals return."""

    def __init__(self) -> None:
        self.env: SmartKeyNetEnv | None = None
        self.records: list[tuple[int, int, bool]] = []
        self._orig_reset: Any = None
        self._orig_enqueue: Any = None

    def __enter__(self) -> "DeferralSpy":
        spy = self
        self._orig_reset = SmartKeyNetEnv.reset
        self._orig_enqueue = DeferralQueue.enqueue
        orig_reset, orig_enqueue = self._orig_reset, self._orig_enqueue

        def reset(env_self, *args, **kwargs):  # type: ignore[no-untyped-def]
            spy.env = env_self
            spy.records = []
            return orig_reset(env_self, *args, **kwargs)

        def enqueue(queue_self, request, bits_required, step, pool_fill_at_onset):  # type: ignore[no-untyped-def]
            env = spy.env
            posture = ThreatPosture.CALM
            if env is not None and env._forecaster is not None:
                posture = ThreatPosture(int(np.argmax(env._forecaster.get_threat_forecast().posture_probs)))
            floor = env._policy_table.floor(SensitivityClass(request["sensitivity_class"]), posture)
            spy.records.append((int(floor), int(request["sensitivity_class"]), bool(request["hybrid_mandatory"])))
            return orig_enqueue(queue_self, request, bits_required, step, pool_fill_at_onset)

        SmartKeyNetEnv.reset = reset  # type: ignore[method-assign]
        DeferralQueue.enqueue = enqueue  # type: ignore[method-assign]
        return self

    def __exit__(self, *exc: Any) -> None:
        SmartKeyNetEnv.reset = self._orig_reset  # type: ignore[method-assign]
        DeferralQueue.enqueue = self._orig_enqueue  # type: ignore[method-assign]

    def take(self) -> list[tuple[int, int, bool]]:
        out, self.records = self.records, []
        return out


_HYB = int(Action.SERVE_HYBRID)


def _deferral_summary(per_episode: list[list[tuple[int, int, bool]]]) -> dict[str, Any]:
    n_eps = len(per_episode)
    allrec = [r for ep in per_episode for r in ep]
    hyb = [r for r in allrec if r[0] == _HYB]
    low = [r for r in allrec if r[0] < _HYB]
    by_class = {c.name: [0, 0] for c in SensitivityClass}  # [floor HYBRID, floor lower]
    for floor, cls, _ in allrec:
        by_class[SensitivityClass(cls).name][0 if floor == _HYB else 1] += 1
    return {
        "n_deferred_total": len(allrec),
        "deferred_per_episode_mean": len(allrec) / n_eps,
        "deferred_floor_serve_hybrid_per_episode_mean": len(hyb) / n_eps,
        "deferred_floor_below_hybrid_per_episode_mean": len(low) / n_eps,
        "deferred_floor_serve_hybrid_total": len(hyb),
        "deferred_floor_below_hybrid_total": len(low),
        "share_of_deferred_with_floor_below_hybrid": (len(low) / len(allrec)) if allrec else None,
        "deferred_with_coinflip_flag_true_and_floor_below_hybrid_total": sum(1 for r in low if r[2]),
        "deferred_by_class_[floor_hybrid,floor_lower]": by_class,
    }


def _shares(rows_per_episode: list[list[tuple]]) -> dict[str, Any]:
    n = sum(len(r) for r in rows_per_episode)
    cls = Counter(row[1] for rows in rows_per_episode for row in rows)
    fl = Counter(row[2] for rows in rows_per_episode for row in rows)
    return {
        "served_class_share": {c.name: cls.get(int(c), 0) / n for c in SensitivityClass},
        "shown_floor_share": {a.name: fl.get(int(a), 0) / n for a in (Action.SERVE_CLASSICAL, Action.SERVE_PQC, Action.SERVE_HYBRID)},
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
    n_benign: int,
    stream_len: int,
    dqn_cache: dict[tuple[str, str], GreedyDQNPolicy],
    spy: DeferralSpy,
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
    deferrals: list[list[tuple[int, int, bool]]] = []
    per_ckpt: dict[str, Any] = {}
    per_seed: dict[str, dict[str, float]] = {}
    for label, inner_policy in concrete:
        rec = TransitionRecordingPolicy(inner_policy, tracker, stream_len, n_benign)
        ck: list[ScenarioResult] = []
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
            results.append(res)
            all_rows.append(rows)
            end_pos = int(tracker.last._replay_pos)
            start_row = int(tracker.factory.start_row(seed))  # type: ignore[attr-defined]
            ep = _episode_transition(rows, table, "report", start_row, end_pos, n_benign)
            ep["seed"] = seed
            ep["checkpoint"] = label
            eps.append(ep)
        per_ckpt[label] = {
            "total_reward_mean": float(np.mean([r.total_reward for r in ck])),
            "total_reward_std": float(np.std([r.total_reward for r in ck])),
        }
        per_seed[label] = {str(r.seed): float(r.total_reward) for r in ck}

    metrics = _metrics(results, all_rows)
    pooled = float(np.mean([v["total_reward_mean"] for v in per_ckpt.values()]))
    assert abs(pooled - metrics["total_reward_mean"]) < 1e-6
    analysis = _aggregate_transition(eps)
    # keep the compact aggregate; drop per-episode detail to keep the file small
    return {
        "policy": policy_name,
        "n_concrete_policies": len(concrete),
        "metrics": metrics,
        "per_checkpoint": per_ckpt if policy_name == "masked_dqn" else None,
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
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gate-only", action="store_true", help="run only the reproduction gate, print its duration, write nothing")
    args = parser.parse_args()

    start_dt = datetime.now(timezone.utc)
    started = time.time()

    ckpts: list[Path] = [Path(LSTM_CHECKPOINT)]
    for sc in SCENARIO_CONFIGS:
        ckpts.extend(dqn_checkpoint_paths(sc))
    for needed in [*ckpts, CSV_PATH, CHECKPOINT_HASHES_PATH, _REPO_ROOT / PROFILES_PATH]:
        if not Path(needed).exists():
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
    table = _table_for("report")
    features = combined_replay_features()
    rows_obj = held_out_replay_rows()
    n_benign = int(len(rows_obj.benign_features))
    stream_len = int(len(features))
    assert stream_len == n_benign + int(len(rows_obj.attack_features))
    factories = {name: SettingFactory(features, n_benign, name) for name in SETTINGS}
    offsets = {name: {str(s): factories[name].start_row(s) for s in EVAL_SEEDS} for name in SETTINGS}

    dqn_cache: dict[tuple[str, str], GreedyDQNPolicy] = {}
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
            e = evaluate_entry(policy_name, scenario, cfg, tracker, table, n_benign, stream_len, dqn_cache, spy)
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

        # ---- Reproduction gate: published x baseline ----
        t0 = time.time()
        gate: dict[str, Any] = {}
        gate_ok = True
        try:
            for scenario in SCENARIO_CONFIGS:
                gate[scenario] = {}
                for pn in POLICY_NAMES:
                    e = run_cell(scenario, "published", "baseline", pn)
                    got = e["metrics"]["total_reward_mean"]
                    pub = GATE_PUBLISHED[scenario][pn]
                    match = abs(round(got, 2) - pub) < 1e-6
                    gate_ok = gate_ok and match
                    gate[scenario][pn] = {"measured_total_reward_mean": got, "published": pub, "match": bool(match)}
                    print(f"[gate] {scenario} {pn:22s} measured={got:>12.4f} published={pub:>12.2f} -> {'MATCH' if match else 'MISMATCH'}")
        except RuntimeError as exc:
            print(f"STOP: {exc}", file=sys.stderr)
            return 6
        # the S3 always-hybrid regret count the published tables report (23.375)
        regret_s3_ah = results["S3"]["published"]["baseline"]["always_hybrid"]["metrics"]["regret_events"]["mean"]
        gate["S3_always_hybrid_regret_events_mean"] = {"measured": regret_s3_ah, "published": 23.375, "match": abs(regret_s3_ah - 23.375) < 1e-9}
        print(f"[gate] S3 always_hybrid regret_events mean = {regret_s3_ah} (published 23.375)")
        gate_ok = gate_ok and gate["S3_always_hybrid_regret_events_mean"]["match"]
        gate["all_match"] = gate_ok
        gate_seconds = time.time() - t0
        n_gate_evals = len(SCENARIO_CONFIGS) * (4 + 3)
        n_full_evals = len(SCENARIO_CONFIGS) * len(REQUEST_CONFIGS) * len(SETTINGS) * (4 + 3)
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
                        print(f"[{scenario}/{req_cfg}/{setting}] done (elapsed {time.time() - started:.0f}s)")
        except RuntimeError as exc:
            print(f"STOP: {exc}", file=sys.stderr)
            return 6
        rc = check_stops()
        if rc:
            return rc

    # ---- Ratios to `published` (same scenario, setting, policy; both negative, >1 = costlier) ----
    for scenario in SCENARIO_CONFIGS:
        for req_cfg in REQUEST_CONFIGS:
            for setting in SETTINGS:
                for pn in POLICY_NAMES:
                    m = results[scenario][req_cfg][setting][pn]["metrics"]
                    base = results[scenario]["published"][setting][pn]["metrics"]["total_reward_mean"]
                    m["ratio_to_published_same_setting"] = m["total_reward_mean"] / base

    rf_vs_dqn: dict[str, Any] = {}
    for scenario in SCENARIO_CONFIGS:
        rf_vs_dqn[scenario] = {}
        for req_cfg in REQUEST_CONFIGS:
            rf_vs_dqn[scenario][req_cfg] = {}
            for setting in SETTINGS:
                rf = results[scenario][req_cfg][setting]["reuse_first"]["metrics"]["total_reward_mean"]
                dq = results[scenario][req_cfg][setting]["masked_dqn"]["metrics"]["total_reward_mean"]
                rf_vs_dqn[scenario][req_cfg][setting] = {"reuse_first": rf, "masked_dqn": dq, "dqn_cost_over_reuse_first": dq / rf}

    end_dt = datetime.now(timezone.utc)
    status = _git("status", "--porcelain")
    script_path = Path(__file__).resolve()
    hash_targets: dict[str, Path] = {
        "data/raw/rt_iot2022/RT_IOT2022.csv": CSV_PATH,
        "configs/default.yaml": _REPO_ROOT / "configs" / "default.yaml",
        "configs/scenarios/s3_degradation.yaml": _REPO_ROOT / "configs" / "scenarios" / "s3_degradation.yaml",
        PROFILES_PATH: _REPO_ROOT / PROFILES_PATH,
        "configs/floor_tables/report_table.yaml": _REPO_ROOT / "configs" / "floor_tables" / "report_table.yaml",
        "experiments/post_submission_tenant_profiles.py": script_path,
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
        "dqn_note": "DQN checkpoints were trained on the random per-request stream (coin-flip hybrid_mandatory) under the `report` table; "
                    "S1/S3 DQN rows pool 3 checkpoints x 8 seeds (headline = mean of the 3 checkpoint means, as published). "
                    "Under profiles / from_floor the DQN is evaluated off its training distribution.",
        "ratio_definitions": {
            "ratio_to_published_same_setting": "total_reward_mean / total_reward_mean of the same policy, scenario and setting under the `published` request config (both negative; >1 = costlier)",
            "dqn_cost_over_reuse_first": "masked-DQN total_reward_mean / Reuse-first total_reward_mean (both negative; >1 = DQN costlier)",
        },
        "tenant_profiles": profiles_doc,
        "gate": gate,
        "reuse_first_vs_dqn": rf_vs_dqn,
        "scenarios": results,
    }
    RESULTS_PATH.write_text(json.dumps(payload, indent=1))
    print(f"Wrote {RESULTS_PATH}  (elapsed {time.time() - started:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
