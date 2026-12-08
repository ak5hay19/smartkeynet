"""
experiments/post_submission_posture_rule.py

POST-SUBMISSION (8 Dec 2026). NOT part of the submitted report or paper; the report's numbers are frozen and
unchanged by this script. Evaluation only: nothing is trained, no checkpoint is written (all 12 DQN checkpoints and
the LSTM are loaded read-only; their SHA-256 are checked first).

Question (T12, fix 6c). T7 found that on real attack traffic the posture reaches HIGH about 3 decisions after the first
attack-labelled row, and that during those decisions the shown floor is below the floor the attack needs (0.84-2.67 % of
attack-time decisions in S1/S3). Can an optional, simple rule for mapping the threat score to a posture (the optional
`posture_rule` config key, env/masking.py::PostureRule) remove that gap, and what does it cost in false or early
escalations and in key cost? Any detector has some lag; the deliverable is a trade-off table plus a mechanically chosen
recommendation. Default behaviour (key absent) is untouched.

Variants (fixed grid): published (key absent); high_0.60 / high_0.50 / high_0.40 / high_0.30 (elevated 0.25, HIGH at that
score, no trigger); rise_d0.15 / rise_d0.30 (thresholds 0.25 / 0.75 plus a rise trigger: score >= 0.25 and a rise of
>= delta over the score 3 decisions earlier -> HIGH).
Grid: scenarios S1 and S3; settings baseline, transition_t50, transition_t125, transition_t200, steady_attack (T7);
request config `profiles_from_floor` (T8/T9's realistic setup); policies ReuseFirst, AlwaysPQC, StaticThreshold(0.9),
AlwaysHybrid, old DQN (the published checkpoints, pooled) and new DQN (T9's retrained checkpoints, pooled); eval seeds
900-907 (250 decisions); floor table `report`. `--quick` drops transition_t50 and transition_t200.

Per cell it records T7's under-protection (shown floor and delivered tier below the label floor), T7's detection lag,
early/false escalation (benign-labelled decisions under a ratcheted HIGH posture, HIGH reached before the first attack row,
share of `baseline` decisions at ELEVATED or HIGH), cost (mean total reward, ratio to the same policy under `published`, ratio
to reuse-first), regret / waiting counts and floor_violations (must be 0).

Reused (imported, not restated): T6 recording wrapper / provider tracker / metrics / DQN loading / hash check / gate
constants; T7 setting factory and offsets, recording policy, `_episode_transition`, `_aggregate_transition`; T8 request configs;
T9 request-config subset, checkpoint paths and the new-checkpoint hash check. Restated here (cannot be imported), and why:
  * the per-cell entry loop (it follows T9's `evaluate_concrete`; it must build a fresh variant posture rule per episode, and
    it drops T9's deferral spy, which this question does not need);
  * the posture reconstruction. T6's `_episode_part_a` (called by T7's `_episode_transition`) hard-codes the published argmax
    rule via the module-level function `posture_of`. For each episode this script temporarily replaces
    `experiments.post_submission_floor_table_comparison.posture_of` by a function that applies the variant's
    `PostureRule` (the same class the environment uses, fed the recorded scores in decision order) and restores it
    afterwards, asserting one call per decision. T6's consistency check (recorded policy_floor == table[(class, ratcheted
    posture)], exit 4) therefore verifies the reconstruction end to end, including the rise trigger's history.
  * `_episode_extras` (benign-decision counts under HIGH, over-protection), which no earlier script measured.

Reproduction gate (runs first; nothing else runs if it fails):
  (a) `published` variant x `published` request config x `baseline`: S1/S3 numbers for the four rules and the old DQN to
      2 decimals (as T9), plus S3 always_hybrid regret events 23.375.
  (b) `published` variant x `published` request config x the four T7 transition/steady settings: T7's total reward, shown-floor
      and delivered-tier under-protection counts and lag to HIGH, for the four rules and the old DQN (T7's `masked_dqn`),
      from docs/post_submission_real_transition_results.json (T7 used the random request stream, i.e. `published`).
  (c) `published` variant x `profiles_from_floor` x all five settings x all six policies: T9's total reward, under-protection
      counts and lag to HIGH from docs/post_submission_dqn_retrain_profiles_results.json (T9 measured this request config).
  On failure only docs/post_submission_posture_rule_GATE_FAILED.json is written and the exit status is 2. Cells computed in the
  gate are reused in the grid.

Run (from the repo root):
    python -m experiments.post_submission_posture_rule
    python -m experiments.post_submission_posture_rule --gate-only   # gate only, prints seconds, writes nothing
    python -m experiments.post_submission_posture_rule --time-one    # gate + one variant x one setting, prints seconds, writes nothing
    python -m experiments.post_submission_posture_rule --quick       # drops transition_t50 and transition_t200

Reads (never writes) checkpoints, data/raw/rt_iot2022/RT_IOT2022.csv, configs, docs/checkpoints_sha256.txt,
docs/post_submission_profiles_checkpoints_sha256.txt, the T7 and T9 results and the T9 train log. Writes only
docs/post_submission_posture_rule_results.json; refuses (exit 3) if it exists. Exit codes: 0 ok, 2 gate failed, 3 refused /
missing input / checkpoint hash mismatch, 4 policy_floor inconsistent with the table under the variant's rule,
5 floor_violations != 0.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch

import experiments.post_submission_floor_table_comparison as t6
from agents.baselines import AlwaysHybridPolicy, AlwaysPQCPolicy, StaticThresholdPolicy
from agents.reuse_first import ReuseFirstPolicy
from env.contracts import SensitivityClass, ThreatPosture
from env.masking import PostureRule
from experiments.harness import ScenarioResult, run_scenario
from experiments.post_submission_eval_retrained_profiles import (
    NEW_HASHES_PATH,
    REQUEST_CONFIGS as T9_REQUEST_CONFIGS,
    SETTINGS as T9_SETTINGS,
    check_new_checkpoint_hashes,
    new_checkpoint_paths,
)
from experiments.post_submission_floor_table_comparison import (
    CHECKPOINT_HASHES_PATH,
    CSV_PATH,
    GATE_PUBLISHED,
    ProviderTracker,
    _ANCHORS,
    _TEMPERATURE,
    _build_dqn_policy,
    _git,
    _metrics,
    _sha256,
    _table_for,
    check_checkpoint_hashes,
    dqn_checkpoint_paths,
)
from experiments.post_submission_real_transition import (
    SETTINGS as T7_SETTINGS_ALL,
    SettingFactory,
    TransitionRecordingPolicy,
    _aggregate_transition,
    _episode_transition,
)
from experiments.post_submission_retrain_profiles import LOG_PATH as TRAIN_LOG_PATH
from experiments.post_submission_tenant_profiles import PROFILES_PATH, SCENARIO_CONFIGS
from experiments.remeasure_baselines import EPISODE_STEPS, EVAL_SEEDS, LSTM_CHECKPOINT, combined_replay_features
from experiments.train import GreedyDQNPolicy, load_full_config
from forecaster.rt_iot_replay import held_out_replay_rows

_REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_PATH = _REPO_ROOT / "docs" / "post_submission_posture_rule_results.json"
GATE_FAILED_PATH = _REPO_ROOT / "docs" / "post_submission_posture_rule_GATE_FAILED.json"
T7_RESULTS_PATH = _REPO_ROOT / "docs" / "post_submission_real_transition_results.json"
T9_RESULTS_PATH = _REPO_ROOT / "docs" / "post_submission_dqn_retrain_profiles_results.json"

LABEL = "POST-SUBMISSION (2026-12-08): not part of the submitted report or paper"
COMMAND = "python -m experiments.post_submission_posture_rule"

_RISE = {"min_score": 0.25, "lookback": 3, "escalate_to": "HIGH"}
VARIANTS: dict[str, dict[str, Any] | None] = {
    "published": None,
    "high_0.60": {"elevated_threshold": 0.25, "high_threshold": 0.60},
    "high_0.50": {"elevated_threshold": 0.25, "high_threshold": 0.50},
    "high_0.40": {"elevated_threshold": 0.25, "high_threshold": 0.40},
    "high_0.30": {"elevated_threshold": 0.25, "high_threshold": 0.30},
    "rise_d0.15": {"elevated_threshold": 0.25, "high_threshold": 0.75, "rise_trigger": {**_RISE, "delta": 0.15}},
    "rise_d0.30": {"elevated_threshold": 0.25, "high_threshold": 0.75, "rise_trigger": {**_RISE, "delta": 0.30}},
}
REQUEST_CONFIGS = {k: T9_REQUEST_CONFIGS[k] for k in ("profiles_from_floor", "published")}
MAIN_REQUEST_CONFIG = "profiles_from_floor"
SETTINGS = dict(T9_SETTINGS)  # baseline, transition_t50, transition_t125, transition_t200, steady_attack (T7's)
QUICK_DROP = ("transition_t50", "transition_t200")
RULES = ["reuse_first", "always_pqc", "static_threshold_0.9", "always_hybrid"]
POLICY_NAMES = [*RULES, "old_dqn", "new_dqn"]
GATE_POLICY_NAMES = [*RULES, "old_dqn"]
T7_POLICY_KEY = {"old_dqn": "masked_dqn"}  # T7's name for the pooled published DQN

ELIGIBLE_MAX_REUSE_FIRST_RATIO = 1.05
TIME_ONE_VARIANT = "high_0.50"
TIME_ONE_SETTING = "transition_t125"
BUDGET_SECONDS = 15 * 60

ASSUMPTIONS = [
    "Label -> posture mapping: an attack-labelled replay row is assumed to require posture HIGH and a benign row posture CALM; the 'label floor' "
    "is table[(class, HIGH if attack else CALM)] (as T7). This mapping is an assumption of this measurement, not a property of the report's design.",
    "Early / false escalation counts decisions served under a ratcheted HIGH posture while the replay row is benign-labelled. 'HIGH floor' means the "
    "HIGH column of the floor table; for class S3 the floor is hybrid at every posture, so posture, not floor value, is what is counted.",
    "The thresholds (0.25 fixed; HIGH at 0.60 / 0.50 / 0.40 / 0.30; rise deltas 0.15 / 0.30) were fixed before the run, but they are judged on the same "
    "RT-IoT2022 stream they are evaluated on: there is no held-out split, so a variant that looks good here is tuned to this data.",
    "Both DQN families were trained on the published posture rule (argmax). Their input includes `policy_floor`, which depends on the posture, so a variant "
    "changes the DQN's input as well as its mask (the raw `threat_score` input is unchanged); their results under a variant are a fixed policy "
    "off its training distribution.",
    "The benign/attack boundary at row B is a splice of two parts of the capture (T7), and the 8 offsets per setting differ by one row, so the 8 episodes "
    "are not independent draws. RT-IoT2022 is a single IoT testbed; nothing here is a general detection claim.",
    "The rise trigger's history has one entry per `_prepare_decision` call (one per decision, plus any decision deferred by masking gap #2). The reconstruction "
    "feeds the recorded decisions only; T6's floor-consistency check (exit 4) would flag any disagreement.",
    "The dashboard modules still use argmax(posture_probs) (dashboard/explain.py, render_living_system_demo.py, render_migration_wave_demo.py, "
    "experiments/phase4b_s6.py, experiments/post_submission_tenant_profiles.py's spy); they were not changed.",
]


# ---------------------------------------------------------------------------
# Variant-aware posture reconstruction
# ---------------------------------------------------------------------------


def _probs(score: float) -> list[float]:
    """The provider's RBF-softmax over the anchors (env/forecast_provider.py::get_threat_forecast), using T6's constants."""
    logits = -((score - _ANCHORS) ** 2) / _TEMPERATURE
    e = np.exp(logits - logits.max())
    return (e / e.sum()).tolist()


class _Calls:
    n = 0


@contextmanager
def variant_posture_of(rule_cfg: dict[str, Any] | None) -> Iterator[_Calls]:
    """Temporarily replace T6's module-level `posture_of` (used by `_episode_part_a`, hence by T7's `_episode_transition`)
    with the variant's rule. Fresh `PostureRule` per use, so the rise trigger's history starts empty each episode."""
    rule = PostureRule(rule_cfg)
    calls = _Calls()

    def posture_of(threat_score: float) -> int:
        calls.n += 1
        return int(rule.posture(float(threat_score), _probs(float(threat_score))))

    original = t6.posture_of
    t6.posture_of = posture_of  # type: ignore[assignment]
    try:
        yield calls
    finally:
        t6.posture_of = original  # type: ignore[assignment]


def _episode_extras(rows: list[tuple], rule_cfg: dict[str, Any] | None, table: dict) -> dict[str, Any]:
    """Early/false escalation and over-protection counts on benign-labelled decisions (ratcheted posture)."""
    rule = PostureRule(rule_cfg)
    running = 0
    n_benign = benign_high = benign_elev_or_high = benign_over = 0
    for r in rows:
        score, cls, shown, is_attack = r[0], r[1], r[2], r[6]
        running = max(running, int(rule.posture(score, _probs(score))))
        if not is_attack:
            n_benign += 1
            benign_high += running == int(ThreatPosture.HIGH)
            benign_elev_or_high += running >= int(ThreatPosture.ELEVATED)
            benign_over += shown > int(table[(SensitivityClass(cls), ThreatPosture.CALM)])
    return {
        "n_benign_decisions_extra": int(n_benign),
        "n_benign_decisions_under_ratcheted_HIGH": int(benign_high),
        "n_benign_decisions_under_ratcheted_ELEVATED_or_HIGH": int(benign_elev_or_high),
        "n_benign_decisions_shown_floor_above_label_floor": int(benign_over),
    }


# ---------------------------------------------------------------------------
# One cell = (scenario, request config, setting, policy, variant)
# ---------------------------------------------------------------------------


def evaluate_cell(
    policy_name: str,
    concrete: list[tuple[str, Any]],
    scenario: str,
    config: dict[str, Any],
    tracker: ProviderTracker,
    table: dict,
    n_benign: int,
    stream_len: int,
    rule_cfg: dict[str, Any] | None,
) -> dict[str, Any]:
    results: list[ScenarioResult] = []
    all_rows: list[list[tuple]] = []
    eps: list[dict[str, Any]] = []
    per_ckpt: dict[str, Any] = {}
    per_seed: dict[str, dict[str, float]] = {}
    is_dqn = policy_name.endswith("_dqn")
    for label, inner_policy in concrete:
        rec = TransitionRecordingPolicy(inner_policy, tracker, stream_len, n_benign)
        ck: list[ScenarioResult] = []
        for seed in EVAL_SEEDS:
            rec.start_episode()
            res = run_scenario(rec, scenario, config, seed, forecast_provider_factory=tracker)
            rows = list(rec.rows)
            end_pos = int(tracker.last._replay_pos)
            start_row = int(tracker.factory.start_row(seed))  # type: ignore[attr-defined]
            with variant_posture_of(rule_cfg) as calls:
                ep = _episode_transition(rows, table, "report", start_row, end_pos, n_benign)
            if calls.n != len(rows):
                raise RuntimeError(f"posture reconstruction called {calls.n} times for {len(rows)} decisions")
            ep.update(_episode_extras(rows, rule_cfg, table))
            ep["seed"] = seed
            ep["checkpoint"] = label
            eps.append(ep)
            ck.append(res)
            results.append(res)
            all_rows.append(rows)
        per_ckpt[label] = {
            "total_reward_mean": float(np.mean([r.total_reward for r in ck])),
            "total_reward_std": float(np.std([r.total_reward for r in ck])),
        }
        per_seed[label] = {str(r.seed): float(r.total_reward) for r in ck}

    metrics = _metrics(results, all_rows)
    pooled = float(np.mean([v["total_reward_mean"] for v in per_ckpt.values()]))
    assert abs(pooled - metrics["total_reward_mean"]) < 1e-6
    analysis = _aggregate_transition(eps)
    n_ben = sum(e["n_benign_decisions_extra"] for e in eps)
    extras = {
        "n_benign_decisions": int(n_ben),
        "n_benign_decisions_under_ratcheted_HIGH": int(sum(e["n_benign_decisions_under_ratcheted_HIGH"] for e in eps)),
        "n_benign_decisions_under_ratcheted_ELEVATED_or_HIGH": int(
            sum(e["n_benign_decisions_under_ratcheted_ELEVATED_or_HIGH"] for e in eps)
        ),
        "n_benign_decisions_shown_floor_above_label_floor": int(
            sum(e["n_benign_decisions_shown_floor_above_label_floor"] for e in eps)
        ),
        "n_episodes_with_benign_decisions_under_HIGH": int(sum(1 for e in eps if e["n_benign_decisions_under_ratcheted_HIGH"] > 0)),
    }
    compact = [
        {
            "seed": e["seed"],
            "checkpoint": e["checkpoint"],
            "lag_to_ELEVATED": e["detection_lag_to_ELEVATED"],
            "lag_to_HIGH": e["detection_lag_to_HIGH"],
            "first_HIGH_decision": e["first_decision_reaching_HIGH"],
            "first_attack_decision": e["first_attack_labelled_decision"],
            "shown_below_label": e["n_shown_floor_below_label_floor"],
            "delivered_below_label": e["n_delivered_tier_below_label_floor"],
            "benign_decisions_under_HIGH": e["n_benign_decisions_under_ratcheted_HIGH"],
        }
        for e in eps
    ]
    mismatch_examples = [m for e in eps for m in e["mismatch_examples"]][:5]
    return {
        "policy": policy_name,
        "n_concrete_policies": len(concrete),
        "n_episodes": len(eps),
        "metrics": metrics,
        "per_checkpoint": per_ckpt if is_dqn else None,
        "total_reward_per_seed": per_seed,
        "analysis": analysis,
        "escalation": extras,
        "per_episode": compact,
        "mismatch_examples": mismatch_examples,
    }


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-6 * max(1.0, abs(b))


def _compare_to_prior(cell: dict[str, Any], prior_metrics: dict, prior_under: dict, prior_lag_high: dict) -> dict[str, Any]:
    """Compare a recomputed cell to an earlier script's stored values (total reward, under-protection counts, lag to HIGH)."""
    mine_under = cell["analysis"]["under_protected"]
    mine_lag = cell["analysis"]["detection_lag_to_HIGH"]
    reward_ok = _close(cell["metrics"]["total_reward_mean"], prior_metrics["total_reward_mean"])
    shown_ok = mine_under["shown_floor_below_label_floor_count"] == prior_under["shown_floor_below_label_floor_count"]
    deliv_ok = mine_under["delivered_tier_below_label_floor_count"] == prior_under["delivered_tier_below_label_floor_count"]
    pm, mm = prior_lag_high["mean"], mine_lag["mean"]
    lag_ok = (pm is None and mm is None) or (pm is not None and mm is not None and abs(pm - mm) < 1e-9)
    return {
        "measured_total_reward_mean": cell["metrics"]["total_reward_mean"],
        "prior_total_reward_mean": prior_metrics["total_reward_mean"],
        "measured_shown_below": mine_under["shown_floor_below_label_floor_count"],
        "prior_shown_below": prior_under["shown_floor_below_label_floor_count"],
        "measured_delivered_below": mine_under["delivered_tier_below_label_floor_count"],
        "prior_delivered_below": prior_under["delivered_tier_below_label_floor_count"],
        "measured_lag_to_HIGH_mean": mm,
        "prior_lag_to_HIGH_mean": pm,
        "match": bool(reward_ok and shown_ok and deliv_ok and lag_ok),
    }


# ---------------------------------------------------------------------------
# Prediction from T7's stored seed-900 traces (computed from T7's JSON only; no new episodes)
# ---------------------------------------------------------------------------


def predict_from_t7_traces(t7: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for st in ("baseline", "transition_t50", "transition_t125", "transition_t200"):
        tr = t7["scenarios"]["S1"][st]["report"]["masked_dqn"]["example_trace_first_seed"]
        scores, attack = tr["threat_score"], tr["is_attack"]
        first_attack = attack.index(True) if True in attack else None
        out[st] = {
            "source": f"T7 S1 {tr['checkpoint']} seed {tr['seed']} example trace",
            "benign_score_max": float(max(s for s, a in zip(scores, attack) if not a)),
            "variants": {},
        }
        for name, cfg in VARIANTS.items():
            rule = PostureRule(cfg)
            running = 0
            first_high = None
            benign_high = 0
            for i, (s, a) in enumerate(zip(scores, attack)):
                running = max(running, int(rule.posture(s, _probs(s))))
                if running >= int(ThreatPosture.HIGH) and first_high is None:
                    first_high = i
                if not a and running == int(ThreatPosture.HIGH):
                    benign_high += 1
            out[st]["variants"][name] = {
                "first_HIGH_minus_first_attack_decision": None if (first_high is None or first_attack is None) else first_high - first_attack,
                "benign_decisions_under_HIGH": benign_high,
            }
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gate-only", action="store_true", help="run only the reproduction gate, print its duration, write nothing")
    parser.add_argument("--time-one", action="store_true", help="gate + one variant x one setting x both scenarios x all policies; print seconds; write nothing")
    parser.add_argument("--quick", action="store_true", help="drop transition_t50 and transition_t200 from the grid")
    args = parser.parse_args()

    start_dt = datetime.now(timezone.utc)
    started = time.time()
    writes = not (args.gate_only or args.time_one)

    old_paths = {sc: dqn_checkpoint_paths(sc) for sc in SCENARIO_CONFIGS}
    new_paths = {sc: new_checkpoint_paths(sc) for sc in SCENARIO_CONFIGS}
    old_all = [p for ps in old_paths.values() for p in ps]
    new_all = [p for ps in new_paths.values() for p in ps]
    for needed in [Path(LSTM_CHECKPOINT), *old_all, *new_all, CSV_PATH, CHECKPOINT_HASHES_PATH, NEW_HASHES_PATH, TRAIN_LOG_PATH,
                   T7_RESULTS_PATH, T9_RESULTS_PATH, _REPO_ROOT / PROFILES_PATH]:
        if not Path(needed).exists():
            print(f"MISSING required file: {needed}", file=sys.stderr)
            return 3
    if writes and RESULTS_PATH.exists():
        print(f"REFUSING to run: {RESULTS_PATH} already exists (nothing written).", file=sys.stderr)
        return 3
    try:
        old_hashes = check_checkpoint_hashes([Path(LSTM_CHECKPOINT), *old_all])
        new_hashes = check_new_checkpoint_hashes(new_all)
    except RuntimeError as exc:
        print(f"STOP: {exc}", file=sys.stderr)
        return 3

    t7 = json.loads(T7_RESULTS_PATH.read_text(encoding="utf-8"))
    t9 = json.loads(T9_RESULTS_PATH.read_text(encoding="utf-8"))
    prediction = predict_from_t7_traces(t7)

    settings = {k: v for k, v in SETTINGS.items() if not (args.quick and k in QUICK_DROP)}
    base_configs = {s: (load_full_config(p) if p else load_full_config()) for s, p in SCENARIO_CONFIGS.items()}
    table = _table_for("report")
    features = combined_replay_features()
    rows_obj = held_out_replay_rows()
    n_benign = int(len(rows_obj.benign_features))
    stream_len = int(len(features))
    assert stream_len == n_benign + int(len(rows_obj.attack_features))
    factories = {name: SettingFactory(features, n_benign, name) for name in T7_SETTINGS_ALL}
    offsets = {name: {str(s): factories[name].start_row(s) for s in EVAL_SEEDS} for name in settings}

    dqn_cache: dict[str, GreedyDQNPolicy] = {}
    cells: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}  # (variant, req_cfg, scenario, setting, policy)

    def run_cell(variant: str, req_cfg: str, scenario: str, setting: str, policy_name: str) -> dict[str, Any]:
        key = (variant, req_cfg, scenario, setting, policy_name)
        if key in cells:
            return cells[key]
        cfg = dict(base_configs[scenario])
        for k in ("tenant_profiles_path", "hybrid_mandatory_mode", "floor_table_path", "posture_rule"):
            assert k not in cfg, k
        cfg.update(REQUEST_CONFIGS[req_cfg])
        rule_cfg = VARIANTS[variant]
        if rule_cfg is not None:
            cfg["posture_rule"] = rule_cfg
        tracker = ProviderTracker(factories[setting])
        if policy_name in ("old_dqn", "new_dqn"):
            paths = old_paths[scenario] if policy_name == "old_dqn" else new_paths[scenario]
            concrete: list[tuple[str, Any]] = []
            for p in paths:
                k = str(p)
                if k not in dqn_cache:
                    dqn_cache[k] = _build_dqn_policy(scenario, cfg, tracker, p)
                concrete.append((p.name, dqn_cache[k]))
        else:
            inner = {
                "reuse_first": ReuseFirstPolicy,
                "always_pqc": AlwaysPQCPolicy,
                "static_threshold_0.9": lambda: StaticThresholdPolicy(0.9),
                "always_hybrid": AlwaysHybridPolicy,
            }[policy_name]()
            concrete = [(policy_name, inner)]
        cell = evaluate_cell(policy_name, concrete, scenario, cfg, tracker, table, n_benign, stream_len, rule_cfg)
        cells[key] = cell
        return cell

    def check_stops(only: list[tuple] | None = None) -> int:
        for key, c in cells.items():
            if only is not None and key not in only:
                continue
            variant, req_cfg, sc, st, pn = key
            if c["analysis"]["n_floor_mismatches"] > 0:
                print(f"STOP: policy_floor inconsistent with the table under variant {variant} ({sc}/{req_cfg}/{st}/{pn}): "
                      f"{c['analysis']['n_floor_mismatches']} decisions", file=sys.stderr)
                print(json.dumps(c["mismatch_examples"], indent=2), file=sys.stderr)
                return 4
            if c["metrics"]["floor_violations_total"] != 0:
                print(f"STOP: floor_violations={c['metrics']['floor_violations_total']} in {variant}/{sc}/{req_cfg}/{st}/{pn}", file=sys.stderr)
                return 5
        return 0

    # ------------------------- Reproduction gate -------------------------
    t0 = time.time()
    gate: dict[str, Any] = {"a_published_baseline": {}, "b_vs_T7": {}, "c_vs_T9": {}}
    gate_ok = True
    for scenario in SCENARIO_CONFIGS:
        gate["a_published_baseline"][scenario] = {}
        for pn in GATE_POLICY_NAMES:
            c = run_cell("published", "published", scenario, "baseline", pn)
            got = c["metrics"]["total_reward_mean"]
            pub = GATE_PUBLISHED[scenario]["masked_dqn" if pn == "old_dqn" else pn]
            match = abs(round(got, 2) - pub) < 1e-6
            gate_ok = gate_ok and match
            gate["a_published_baseline"][scenario][pn] = {"measured_total_reward_mean": got, "published": pub, "match": bool(match)}
            print(f"[gate a] {scenario} {pn:22s} measured={got:>12.4f} published={pub:>12.2f} -> {'MATCH' if match else 'MISMATCH'}", flush=True)
    regret = cells[("published", "published", "S3", "baseline", "always_hybrid")]["metrics"]["regret_events"]["mean"]
    gate["a_S3_always_hybrid_regret_events_mean"] = {"measured": regret, "published": 23.375, "match": abs(regret - 23.375) < 1e-9}
    gate_ok = gate_ok and gate["a_S3_always_hybrid_regret_events_mean"]["match"]
    print(f"[gate a] S3 always_hybrid regret_events mean = {regret} (published 23.375)", flush=True)

    # (b) vs T7 (random request stream = `published`), non-baseline settings
    for scenario in SCENARIO_CONFIGS:
        gate["b_vs_T7"][scenario] = {}
        for st in ("transition_t50", "transition_t125", "transition_t200", "steady_attack"):
            gate["b_vs_T7"][scenario][st] = {}
            for pn in GATE_POLICY_NAMES:
                c = run_cell("published", "published", scenario, st, pn)
                prior = t7["scenarios"][scenario][st]["report"][T7_POLICY_KEY.get(pn, pn)]
                cmp_ = _compare_to_prior(c, prior["metrics"], prior["analysis"]["under_protected"], prior["analysis"]["detection_lag_to_HIGH"])
                gate["b_vs_T7"][scenario][st][pn] = cmp_
                gate_ok = gate_ok and cmp_["match"]
                if not cmp_["match"]:
                    print(f"[gate b] MISMATCH {scenario}/{st}/{pn}: {cmp_}", flush=True)
        print(f"[gate b] {scenario} vs T7: {'all MATCH' if all(v['match'] for st in gate['b_vs_T7'][scenario].values() for v in st.values()) else 'MISMATCH'}", flush=True)

    # (c) vs T9 (profiles_from_floor), all settings, all six policies
    for scenario in SCENARIO_CONFIGS:
        gate["c_vs_T9"][scenario] = {}
        for st in SETTINGS:
            gate["c_vs_T9"][scenario][st] = {}
            for pn in POLICY_NAMES:
                c = run_cell("published", MAIN_REQUEST_CONFIG, scenario, st, pn)
                prior = t9["scenarios"][scenario][MAIN_REQUEST_CONFIG][st][pn]
                cmp_ = _compare_to_prior(c, prior["metrics"], prior["posture"]["under_protected"], prior["posture"]["detection_lag_to_HIGH"])
                gate["c_vs_T9"][scenario][st][pn] = cmp_
                gate_ok = gate_ok and cmp_["match"]
                if not cmp_["match"]:
                    print(f"[gate c] MISMATCH {scenario}/{st}/{pn}: {cmp_}", flush=True)
        print(f"[gate c] {scenario} vs T9: {'all MATCH' if all(v['match'] for st in gate['c_vs_T9'][scenario].values() for v in st.values()) else 'MISMATCH'}", flush=True)

    gate["all_match"] = bool(gate_ok)
    gate_seconds = time.time() - t0
    print(f"[gate] duration {gate_seconds:.1f}s ({len(cells)} cells); all_match={gate_ok}", flush=True)
    if not gate_ok:
        print("GATE FAILED: earlier numbers not reproduced; refusing to measure anything else.", file=sys.stderr)
        if writes or args.gate_only or args.time_one:
            GATE_FAILED_PATH.write_text(json.dumps({"label": LABEL, "gate": gate, "status": "GATE_FAILED"}, indent=2))
        return 2
    rc = check_stops()
    if rc:
        return rc
    if args.gate_only:
        return 0

    # ------------------------- Timing mode -------------------------
    if args.time_one:
        t1 = time.time()
        for scenario in SCENARIO_CONFIGS:
            for pn in POLICY_NAMES:
                run_cell(TIME_ONE_VARIANT, MAIN_REQUEST_CONFIG, scenario, TIME_ONE_SETTING, pn)
        one = time.time() - t1
        rc = check_stops()
        if rc:
            return rc
        n_var, n_set = len(VARIANTS), len(settings)
        est = one * n_var * n_set
        est_minus_published = one * (n_var - 1) * n_set
        print(f"[time-one] variant {TIME_ONE_VARIANT} x {TIME_ONE_SETTING} x S1+S3 x {len(POLICY_NAMES)} policies: {one:.1f}s")
        print(f"[time-one] full-run estimate = {one:.1f}s x {n_var} variants x {n_set} settings = {est:.0f}s = {est / 60:.1f} min "
              f"(upper bound; the published variant's cells are already computed in the gate, so the remaining work is "
              f"~{est_minus_published:.0f}s = {est_minus_published / 60:.1f} min)")
        return 0

    # ------------------------- Full grid -------------------------
    for variant in VARIANTS:
        for scenario in SCENARIO_CONFIGS:
            for st in settings:
                for pn in POLICY_NAMES:
                    run_cell(variant, MAIN_REQUEST_CONFIG, scenario, st, pn)
        print(f"[{variant}] done (elapsed {time.time() - started:.0f}s)", flush=True)
    rc = check_stops()
    if rc:
        return rc

    # ------------------------- Derived: cost ratios, summaries, recommendation -------------------------
    def cell(variant: str, scenario: str, st: str, pn: str, req: str = MAIN_REQUEST_CONFIG) -> dict[str, Any]:
        return cells[(variant, req, scenario, st, pn)]

    ratios: dict[str, Any] = {}
    for scenario in SCENARIO_CONFIGS:
        ratios[scenario] = {}
        for variant in VARIANTS:
            ratios[scenario][variant] = {}
            for st in settings:
                ratios[scenario][variant][st] = {}
                rf = cell(variant, scenario, st, "reuse_first")["metrics"]["total_reward_mean"]
                for pn in POLICY_NAMES:
                    r = cell(variant, scenario, st, pn)["metrics"]["total_reward_mean"]
                    pub = cell("published", scenario, st, pn)["metrics"]["total_reward_mean"]
                    ratios[scenario][variant][st][pn] = {
                        "total_reward_mean": r,
                        "ratio_to_published_variant_same_policy": r / pub,
                        "ratio_to_reuse_first_same_variant": r / rf,
                    }

    transition_settings = [s for s in settings if s.startswith("transition")]

    def summarise(variant: str, scenario: str, pn: str) -> dict[str, Any]:
        tcells = [cell(variant, scenario, st, pn) for st in transition_settings]
        n_att = sum(c["analysis"]["n_attack_labelled_decisions"] for c in tcells)
        shown = sum(c["analysis"]["under_protected"]["shown_floor_below_label_floor_count"] for c in tcells)
        deliv = sum(c["analysis"]["under_protected"]["delivered_tier_below_label_floor_count"] for c in tcells)
        lags = [e["lag_to_HIGH"] for c in tcells for e in c["per_episode"] if e["lag_to_HIGH"] is not None]
        eps_with_attack = sum(c["analysis"]["detection_lag_to_HIGH"]["episodes_with_attack_rows"] for c in tcells)
        benign_high = sum(c["escalation"]["n_benign_decisions_under_ratcheted_HIGH"] for c in tcells)
        benign_n = sum(c["escalation"]["n_benign_decisions"] for c in tcells)
        benign_over = sum(c["escalation"]["n_benign_decisions_shown_floor_above_label_floor"] for c in tcells)
        eps_benign_high = sum(c["escalation"]["n_episodes_with_benign_decisions_under_HIGH"] for c in tcells)
        n_eps = sum(c["n_episodes"] for c in tcells)
        base = cell(variant, scenario, "baseline", pn)
        steady = cell(variant, scenario, "steady_attack", pn) if "steady_attack" in settings else None
        return {
            "transition_settings": transition_settings,
            "n_episodes": n_eps,
            "n_attack_labelled_decisions": n_att,
            "shown_floor_below_label_floor_count": shown,
            "shown_floor_below_label_floor_share_of_attack_decisions": shown / n_att if n_att else None,
            "delivered_tier_below_label_floor_count": deliv,
            "delivered_tier_below_label_floor_share_of_attack_decisions": deliv / n_att if n_att else None,
            "shown_floor_below_label_floor_per_episode": shown / n_eps,
            "lag_to_HIGH": {
                "episodes_with_attack_rows": eps_with_attack,
                "episodes_reached": len(lags),
                "mean": float(np.mean(lags)) if lags else None,
                "min": int(min(lags)) if lags else None,
                "max": int(max(lags)) if lags else None,
                "n_reached_before_first_attack_row": int(sum(1 for v in lags if v < 0)),
            },
            "benign_decisions_under_ratcheted_HIGH": benign_high,
            "benign_decisions": benign_n,
            "benign_decisions_under_HIGH_share": benign_high / benign_n if benign_n else None,
            "episodes_with_benign_decisions_under_HIGH": eps_benign_high,
            "benign_decisions_shown_floor_above_label_floor": benign_over,
            "baseline_pct_ELEVATED_or_HIGH": float(base["analysis"]["ratcheted_pct"]["ELEVATED"] + base["analysis"]["ratcheted_pct"]["HIGH"]),
            "baseline_pct_HIGH": float(base["analysis"]["ratcheted_pct"]["HIGH"]),
            "steady_attack_shown_floor_below_label_floor_count": (
                None if steady is None else steady["analysis"]["under_protected"]["shown_floor_below_label_floor_count"]
            ),
            "cost_ratio_to_published_variant_worst_setting": max(
                ratios[scenario][variant][st][pn]["ratio_to_published_variant_same_policy"] for st in settings
            ),
            "cost_ratio_to_published_variant_by_setting": {
                st: ratios[scenario][variant][st][pn]["ratio_to_published_variant_same_policy"] for st in settings
            },
            "cost_ratio_to_reuse_first_worst_setting": max(
                ratios[scenario][variant][st][pn]["ratio_to_reuse_first_same_variant"] for st in settings
            ),
        }

    summary = {sc: {v: {pn: summarise(v, sc, pn) for pn in POLICY_NAMES} for v in VARIANTS} for sc in SCENARIO_CONFIGS}

    # Mechanical recommendation (specified in the task): eligible = 0 % of baseline decisions at ELEVATED or HIGH AND reuse-first
    # cost ratio vs published <= 1.05 in every setting (S1 and S3); pick = lowest total shown-floor under-protection.
    def under_protection_total(variant: str) -> float:
        """Sum over S1 and S3, the transition settings and the six policies of (shown-floor under-protected decisions per episode)."""
        return float(sum(summary[sc][variant][pn]["shown_floor_below_label_floor_per_episode"] * len(transition_settings)
                         for sc in SCENARIO_CONFIGS for pn in POLICY_NAMES))

    criteria: dict[str, Any] = {}
    for v in VARIANTS:
        baseline_alarm = max(summary[sc][v][pn]["baseline_pct_ELEVATED_or_HIGH"] for sc in SCENARIO_CONFIGS for pn in POLICY_NAMES)
        rf_worst = max(summary[sc][v]["reuse_first"]["cost_ratio_to_published_variant_worst_setting"] for sc in SCENARIO_CONFIGS)
        criteria[v] = {
            "baseline_max_pct_ELEVATED_or_HIGH_over_scenarios_and_policies": baseline_alarm,
            "reuse_first_cost_ratio_to_published_worst_setting": rf_worst,
            "under_protection_total": under_protection_total(v),
            "meets_baseline_criterion": bool(baseline_alarm == 0.0),
            "meets_cost_criterion": bool(rf_worst <= ELIGIBLE_MAX_REUSE_FIRST_RATIO),
        }
        criteria[v]["eligible"] = bool(criteria[v]["meets_baseline_criterion"] and criteria[v]["meets_cost_criterion"])
    candidates = [v for v in VARIANTS if v != "published"]
    eligible = [v for v in candidates if criteria[v]["eligible"]]
    recommendation: dict[str, Any] = {
        "rule": (
            "Eligible variants (excluding `published`): 0 % of `baseline` decisions at ELEVATED or HIGH (ratcheted; every scenario and policy) and "
            "reuse-first cost ratio vs `published` <= 1.05 in every setting of both scenarios. Pick: among eligible, the lowest total shown-floor "
            "under-protection, defined as the sum over S1 and S3, the transition settings and the six policies of (under-protected decisions per "
            "episode); ties go to the lower worst-setting reuse-first cost ratio."
        ),
        "quick_mode": bool(args.quick),
        "transition_settings_used": transition_settings,
        "published_under_protection_total": criteria["published"]["under_protection_total"],
        "criteria_by_variant": criteria,
        "eligible_variants": eligible,
    }
    if eligible:
        pick = sorted(eligible, key=lambda v: (criteria[v]["under_protection_total"], criteria[v]["reuse_first_cost_ratio_to_published_worst_setting"]))[0]
        recommendation["recommended"] = pick
        recommendation["improves_on_published_under_protection"] = bool(
            criteria[pick]["under_protection_total"] < criteria["published"]["under_protection_total"]
        )
    else:
        recommendation["recommended"] = None
        recommendation["statement"] = "no variant met the criteria"
        recommendation["best_per_criterion"] = {
            "lowest_baseline_false_alarm": min(candidates, key=lambda v: criteria[v]["baseline_max_pct_ELEVATED_or_HIGH_over_scenarios_and_policies"]),
            "lowest_reuse_first_cost_ratio": min(candidates, key=lambda v: criteria[v]["reuse_first_cost_ratio_to_published_worst_setting"]),
            "lowest_under_protection": min(candidates, key=lambda v: criteria[v]["under_protection_total"]),
        }

    # Bit-for-bit check: variants whose threshold on the benign span is never crossed must equal `published` in `baseline`.
    baseline_identical = {
        v: all(
            cell(v, sc, "baseline", pn)["metrics"]["total_reward_mean"] == cell("published", sc, "baseline", pn)["metrics"]["total_reward_mean"]
            for sc in SCENARIO_CONFIGS for pn in POLICY_NAMES
        )
        for v in VARIANTS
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
        "docs/post_submission_real_transition_results.json": T7_RESULTS_PATH,
        "docs/post_submission_dqn_retrain_profiles_results.json": T9_RESULTS_PATH,
        "experiments/post_submission_posture_rule.py": script_path,
        "experiments/post_submission_eval_retrained_profiles.py": _REPO_ROOT / "experiments" / "post_submission_eval_retrained_profiles.py",
        "experiments/post_submission_real_transition.py": _REPO_ROOT / "experiments" / "post_submission_real_transition.py",
        "experiments/post_submission_floor_table_comparison.py": _REPO_ROOT / "experiments" / "post_submission_floor_table_comparison.py",
        "experiments/harness.py": _REPO_ROOT / "experiments" / "harness.py",
        "env/environment.py": _REPO_ROOT / "env" / "environment.py",
        "env/masking.py": _REPO_ROOT / "env" / "masking.py",
        "forecaster/rt_iot_replay.py": _REPO_ROOT / "forecaster" / "rt_iot_replay.py",
    }
    payload = {
        "label": LABEL,
        "provenance": {
            "command": COMMAND + (" --quick" if args.quick else ""),
            "quick_mode": bool(args.quick),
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
            "settings": {k: T7_SETTINGS_ALL[k]["meaning"] for k in settings},
            "replay_start_offsets_by_setting_and_seed": offsets,
            "scenario_config_paths": {s: (p if p else "configs/default.yaml (load_full_config() default)") for s, p in SCENARIO_CONFIGS.items()},
            "request_configs": REQUEST_CONFIGS,
            "main_request_config": MAIN_REQUEST_CONFIG,
            "tenant_profiles_path": PROFILES_PATH,
            "floor_table": "report (no floor_table_path; built-in default)",
            "variants": VARIANTS,
            "old_dqn_checkpoints": {sc: [p.relative_to(_REPO_ROOT).as_posix() for p in ps] for sc, ps in old_paths.items()},
            "new_dqn_checkpoints": {sc: [p.relative_to(_REPO_ROOT).as_posix() for p in ps] for sc, ps in new_paths.items()},
            "checkpoint_sha256_old_and_lstm": old_hashes,
            "checkpoint_sha256_new": new_hashes,
            "old_hashes_verified_against": "docs/checkpoints_sha256.txt",
            "new_hashes_verified_against": "docs/post_submission_profiles_checkpoints_sha256.txt and the train log",
            "sha256": {name: _sha256(p) for name, p in hash_targets.items()},
            "n_cells": len(cells),
            "start_time_utc": start_dt.isoformat(),
            "end_time_utc": end_dt.isoformat(),
            "duration_seconds": time.time() - started,
            "gate_duration_seconds": gate_seconds,
        },
        "assumptions": ASSUMPTIONS,
        "definitions": {
            "shown_floor_under_protection": "decisions where the floor shown to the policy < table[(class, HIGH if row is attack-labelled else CALM)] (T7)",
            "delivered_under_protection": "decisions where the delivered tier < that label floor (T7; harness `_delivered_tier`)",
            "lag_to_HIGH": "decision index of the first ratcheted HIGH minus the decision index of the first attack-labelled decision (negative = HIGH before any attack row) (T7)",
            "benign_decisions_under_ratcheted_HIGH": "benign-labelled decisions whose ratcheted posture (running maximum of the variant's instantaneous posture) is HIGH",
            "baseline_pct_ELEVATED_or_HIGH": "ratcheted CALM/ELEVATED/HIGH shares in the `baseline` setting (all rows benign): ELEVATED + HIGH",
            "ratio_to_published_variant_same_policy": "mean total reward under the variant / mean total reward of the same policy under `published`, same scenario and setting (both negative; > 1 = costlier)",
            "ratio_to_reuse_first_same_variant": "policy mean total reward / reuse-first mean total reward, same variant, scenario and setting (> 1 = costlier than reuse-first)",
            "under_protection_total": "recommendation metric: sum over S1, S3, the transition settings and the six policies of shown-floor under-protected decisions per episode",
        },
        "prediction_before_run": {
            "note": "Computed from T7's stored seed-900 S1 DQN example traces only (no new episodes); printed and read before the sweep was run. Variant rules applied to the recorded scores and replay labels.",
            "by_setting": prediction,
        },
        "gate": gate,
        "baseline_total_reward_identical_to_published": baseline_identical,
        "recommendation": recommendation,
        "summary": summary,
        "ratios": ratios,
        "cells": {
            sc: {v: {st: {pn: cell(v, sc, st, pn) for pn in POLICY_NAMES} for st in settings} for v in VARIANTS} for sc in SCENARIO_CONFIGS
        },
        "gate_only_cells": {
            "note": "Cells of the gate that are not part of the grid: the `published` request config (T7 comparison), same variant `published`.",
            "published_request_config": {
                sc: {st: {pn: cells[("published", "published", sc, st, pn)] for pn in GATE_POLICY_NAMES} for st in SETTINGS}
                for sc in SCENARIO_CONFIGS
            },
        },
    }
    RESULTS_PATH.write_text(json.dumps(payload, indent=1))
    print(f"Wrote {RESULTS_PATH}  (elapsed {time.time() - started:.0f}s)")
    print(f"[recommendation] eligible={eligible} recommended={recommendation['recommended']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
