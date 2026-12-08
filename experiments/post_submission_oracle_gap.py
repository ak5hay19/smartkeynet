"""
experiments/post_submission_oracle_gap.py

POST-SUBMISSION (8 Dec 2026). NOT part of the submitted report or paper; the report's numbers are
frozen and unchanged by this script. Evaluation only: nothing is trained, no checkpoint is written
(all 12 DQN checkpoints are loaded read-only).

Question (T13, fix 4a). Every policy so far was compared only with other policies; T9 and T11 showed the
masked DQN never beats reuse-first, which does not show reuse-first is good in absolute terms. This script builds
a HINDSIGHT ORACLE per evaluation episode (experiments/oracle.py): the cheapest possible safe sequence of actions
given the realised requests, their floors, their timing and the load, computed with full knowledge of the whole
episode. Every policy is then reported as "% more costly than the best possible plan":
    gap = (oracle reward - policy reward) / |oracle reward| x 100          (rewards are negative; gap >= 0)

How the oracle is exact: an episode splits into independent per-(tenant, service) sessions as long as the request
sequence, ticks, floors and load do not depend on the actions (checked here, empirically, for every policy episode
that had no deferral) and the pool never runs short under the plan (checked by REPLAYING the plan in the real env as
a scripted policy: replayed reward must equal the DP value to 1e-6, floor_violations 0, no deferral). An episode where
the replay defers is marked `pool_coupled`: the oracle is then not exact there, its replay reward is only an upper
bound on the optimal cost, and the episode is excluded from the sanity stop.

Grid: scenarios S1 and S3; request configs `published` (the paper's numbers) and `profiles_from_floor` (T8/T9's
realistic setup); traffic settings baseline, transition_t125, steady_attack (T7); eval seeds 900-907 (250 decisions);
floor table `report`; default posture rule (key absent).
Policies: reuse_first, always_pqc, static_threshold_0.9, always_hybrid, old_dqn (published checkpoints, pooled; each
training seed also reported), new_dqn (T9 checkpoints, pooled; each seed also reported), and the oracle itself.

Per cell and policy: mean total cost, gap (mean, min, max over episodes), where the gap comes from (policy minus oracle
summed latency, energy, freshness bonus, QKD-bit cost, rekey cost and starvation; the six differences sum to the gap in
reward units, checked), action mix, REUSE count, hybrid draws and rekeys vs the oracle's.

Reproduction gate (runs first): `published` x `baseline` must reproduce the published S1/S3 numbers to 2 decimals for the
four rules and the OLD DQN (as T9). On failure only docs/post_submission_oracle_gap_GATE_FAILED.json is written, exit 2.
Sanity stop: any policy episode WITHOUT deferral whose reward is higher than a non-pool-coupled oracle episode ->
docs/post_submission_oracle_gap_SANITY_FAILED.json, exit 6.

Imported (not restated) from T6-T9: setting factory and offsets, DQN loading, checkpoint-hash checks, hashing, git helper,
gate constants, request configs, policy lists. Reward arithmetic and the DP live in experiments/oracle.py.

Options: --gate-only (gate + timing, writes nothing); --time-one (gate + the `steady_attack` setting for both scenarios and
both request configs, all policies; prints seconds and the full-run estimate, writes nothing); --quick (drops
`transition_t125`; the output says so).

Run (from the repo root):
    python -m experiments.post_submission_oracle_gap --gate-only
    python -m experiments.post_submission_oracle_gap --time-one
    python -m experiments.post_submission_oracle_gap

Reads (never writes) checkpoints, data/raw/rt_iot2022/RT_IOT2022.csv, configs, docs/checkpoints_sha256.txt,
docs/post_submission_profiles_checkpoints_sha256.txt and the T9 train log. Writes only
docs/post_submission_oracle_gap_results.json; refuses (exit 3) if it exists. Exit codes: 0 ok, 2 gate failed,
3 refused / missing input / checkpoint hash mismatch, 4 oracle replay != DP prediction on a non-pool-coupled episode,
5 floor_violations != 0, 6 sanity (a policy beats the oracle), 7 exogeneity broken (a no-deferral episode has a
different request / floor / tick / load sequence from reuse-first, or the reference episode itself deferred), 8 cost
breakdown or state model disagrees with the env.
"""

from __future__ import annotations

import argparse
import hashlib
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
from env.contracts import Action, KeyType, SensitivityClass
from experiments import oracle as O
from experiments.post_submission_eval_retrained_profiles import (
    GATE_POLICY_NAMES,
    NEW_HASHES_PATH,
    RULES,
    check_new_checkpoint_hashes,
    new_checkpoint_paths,
)
from experiments.post_submission_floor_table_comparison import (
    CHECKPOINT_HASHES_PATH,
    CSV_PATH,
    GATE_PUBLISHED,
    _build_dqn_policy,
    _git,
    _sha256,
    check_checkpoint_hashes,
    dqn_checkpoint_paths,
)
from experiments.post_submission_real_transition import SETTINGS as T7_SETTINGS
from experiments.post_submission_real_transition import SettingFactory
from experiments.post_submission_retrain_profiles import LOG_PATH as TRAIN_LOG_PATH
from experiments.post_submission_tenant_profiles import PROFILES_PATH, REQUEST_CONFIGS as T8_REQUEST_CONFIGS, SCENARIO_CONFIGS
from experiments.remeasure_baselines import EPISODE_STEPS, EVAL_SEEDS, LSTM_CHECKPOINT, combined_replay_features
from experiments.train import GreedyDQNPolicy, load_full_config
from forecaster.rt_iot_replay import held_out_replay_rows

_REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_PATH = _REPO_ROOT / "docs" / "post_submission_oracle_gap_results.json"
GATE_FAILED_PATH = _REPO_ROOT / "docs" / "post_submission_oracle_gap_GATE_FAILED.json"
SANITY_FAILED_PATH = _REPO_ROOT / "docs" / "post_submission_oracle_gap_SANITY_FAILED.json"

LABEL = O.ORACLE_LABEL
COMMAND = "python -m experiments.post_submission_oracle_gap"

REQUEST_CONFIGS = {k: T8_REQUEST_CONFIGS[k] for k in ("published", "profiles_from_floor")}
ALL_SETTINGS = {k: T7_SETTINGS[k] for k in ("baseline", "transition_t125", "steady_attack")}
POLICY_NAMES = [*RULES, "old_dqn", "new_dqn"]
GAP_POLICIES = POLICY_NAMES  # every policy except the oracle itself
COMP_KEYS = ("latency_cost", "energy_cost", "freshness_bonus", "qkd_cost", "rekey_cost", "starvation_cost")
TOL = 1e-6

ASSUMPTIONS = [
    "'Optimal' means best possible GIVEN the realised requests, timing and threat trajectory of each evaluation episode, with perfect foresight of all of it. No online policy has that foresight, so a gap is partly the price of not knowing the future.",
    "The oracle optimises the project's own reward (latency, energy, freshness, QKD bits, rekey cost with load); its weights are not independently validated (configs/default.yaml reward block).",
    "One floor table (`report`) and the default posture rule (argmax of the posture probabilities, key absent); the requests, floors, ticks and load are the ones the reuse-first reference episode realised, and are checked to be the same for every policy episode without deferral.",
    "Pool shortage is ignored by the DP and checked by replaying the plan in the real env; an episode whose replay defers is marked pool_coupled, its oracle value is then only an upper bound on the optimal cost.",
    "Policy episodes that deferred requests (always_hybrid under the S3 blackout, possibly some DQN episodes) see a different request sequence from the reference; their gap is still reported (starvation included) but flagged and excluded from the sanity stop.",
    "The gap in percent is relative to the oracle's TOTAL cost, which includes the QKD-bit cost every safe plan must pay; the absolute differences and the component table show where the avoidable cost is.",
    "DQN checkpoints were trained under the `report` floor table; old_dqn on the random stream, new_dqn on named profiles with hybrid_mandatory_mode from_floor (T9). Both are evaluated here under both request configs.",
    "Traffic settings, replay offsets, label mapping and the benign/attack splice are those of T7 (docs/post_submission_real_transition.md).",
    "RT-IoT2022 is a single IoT testbed; nothing here is a general detection claim.",
]


# ---------------------------------------------------------------------------
# One episode
# ---------------------------------------------------------------------------


class StopRun(RuntimeError):
    def __init__(self, code: int, message: str, detail: Any = None) -> None:
        super().__init__(message)
        self.code = code
        self.detail = detail


def _action_counts(recs: list[O.DecisionRecord]) -> dict[str, int]:
    out = {a.name: 0 for a in Action}
    for r in recs:
        out[Action(r.action).name] += 1
    return out


def analyse_episode(
    res: Any, recs: list[O.DecisionRecord], p: O.CostParams, label: str, ref_sig: list[tuple] | None, where: str
) -> dict[str, Any]:
    """Cost breakdown (recomputed with the oracle's cost function, checked against the harness total), state-model and
    exogeneity checks (the last two only for episodes without deferral)."""
    comp = O.episode_components(recs, p)
    starvation = comp["reward_sum"] - res.total_reward  # cost; env.step charges r_starve per DeferredCriticalStep
    regret = int(res.episode_metrics.regret_events)
    k = round(starvation / p.r_starve)
    if starvation < -TOL or abs(starvation - k * p.r_starve) > TOL or (regret == 0 and abs(starvation) > TOL):
        raise StopRun(8, f"cost breakdown does not sum to the env total in {where}: components {comp['reward_sum']!r} vs total {res.total_reward!r} "
                         f"(residual {starvation!r}, regret_events {regret})")
    exo_checked = exo_identical = None
    if regret == 0:
        bad = O.verify_state_model(recs, p)
        if bad:
            raise StopRun(8, f"key tier / age model disagrees with the env in {where}", bad[:5])
        if ref_sig is not None:
            exo_checked = True
            exo_identical = O.exogenous_signature(recs) == ref_sig
            if not exo_identical:
                raise StopRun(7, f"exogenous sequence differs from the reuse-first reference in {where} although nothing was deferred")
    return {
        "reward": float(res.total_reward),
        "floor_violations": int(res.floor_violations),
        "regret_events": regret,
        "deferred_critical_steps": int(res.episode_metrics.deferred_critical_steps),
        "latency_cost": comp["latency_cost"],
        "energy_cost": comp["energy_cost"],
        "freshness_bonus": comp["freshness_bonus"],
        "qkd_cost": comp["qkd_cost"],
        "rekey_cost": comp["rekey_cost"],
        "starvation_cost": float(starvation),
        "rekeys": int(comp["rekeys"]),
        "hybrid_draws": int(comp["hybrid_draws"]),
        "action_counts": comp["action_counts"],
        "reuse": comp["action_counts"]["REUSE"],
        "exo_checked": exo_checked,
        "exo_identical": exo_identical,
        "n_decisions": len(recs),
    }


# ---------------------------------------------------------------------------
# Oracle on one reference episode
# ---------------------------------------------------------------------------


def _session_tiers(recs: list[O.DecisionRecord]) -> list[int]:
    """Key tier held after each decision (per-session bookkeeping, using the env's own tier resolution)."""
    state: dict[tuple[str, str], int] = {}
    out = []
    for r in recs:
        k = state.get(r.session, -1)
        if r.action != int(Action.REUSE):
            k = O.resolve_key_type(r.action, k, r.floor)
        state[r.session] = k
        out.append(k)
    return out


def _session_rewards(recs: list[O.DecisionRecord], p: O.CostParams) -> dict[tuple[str, str], float]:
    out: dict[tuple[str, str], float] = {}
    for r in recs:
        out[r.session] = out.get(r.session, 0.0) + O.decision_cost(r.action, r.key_type, r.key_age, r.floor, r.load, p)["reward"]
    return out


def behaviour_vs_reuse_first(rf: list[O.DecisionRecord], orc: list[O.DecisionRecord], p: O.CostParams) -> dict[str, Any]:
    """How the oracle's per-session plan differs from reuse-first's, on the same decisions."""
    rf_t, or_t = _session_tiers(rf), _session_tiers(orc)
    sessions: dict[tuple[str, str], list[int]] = {}
    for r in rf:
        sessions.setdefault(r.session, []).append(r.index)
    n_diff = n_first_higher = n_first_same = n_first_lower = 0
    rekeys_rf = rekeys_or = 0
    for idx in sessions.values():
        ra = [rf[i].action for i in idx]
        oa = [orc[i].action for i in idx]
        n_diff += int(ra != oa)
        rekeys_rf += sum(a != int(Action.REUSE) for a in ra)
        rekeys_or += sum(a != int(Action.REUSE) for a in oa)
        f_rf, f_or = rf_t[idx[0]], or_t[idx[0]]
        n_first_higher += int(f_or > f_rf)
        n_first_same += int(f_or == f_rf)
        n_first_lower += int(f_or < f_rf)
    return {
        "n_sessions": len(sessions),
        "n_sessions_with_different_plan": n_diff,
        "n_sessions_oracle_first_key_higher_tier": n_first_higher,
        "n_sessions_oracle_first_key_same_tier": n_first_same,
        "n_sessions_oracle_first_key_lower_tier": n_first_lower,
        "rekeys_reuse_first": rekeys_rf,
        "rekeys_oracle": rekeys_or,
    }


def session_example(rf: list[O.DecisionRecord], orc: list[O.DecisionRecord], p: O.CostParams) -> dict[str, Any] | None:
    """The session where the oracle gains most over reuse-first, decision by decision."""
    rf_r, or_r = _session_rewards(rf, p), _session_rewards(orc, p)
    best = max(rf_r, key=lambda s: or_r[s] - rf_r[s])
    gain = or_r[best] - rf_r[best]
    if gain <= TOL:
        return None
    rf_t, or_t = _session_tiers(rf), _session_tiers(orc)
    rows = []
    for r_rf, r_or in zip(rf, orc):
        if r_rf.session != best:
            continue
        i = r_rf.index
        rows.append({
            "decision": i, "tick": r_rf.tick, "class": SensitivityClass(r_rf.sensitivity_class).name, "floor": Action(r_rf.floor).name,
            "reuse_first_action": Action(r_rf.action).name, "oracle_action": Action(r_or.action).name,
            "reuse_first_key_tier_after": KeyType(rf_t[i]).name if rf_t[i] >= 0 else None,
            "oracle_key_tier_after": KeyType(or_t[i]).name if or_t[i] >= 0 else None,
        })
    return {"session": list(best), "oracle_gain_reward_units": gain, "reuse_first_session_reward": rf_r[best],
            "oracle_session_reward": or_r[best], "n_decisions": len(rows), "decisions": rows}


def run_oracle_episode(
    scenario: str, cfg: dict[str, Any], seed: int, factory: Any, p: O.CostParams, rf_recs: list[O.DecisionRecord],
    ref_sig: list[tuple], where: str,
) -> tuple[dict[str, Any], list[O.DecisionRecord]]:
    plan = O.solve_episode(rf_recs, p)
    expected = [(r.sensitivity_class, r.floor) for r in rf_recs]
    sp = O.ScriptedPolicy(plan.actions, expected)
    problem = None
    res = recs = None
    try:
        res, recs = O.record_episode(sp, scenario, cfg, seed, factory)
    except O.PlanDivergedError as exc:
        problem = str(exc)
        sp = O.ScriptedPolicy(plan.actions, expected, on_problem="fallback")  # feasible reward for a coupled episode only
        res, recs = O.record_episode(sp, scenario, cfg, seed, factory)
    regret = int(res.episode_metrics.regret_events)
    coupled = bool(problem is not None or regret > 0 or sp.problems)
    ep = analyse_episode(res, recs, p, "oracle", None if coupled else ref_sig, where)
    ep.update({
        "predicted_reward": plan.predicted_reward,
        "replay_reward": float(res.total_reward),
        "replay_minus_predicted": float(res.total_reward) - plan.predicted_reward,
        "pool_coupled": coupled,
        "replay_problems": sp.problems,
        "n_sessions": len(plan.per_session),
    })
    if not coupled:
        if abs(ep["replay_minus_predicted"]) > TOL:
            raise StopRun(4, f"oracle replay {res.total_reward!r} != DP prediction {plan.predicted_reward!r} in {where}")
    if ep["floor_violations"] != 0:
        raise StopRun(5, f"floor_violations={ep['floor_violations']} on the oracle replay in {where}")
    return ep, recs


# ---------------------------------------------------------------------------
# Cell summaries
# ---------------------------------------------------------------------------


def _mm(values: list[float]) -> dict[str, float]:
    return {"mean": float(np.mean(values)), "min": float(np.min(values)), "max": float(np.max(values))}


def _gap(oracle_r: float, r: float) -> float:
    return (oracle_r - r) / abs(oracle_r) * 100.0


def summarise_policy(name: str, eps: list[dict[str, Any]], oracle_eps: dict[int, dict[str, Any]]) -> dict[str, Any]:
    """`eps` = this policy's episodes (all checkpoints pooled), each carrying `seed` and `label`."""
    gaps = [_gap(oracle_eps[e["seed"]]["reward"], e["reward"]) for e in eps]
    gaps_abs = [oracle_eps[e["seed"]]["reward"] - e["reward"] for e in eps]
    excess = {c: float(np.mean([e[c] - oracle_eps[e["seed"]][c] if c != "freshness_bonus" else oracle_eps[e["seed"]][c] - e[c] for e in eps])) for c in COMP_KEYS}
    # sign convention: excess[c] = policy cost - oracle cost for each cost component; for the freshness BONUS the
    # cost-view difference is (oracle bonus - policy bonus). The six entries then sum to the mean absolute gap.
    total_excess = float(sum(excess.values()))
    if abs(total_excess - float(np.mean(gaps_abs))) > 1e-6:
        raise StopRun(8, f"component differences ({total_excess!r}) do not sum to the mean gap ({np.mean(gaps_abs)!r}) for {name}")
    labels = sorted({e["label"] for e in eps})
    per_ckpt = {
        lb: {
            "reward_mean": float(np.mean([e["reward"] for e in eps if e["label"] == lb])),
            "gap_pct_mean": float(np.mean([g for g, e in zip(gaps, eps) if e["label"] == lb])),
        }
        for lb in labels
    } if name.endswith("_dqn") else None
    n = len(eps)
    return {
        "n_episodes": n,
        "reward_mean": float(np.mean([e["reward"] for e in eps])),
        "cost_mean": -float(np.mean([e["reward"] for e in eps])),
        "gap_pct": _mm(gaps),
        "gap_abs_reward_units": _mm(gaps_abs),
        "gap_excess_cost_by_component_mean": excess,
        "per_checkpoint": per_ckpt,
        "n_episodes_with_deferrals": int(sum(e["regret_events"] > 0 for e in eps)),
        "n_episodes_vs_pool_coupled_oracle": int(sum(oracle_eps[e["seed"]]["pool_coupled"] for e in eps)),
        "action_counts_mean": {a.name: float(np.mean([e["action_counts"][a.name] for e in eps])) for a in Action},
        "reuse_mean": float(np.mean([e["reuse"] for e in eps])),
        "hybrid_draws_mean": float(np.mean([e["hybrid_draws"] for e in eps])),
        "rekeys_mean": float(np.mean([e["rekeys"] for e in eps])),
        "floor_violations_total": int(sum(e["floor_violations"] for e in eps)),
    }


def summarise_oracle(oracle_eps: dict[int, dict[str, Any]]) -> dict[str, Any]:
    eps = [oracle_eps[s] for s in sorted(oracle_eps)]
    return {
        "n_episodes": len(eps),
        "reward_mean": float(np.mean([e["reward"] for e in eps])),
        "cost_mean": -float(np.mean([e["reward"] for e in eps])),
        "n_replay_equals_prediction": int(sum((not e["pool_coupled"]) and abs(e["replay_minus_predicted"]) <= TOL for e in eps)),
        "n_pool_coupled": int(sum(e["pool_coupled"] for e in eps)),
        "max_abs_replay_minus_predicted_non_coupled": float(max([abs(e["replay_minus_predicted"]) for e in eps if not e["pool_coupled"]] or [0.0])),
        "floor_violations_total": int(sum(e["floor_violations"] for e in eps)),
        "cost_components_mean": {c: float(np.mean([e[c] for e in eps])) for c in COMP_KEYS},
        "action_counts_mean": {a.name: float(np.mean([e["action_counts"][a.name] for e in eps])) for a in Action},
        "reuse_mean": float(np.mean([e["reuse"] for e in eps])),
        "hybrid_draws_mean": float(np.mean([e["hybrid_draws"] for e in eps])),
        "rekeys_mean": float(np.mean([e["rekeys"] for e in eps])),
        "sessions_mean": float(np.mean([e["n_sessions"] for e in eps])),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gate-only", action="store_true", help="run only the reproduction gate, print its duration, write nothing")
    parser.add_argument("--time-one", action="store_true", help="gate + the steady_attack setting (both scenarios, both request configs, all policies); print seconds, write nothing")
    parser.add_argument("--quick", action="store_true", help="drop the transition_t125 setting")
    args = parser.parse_args()
    settings = {k: v for k, v in ALL_SETTINGS.items() if not (args.quick and k == "transition_t125")}

    start_dt = datetime.now(timezone.utc)
    started = time.time()

    old_paths = {sc: dqn_checkpoint_paths(sc) for sc in SCENARIO_CONFIGS}
    new_paths = {sc: new_checkpoint_paths(sc) for sc in SCENARIO_CONFIGS}
    old_all = [p for ps in old_paths.values() for p in ps]
    new_all = [p for ps in new_paths.values() for p in ps]
    for needed in [Path(LSTM_CHECKPOINT), *old_all, *new_all, CSV_PATH, CHECKPOINT_HASHES_PATH, NEW_HASHES_PATH, TRAIN_LOG_PATH, _REPO_ROOT / PROFILES_PATH]:
        if not Path(needed).exists():
            print(f"MISSING required file: {needed}", file=sys.stderr)
            return 3
    writes = not (args.gate_only or args.time_one)
    if writes and RESULTS_PATH.exists():
        print(f"REFUSING to run: {RESULTS_PATH} already exists (nothing written).", file=sys.stderr)
        return 3
    try:
        old_hashes = check_checkpoint_hashes([Path(LSTM_CHECKPOINT), *old_all])
        new_hashes = check_new_checkpoint_hashes(new_all)
    except RuntimeError as exc:
        print(f"STOP: {exc}", file=sys.stderr)
        return 3

    base_configs = {s: (load_full_config(p) if p else load_full_config()) for s, p in SCENARIO_CONFIGS.items()}
    features = combined_replay_features()
    rows_obj = held_out_replay_rows()
    n_benign = int(len(rows_obj.benign_features))
    stream_len = int(len(features))
    assert stream_len == n_benign + int(len(rows_obj.attack_features))
    factories = {name: SettingFactory(features, n_benign, name) for name in ALL_SETTINGS}
    offsets = {name: {str(s): factories[name].start_row(s) for s in EVAL_SEEDS} for name in settings}

    dqn_cache: dict[str, GreedyDQNPolicy] = {}
    # cell key -> {"episodes": {policy: [ep dicts]}, "oracle": {seed: ep}, "ref_recs": {seed: [DecisionRecord]}, "ref_sig": {seed: sig}, ...}
    cells: dict[tuple[str, str, str], dict[str, Any]] = {}

    def cell(sc: str, rc: str, st: str) -> dict[str, Any]:
        key = (sc, rc, st)
        if key not in cells:
            cfg = dict(base_configs[sc])
            for k in ("tenant_profiles_path", "hybrid_mandatory_mode", "floor_table_path"):
                assert k not in cfg, k
            cfg.update(REQUEST_CONFIGS[rc])
            cells[key] = {"cfg": cfg, "p": O.CostParams.from_config(cfg), "episodes": {}, "oracle": {}, "ref_recs": {}, "ref_sig": {},
                          "behaviour": {}, "examples": {}, "seconds": 0.0}
        return cells[key]

    def concrete_policies(sc: str, rc: str, st: str, policy_name: str) -> list[tuple[str, Any]]:
        c = cell(sc, rc, st)
        if policy_name in ("old_dqn", "new_dqn"):
            paths = old_paths[sc] if policy_name == "old_dqn" else new_paths[sc]
            out = []
            for pth in paths:
                if str(pth) not in dqn_cache:
                    dqn_cache[str(pth)] = _build_dqn_policy(sc, c["cfg"], factories[st], pth)
                out.append((pth.name, dqn_cache[str(pth)]))
            return out
        inner = {
            "reuse_first": ReuseFirstPolicy,
            "always_pqc": AlwaysPQCPolicy,
            "static_threshold_0.9": lambda: StaticThresholdPolicy(0.9),
            "always_hybrid": AlwaysHybridPolicy,
        }[policy_name]()
        return [(policy_name, inner)]

    def run_policy(sc: str, rc: str, st: str, policy_name: str) -> None:
        c = cell(sc, rc, st)
        if policy_name in c["episodes"]:
            return
        t0 = time.time()
        eps: list[dict[str, Any]] = []
        for label, inner in concrete_policies(sc, rc, st, policy_name):
            for seed in EVAL_SEEDS:
                where = f"{sc}/{rc}/{st}/{policy_name}/{label}/seed {seed}"
                res, recs = O.record_episode(inner, sc, c["cfg"], seed, factories[st])
                if policy_name == "reuse_first":
                    if res.episode_metrics.regret_events > 0:
                        raise StopRun(7, f"the reuse-first reference episode deferred requests in {where}; the oracle is not defined there")
                    c["ref_recs"][seed] = recs
                    c["ref_sig"][seed] = O.exogenous_signature(recs)
                ep = analyse_episode(res, recs, c["p"], label, c["ref_sig"][seed], where)
                ep.update({"seed": seed, "label": label, "policy": policy_name})
                eps.append(ep)
        c["episodes"][policy_name] = eps
        c["seconds"] += time.time() - t0

    def run_oracle(sc: str, rc: str, st: str) -> None:
        c = cell(sc, rc, st)
        if c["oracle"]:
            return
        run_policy(sc, rc, st, "reuse_first")
        t0 = time.time()
        beh_total: dict[str, Any] = {}
        for seed in EVAL_SEEDS:
            where = f"{sc}/{rc}/{st}/oracle/seed {seed}"
            ep, recs = run_oracle_episode(sc, c["cfg"], seed, factories[st], c["p"], c["ref_recs"][seed], c["ref_sig"][seed], where)
            ep.update({"seed": seed, "label": "oracle", "policy": "oracle"})
            c["oracle"][seed] = ep
            if not ep["pool_coupled"]:
                beh = behaviour_vs_reuse_first(c["ref_recs"][seed], recs, c["p"])
                for k, v in beh.items():
                    beh_total[k] = beh_total.get(k, 0) + v
                if seed == EVAL_SEEDS[0]:
                    c["examples"][seed] = session_example(c["ref_recs"][seed], recs, c["p"])
        c["behaviour"] = beh_total
        c["seconds"] += time.time() - t0

    def sanity_check(sc: str, rc: str, st: str) -> int:
        c = cell(sc, rc, st)
        bad = []
        for name, eps in c["episodes"].items():
            for e in eps:
                o = c["oracle"].get(e["seed"])
                if o is None or o["pool_coupled"] or e["regret_events"] > 0:
                    continue
                if e["reward"] > o["reward"] + TOL:
                    bad.append({"cell": [sc, rc, st], "policy": name, "label": e["label"], "seed": e["seed"], "policy_reward": e["reward"],
                                "oracle_reward": o["reward"], "oracle_predicted": o["predicted_reward"]})
        if bad:
            print(f"STOP: {len(bad)} policy episode(s) beat the oracle (first: {bad[0]})", file=sys.stderr)
            SANITY_FAILED_PATH.write_text(json.dumps({"label": LABEL, "status": "SANITY_FAILED", "episodes": bad}, indent=2))
            return 6
        return 0

    def mean_reward(sc: str, rc: str, st: str, name: str) -> float:
        return float(np.mean([e["reward"] for e in cell(sc, rc, st)["episodes"][name]]))

    try:
        # ---- Reproduction gate: published x baseline, rules + old DQN ----
        t0 = time.time()
        gate: dict[str, Any] = {}
        gate_ok = True
        for scenario in SCENARIO_CONFIGS:
            gate[scenario] = {}
            for pn in GATE_POLICY_NAMES:
                run_policy(scenario, "published", "baseline", pn)
                got = mean_reward(scenario, "published", "baseline", pn)
                pub = GATE_PUBLISHED[scenario]["masked_dqn" if pn == "old_dqn" else pn]
                match = abs(round(got, 2) - pub) < 1e-6
                gate_ok = gate_ok and match
                gate[scenario][pn] = {"measured_total_reward_mean": got, "published": pub, "match": bool(match)}
                print(f"[gate] {scenario} {pn:22s} measured={got:>12.4f} published={pub:>12.2f} -> {'MATCH' if match else 'MISMATCH'}")
        regret_s3_ah = float(np.mean([e["regret_events"] for e in cell("S3", "published", "baseline")["episodes"]["always_hybrid"]]))
        gate["S3_always_hybrid_regret_events_mean"] = {"measured": regret_s3_ah, "published": 23.375, "match": abs(regret_s3_ah - 23.375) < 1e-9}
        print(f"[gate] S3 always_hybrid regret_events mean = {regret_s3_ah} (published 23.375)")
        gate_ok = gate_ok and gate["S3_always_hybrid_regret_events_mean"]["match"]
        gate["all_match"] = gate_ok
        gate_seconds = time.time() - t0
        n_gate_eps = sum(len(v) for sc in SCENARIO_CONFIGS for v in cell(sc, "published", "baseline")["episodes"].values())
        print(f"[gate] duration {gate_seconds:.1f}s for {n_gate_eps} episodes (~{gate_seconds / n_gate_eps:.3f}s each)")
        if args.gate_only:
            print(f"[gate] all_match={gate_ok}")
            return 0 if gate_ok else 2
        if not gate_ok:
            print("GATE FAILED: published numbers not reproduced; refusing to measure anything else.", file=sys.stderr)
            GATE_FAILED_PATH.write_text(json.dumps({"label": LABEL, "gate": gate, "status": "GATE_FAILED"}, indent=2))
            return 2

        def run_cell_full(sc: str, rc: str, st: str) -> int:
            for pn in POLICY_NAMES:
                run_policy(sc, rc, st, pn)
            run_oracle(sc, rc, st)
            return sanity_check(sc, rc, st)

        # ---- Timing run ----
        if args.time_one:
            t1 = time.time()
            for sc in SCENARIO_CONFIGS:
                for rc in REQUEST_CONFIGS:
                    t_cell = time.time()
                    rc_code = run_cell_full(sc, rc, "steady_attack")
                    print(f"[time-one] {sc}/{rc}/steady_attack: {time.time() - t_cell:.1f}s (sanity code {rc_code})")
            t_one = time.time() - t1
            n_cells_full = len(SCENARIO_CONFIGS) * len(REQUEST_CONFIGS) * len(settings)
            n_cells_timed = len(SCENARIO_CONFIGS) * len(REQUEST_CONFIGS)
            per_cell = t_one / n_cells_timed
            # the gate cells (published x baseline x 2 scenarios) already hold their rules + old_dqn episodes; the estimate ignores that saving (conservative)
            est = gate_seconds + per_cell * n_cells_full
            print(f"[time-one] {n_cells_timed} cells in {t_one:.1f}s = {per_cell:.1f}s per cell; full run = {n_cells_full} cells")
            print(f"[time-one] estimate = gate {gate_seconds:.1f}s + {n_cells_full} x {per_cell:.1f}s = {est:.0f}s (~{est / 60:.1f} min)")
            return 0

        # ---- Everything else ----
        for sc in SCENARIO_CONFIGS:
            for rc in REQUEST_CONFIGS:
                for st in settings:
                    code = run_cell_full(sc, rc, st)
                    if code:
                        return code
                    print(f"[{sc}/{rc}/{st}] done (elapsed {time.time() - started:.0f}s)", flush=True)
    except StopRun as exc:
        print(f"STOP (exit {exc.code}): {exc}", file=sys.stderr)
        if exc.detail is not None:
            print(json.dumps(exc.detail, indent=2, default=str), file=sys.stderr)
        return exc.code

    # ---- Summaries ----
    results: dict[str, Any] = {sc: {rc: {st: {} for st in settings} for rc in REQUEST_CONFIGS} for sc in SCENARIO_CONFIGS}
    exact_total = coupled_total = n_oracle_eps = 0
    for (sc, rc, st), c in cells.items():
        if st not in settings:
            continue
        oracle_eps = c["oracle"]
        pol_sum = {pn: summarise_policy(pn, c["episodes"][pn], oracle_eps) for pn in GAP_POLICIES}
        orc_sum = summarise_oracle(oracle_eps)
        exact_total += orc_sum["n_replay_equals_prediction"]
        coupled_total += orc_sum["n_pool_coupled"]
        n_oracle_eps += orc_sum["n_episodes"]
        exo = {}
        for pn, eps in c["episodes"].items():
            chk = [e for e in eps if e["exo_checked"]]
            exo[pn] = {"episodes": len(eps), "checked_no_deferral": len(chk), "identical_to_reuse_first": int(sum(bool(e["exo_identical"]) for e in chk)),
                       "skipped_because_deferred": int(sum(e["regret_events"] > 0 for e in eps))}
        results[sc][rc][st] = {
            "policies": pol_sum,
            "oracle": orc_sum,
            "oracle_per_episode": [oracle_eps[s] for s in sorted(oracle_eps)],
            "reuse_first_vs_oracle_behaviour": c["behaviour"],
            "example_session_seed_900": c["examples"].get(EVAL_SEEDS[0]),
            "exogeneity_vs_reuse_first": exo,
            "reference_sequence_sha256_seed_900": hashlib.sha256(repr(c["ref_sig"][EVAL_SEEDS[0]]).encode()).hexdigest(),
            "per_episode": {pn: [{k: v for k, v in e.items() if k != "action_counts"} | {"action_counts": e["action_counts"]} for e in eps] for pn, eps in c["episodes"].items()},
            "seconds": c["seconds"],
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
        "experiments/post_submission_oracle_gap.py": script_path,
        "experiments/oracle.py": _REPO_ROOT / "experiments" / "oracle.py",
        "experiments/post_submission_eval_retrained_profiles.py": _REPO_ROOT / "experiments" / "post_submission_eval_retrained_profiles.py",
        "experiments/post_submission_tenant_profiles.py": _REPO_ROOT / "experiments" / "post_submission_tenant_profiles.py",
        "experiments/post_submission_real_transition.py": _REPO_ROOT / "experiments" / "post_submission_real_transition.py",
        "experiments/post_submission_floor_table_comparison.py": _REPO_ROOT / "experiments" / "post_submission_floor_table_comparison.py",
        "experiments/harness.py": _REPO_ROOT / "experiments" / "harness.py",
        "env/environment.py": _REPO_ROOT / "env" / "environment.py",
        "env/masking.py": _REPO_ROOT / "env" / "masking.py",
        "env/request_generator.py": _REPO_ROOT / "env" / "request_generator.py",
        "forecaster/rt_iot_replay.py": _REPO_ROOT / "forecaster" / "rt_iot_replay.py",
    }
    n_policy_episodes = sum(len(eps) for c in cells.values() for eps in c["episodes"].values())
    payload = {
        "label": LABEL,
        "provenance": {
            "command": COMMAND + (" --quick" if args.quick else ""),
            "quick": bool(args.quick),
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
            "settings": {k: v["meaning"] for k, v in settings.items()},
            "replay_start_offsets_by_setting_and_seed": offsets,
            "scenario_config_paths": {s: (p if p else "configs/default.yaml (load_full_config() default)") for s, p in SCENARIO_CONFIGS.items()},
            "request_configs": REQUEST_CONFIGS,
            "tenant_profiles_path": PROFILES_PATH,
            "floor_table": "report (no floor_table_path; built-in default)",
            "posture_rule": "default (key absent)",
            "old_dqn_checkpoints": {sc: [p.relative_to(_REPO_ROOT).as_posix() for p in ps] for sc, ps in old_paths.items()},
            "new_dqn_checkpoints": {sc: [p.relative_to(_REPO_ROOT).as_posix() for p in ps] for sc, ps in new_paths.items()},
            "checkpoint_sha256_old_and_lstm": old_hashes,
            "checkpoint_sha256_new": new_hashes,
            "old_hashes_verified_against": "docs/checkpoints_sha256.txt",
            "new_hashes_verified_against": "docs/post_submission_profiles_checkpoints_sha256.txt and the train log",
            "sha256": {name: _sha256(p) for name, p in hash_targets.items()},
            "n_cells": len(SCENARIO_CONFIGS) * len(REQUEST_CONFIGS) * len(settings),
            "n_policy_episodes": n_policy_episodes,
            "n_oracle_episodes": n_oracle_eps,
            "start_time_utc": start_dt.isoformat(),
            "end_time_utc": end_dt.isoformat(),
            "duration_seconds": time.time() - started,
            "gate_duration_seconds": gate_seconds,
        },
        "assumptions": ASSUMPTIONS,
        "definitions": {
            "gap_pct": "(oracle reward - policy reward) / |oracle reward| x 100, per episode against the oracle of the same eval seed; mean/min/max over the policy's pooled episodes (DQN: 3 checkpoints x 8 eval seeds)",
            "gap_excess_cost_by_component_mean": "mean over episodes of (policy cost - oracle cost) per component, in reward units; for the freshness bonus it is (oracle bonus - policy bonus); the six values sum to the mean absolute gap",
            "pool_coupled": "the oracle replay deferred a request or left the plan; its replay reward is then only an upper bound on the optimal cost",
            "oracle_exactness": "replay reward equals the DP prediction to 1e-6, no deferral, floor_violations 0",
        },
        "oracle_exactness_overall": {"n_oracle_episodes": n_oracle_eps, "n_replay_equals_prediction": exact_total, "n_pool_coupled": coupled_total},
        "gate": gate,
        "scenarios": results,
    }
    RESULTS_PATH.write_text(json.dumps(payload, indent=1))
    print(f"Wrote {RESULTS_PATH}  (elapsed {time.time() - started:.0f}s)")
    print(f"oracle exactness: replay == prediction in {exact_total} of {n_oracle_eps} episodes; pool-coupled {coupled_total}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
