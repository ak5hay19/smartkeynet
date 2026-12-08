"""
tests/test_oracle.py

Hindsight oracle (experiments/oracle.py, T13 / fix 4a). POST-SUBMISSION (2026-12-08): not part of the submitted report.

What is tested:
  * the per-session DP equals brute force over all legal action sequences on hand-built and random tiny sessions;
  * the DP plan never delivers a tier below the floor, and never picks REKEY_NOW (it ties with the SERVE action it
    resolves to, and the lower Action integer wins);
  * the cost mirror (`decision_cost` / `episode_components`) and the age / tier state model reproduce the env's own
    reward and recorded state on real episodes;
  * on S1, seed 900: replayed reward == predicted reward (1e-6), floor_violations == 0, oracle >= reuse-first and
    >= always-PQC; once with the default EWMA forecaster (always runs) and once with the real replay forecaster
    (T7 `baseline` setting; skipped if the checkpoint / dataset are absent);
  * `ScriptedPolicy` raises on an illegal planned action and falls back (flagged) when asked to.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest

from agents.baselines import AlwaysPQCPolicy
from agents.reuse_first import ReuseFirstPolicy
from env.contracts import Action, KeyType
from env.masking import compute_mask
from experiments import oracle as O
from experiments.harness import run_scenario
from experiments.train import load_full_config

_ROOT = Path(__file__).resolve().parents[1]
REAL_CHECKPOINT = _ROOT / "checkpoints" / "lstm_threat_forecaster.pt"
REAL_NPZ = _ROOT / "data" / "processed" / "rt_iot2022" / "rt_iot2022_windows.npz"
REAL_CSV = _ROOT / "data" / "raw" / "rt_iot2022" / "RT_IOT2022.csv"
requires_real_data = pytest.mark.skipif(
    not (REAL_CHECKPOINT.exists() and REAL_NPZ.exists() and REAL_CSV.exists()),
    reason="lstm_threat_forecaster.pt / rt_iot2022 windows.npz / RT_IOT2022.csv not present",
)

P = O.CostParams(w_lat=1.0, w_en=0.1, w_fr=0.1, w_qkd=1.0, r_starve=10.0, c0=1.0, beta=1.0, max_key_age=8.0, bits_per_draw=256.0)


def _decisions(spec: list[tuple[int, int, float]]) -> list[O.DecisionRecord]:
    """spec: (floor, tick, load) per decision of ONE session."""
    return [
        O.DecisionRecord(
            index=i, request_id=f"r{i}", tenant="t", service="s", sensitivity_class=0, hybrid_mandatory=False,
            floor=f, ratcheted_posture=0, threat_score=0.0, tick=t, load=l, key_age=0.0, key_type=-1,
        )
        for i, (f, t, l) in enumerate(spec)
    ]


def _brute_force(ds: list[O.DecisionRecord], p: O.CostParams) -> tuple[float, list[int]]:
    """Independent search: real `compute_mask` with the real key age, real tier bookkeeping, DFS over legal actions."""
    best: list[tuple[float, list[int]]] = [(float("-inf"), [])]

    def rec(i: int, key_type: int, last_tick: int | None, acc: float, plan: list[int]) -> None:
        if i == len(ds):
            if acc > best[0][0]:
                best[0] = (acc, list(plan))
            return
        d = ds[i]
        age = p.max_key_age if last_tick is None else float(d.tick - last_tick)
        mask = compute_mask({}, Action(d.floor), age, p.max_key_age, True, None if key_type < 0 else KeyType(key_type))  # type: ignore[arg-type]
        for a in Action:
            if not mask[int(a)]:
                continue
            c = O.decision_cost(int(a), key_type, age, d.floor, d.load, p)
            if a is Action.REUSE:
                rec(i + 1, key_type, last_tick, acc + c["reward"], plan + [int(a)])
            else:
                rec(i + 1, c["new_key_type"], d.tick, acc + c["reward"], plan + [int(a)])

    rec(0, -1, None, 0.0, [])
    return best[0]


def _delivered_tiers(ds: list[O.DecisionRecord], plan: list[int]) -> list[int]:
    out, key_type = [], -1
    for d, a in zip(ds, plan):
        key_type = key_type if a == int(Action.REUSE) else O.resolve_key_type(a, key_type, d.floor)
        out.append(key_type)
    return out


HAND_BUILT = {
    "floor_rises_later": [(0, 1, 0.0), (0, 2, 0.0), (1, 3, 0.1), (2, 4, 0.2), (2, 5, 0.0), (2, 6, 0.0)],
    "flat_pqc": [(1, 1, 0.0), (1, 2, 0.5), (1, 3, 0.0)],
    "age_cap_binds": [(0, 1, 0.0), (0, 5, 0.3), (0, 10, 0.0), (0, 11, 1.0), (0, 20, 0.0)],  # max_key_age 8 -> forced rekeys
    "high_load_rekey_cost": [(1, 1, 1.0), (2, 2, 1.0), (2, 3, 1.0), (1, 4, 0.0)],
    "hybrid_first": [(2, 1, 0.0), (0, 2, 0.0), (0, 3, 0.0), (0, 4, 0.0), (0, 5, 0.0)],
}


@pytest.mark.parametrize("name", list(HAND_BUILT))
def test_dp_equals_brute_force_on_hand_built_sessions(name: str) -> None:
    ds = _decisions(HAND_BUILT[name])
    plan, value = O.solve_session(ds, P)
    bf_value, _ = _brute_force(ds, P)
    assert value == pytest.approx(bf_value, abs=1e-9)
    # the returned plan really is worth `value` when run through the independent bookkeeping
    replay_value = 0.0
    key_type, last = -1, None
    for d, a in zip(ds, plan):
        age = P.max_key_age if last is None else float(d.tick - last)
        mask = compute_mask({}, Action(d.floor), age, P.max_key_age, True, None if key_type < 0 else KeyType(key_type))  # type: ignore[arg-type]
        assert mask[a], f"plan action {Action(a).name} illegal at decision {d.index}"
        c = O.decision_cost(a, key_type, age, d.floor, d.load, P)
        replay_value += c["reward"]
        if a != int(Action.REUSE):
            key_type, last = c["new_key_type"], d.tick
    assert replay_value == pytest.approx(value, abs=1e-9)


def test_dp_equals_brute_force_on_random_sessions_and_never_below_floor() -> None:
    rng = random.Random(13)
    for _ in range(40):
        n = rng.randint(3, 6)
        floor = rng.choice([0, 1, 2])
        spec, tick = [], 0
        for _i in range(n):
            tick += rng.randint(1, 6)
            floor = max(floor, rng.choice([0, 0, 1, 2])) if rng.random() < 0.5 else rng.choice([0, 1, 2])  # floors may fall too (other classes)
            spec.append((floor, tick, rng.choice([0.0, 0.1, 0.5, 1.0])))
        ds = _decisions(spec)
        plan, value = O.solve_session(ds, P)
        bf_value, _ = _brute_force(ds, P)
        assert value == pytest.approx(bf_value, abs=1e-9), spec
        delivered = _delivered_tiers(ds, plan)
        assert all(t >= d.floor for t, d in zip(delivered, ds)), (spec, plan)
        assert int(Action.REKEY_NOW) not in plan  # ties with the SERVE action it resolves to; lower integer wins


def test_dp_is_deterministic() -> None:
    ds = _decisions(HAND_BUILT["floor_rises_later"])
    assert O.solve_session(ds, P) == O.solve_session(ds, P)


def test_oracle_takes_a_hybrid_key_early_when_the_floor_will_rise() -> None:
    # floor CLASSICAL, CLASSICAL, PQC, HYBRID, HYBRID, HYBRID: a reuse-first rule would hold a classical key, then rekey twice;
    # the cheapest safe plan establishes the single hybrid key at the first decision whose cost it can amortise.
    ds = _decisions(HAND_BUILT["floor_rises_later"])
    plan, _ = O.solve_session(ds, P)
    delivered = _delivered_tiers(ds, plan)
    assert delivered[0] == int(KeyType.HYBRID)
    assert sum(1 for a in plan if a != int(Action.REUSE)) == 1


# ---------------------------------------------------------------------------
# Against the real env
# ---------------------------------------------------------------------------


def _s1_config() -> dict:
    return load_full_config()


def _check_episode_consistency(res, recs, p: O.CostParams) -> None:
    comp = O.episode_components(recs, p)
    assert comp["reward_sum"] == pytest.approx(res.total_reward, abs=1e-6)
    assert O.verify_state_model(recs, p) == []


def test_cost_mirror_and_state_model_match_the_env_ewma() -> None:
    cfg = _s1_config()
    p = O.CostParams.from_config(cfg)
    for pol in (ReuseFirstPolicy(), AlwaysPQCPolicy()):
        res, recs = O.record_episode(pol, "S1", cfg, 900)
        assert res.episode_metrics.regret_events == 0
        _check_episode_consistency(res, recs, p)


def _oracle_checks(scenario: str, cfg: dict, factory) -> None:  # type: ignore[no-untyped-def]
    p = O.CostParams.from_config(cfg)
    res_rf, rec_rf = O.record_episode(ReuseFirstPolicy(), scenario, cfg, 900, factory)
    res_pq, rec_pq = O.record_episode(AlwaysPQCPolicy(), scenario, cfg, 900, factory)
    assert res_rf.episode_metrics.regret_events == 0 and res_pq.episode_metrics.regret_events == 0
    # exogeneity: same requests, floors, ratcheted posture, ticks and load whatever the actions
    assert O.exogenous_signature(rec_rf) == O.exogenous_signature(rec_pq)
    plan = O.solve_episode(rec_rf, p)
    sp = O.ScriptedPolicy(plan.actions, [(r.sensitivity_class, r.floor) for r in rec_rf])
    res_or, rec_or = O.record_episode(sp, scenario, cfg, 900, factory)
    assert sp.problems == []
    assert res_or.episode_metrics.regret_events == 0
    assert res_or.total_reward == pytest.approx(plan.predicted_reward, abs=1e-6)
    assert res_or.floor_violations == 0
    assert res_or.total_reward >= res_rf.total_reward - 1e-9
    assert res_or.total_reward >= res_pq.total_reward - 1e-9
    _check_episode_consistency(res_or, rec_or, p)
    assert O.exogenous_signature(rec_or) == O.exogenous_signature(rec_rf)


def test_oracle_replay_equals_prediction_s1_seed_900_ewma() -> None:
    _oracle_checks("S1", _s1_config(), None)


@requires_real_data
def test_oracle_replay_equals_prediction_s1_seed_900_real_replay_baseline() -> None:
    from experiments.post_submission_real_transition import SettingFactory
    from experiments.remeasure_baselines import combined_replay_features
    from forecaster.rt_iot_replay import held_out_replay_rows

    features = combined_replay_features()
    n_benign = int(len(held_out_replay_rows().benign_features))
    _oracle_checks("S1", _s1_config(), SettingFactory(features, n_benign, "baseline"))


def test_scripted_policy_raises_on_an_illegal_planned_action_and_can_fall_back() -> None:
    cfg = {**_s1_config(), "max_steps": 5}
    bad = [int(Action.REUSE)] * 5  # decision 0 is a cold-start session: REUSE is illegal
    sp = O.ScriptedPolicy(bad)
    with pytest.raises(O.PlanDivergedError):
        run_scenario(sp, "S1", cfg, 900)
    assert sp.problems and sp.problems[0]["decision"] == 0
    sp2 = O.ScriptedPolicy(bad, on_problem="fallback")
    res = run_scenario(sp2, "S1", cfg, 900)
    assert sp2.diverged and res.floor_violations == 0


def test_scripted_policy_flags_a_different_decision() -> None:
    cfg = {**_s1_config(), "max_steps": 3}
    res, recs = O.record_episode(ReuseFirstPolicy(), "S1", cfg, 900)
    wrong = [(r.sensitivity_class, (r.floor + 1) % 3) for r in recs]
    sp = O.ScriptedPolicy([r.action for r in recs], wrong)
    with pytest.raises(O.PlanDivergedError):
        run_scenario(sp, "S1", cfg, 900)


def test_resolve_key_type_matches_the_documented_env_rule() -> None:
    # REKEY_NOW: cold start adopts the floor; otherwise max(existing tier, floor); SERVE_x -> x; REUSE keeps the tier
    assert O.resolve_key_type(int(Action.REKEY_NOW), -1, int(Action.SERVE_PQC)) == int(KeyType.PQC)
    assert O.resolve_key_type(int(Action.REKEY_NOW), int(KeyType.HYBRID), int(Action.SERVE_CLASSICAL)) == int(KeyType.HYBRID)
    assert O.resolve_key_type(int(Action.REKEY_NOW), int(KeyType.CLASSICAL), int(Action.SERVE_HYBRID)) == int(KeyType.HYBRID)
    assert O.resolve_key_type(int(Action.SERVE_CLASSICAL), int(KeyType.HYBRID), int(Action.SERVE_CLASSICAL)) == int(KeyType.CLASSICAL)
    assert O.resolve_key_type(int(Action.REUSE), int(KeyType.PQC), int(Action.SERVE_CLASSICAL)) == int(KeyType.PQC)


# ---------------------------------------------------------------------------
# Pool-coupled path (T16 item 5). The marking lives in `run_oracle_episode` of experiments/post_submission_oracle_gap.py
# (T13); it had never fired on the real runs, so it was untested.
# ---------------------------------------------------------------------------


def test_run_oracle_episode_marks_a_pool_coupled_episode_and_records_a_replay_reward() -> None:
    import copy

    from experiments.post_submission_oracle_gap import run_oracle_episode

    cfg = {**_s1_config(), "max_steps": 60}
    p = O.CostParams.from_config(cfg)
    res_rf, rf_recs = O.record_episode(ReuseFirstPolicy(), "S1", cfg, 900)
    assert res_rf.episode_metrics.regret_events == 0  # the planning (reference) episode has no deferral
    ref_sig = O.exogenous_signature(rf_recs)

    # same episode, nothing coupled: the default pool covers the plan, the replay equals the DP prediction
    ep_ok, _ = run_oracle_episode("S1", cfg, 900, None, p, rf_recs, ref_sig, "default pool")
    assert ep_ok["pool_coupled"] is False and ep_ok["replay_problems"] == []
    assert ep_ok["replay_reward"] == pytest.approx(ep_ok["predicted_reward"], abs=1e-6)

    # replay on a pool far too small for the planned hybrid draws (the DP ignores pool shortage by design)
    tiny = copy.deepcopy(cfg)
    tiny["pool"]["capacity_bits"] = 100
    ep, recs = run_oracle_episode("S1", tiny, 900, None, p, rf_recs, ref_sig, "tiny pool")
    assert ep["pool_coupled"] is True
    assert ep["replay_problems"], "the replay should have left the plan (deferral changes the request order)"
    assert ep["regret_events"] > 0
    assert ep["replay_reward"] == pytest.approx(ep["reward"])  # recorded, finite, and the episode's own reward
    assert np.isfinite(ep["replay_reward"])
    assert ep["replay_reward"] < ep["predicted_reward"]  # the DP value is only an upper bound here
    assert ep["floor_violations"] == 0
    assert ep["exo_checked"] is None or ep["exo_checked"] is False  # exogeneity is not checked for a coupled episode
    assert len(recs) == ep["n_decisions"]
