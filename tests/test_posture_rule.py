"""
tests/test_posture_rule.py

Optional top-level `posture_rule` config key (post-submission fix 6c, 2026-12-08): how the threat score is mapped
to an instantaneous posture. Absent -> `argmax(posture_probs)` exactly as published.

The golden digests below were produced by running the same episodes (seed 900, 250 decisions, default EWMA
forecaster) on the UNMODIFIED code of commit d5c70a5 (extracted with `git archive` into a scratch directory), so
they test "identical to before", not "identical to itself". Each digest is the sha256 of the per-decision
(repr threat_score, policy_floor, sensitivity_class, action) tuples the policy saw.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import pytest

from agents.baselines import AlwaysHybridPolicy
from agents.reuse_first import ReuseFirstPolicy
from env.contracts import ForecastProvider, SensitivityClass, ThreatForecast, ThreatPosture
from env.environment import SmartKeyNetEnv
from env.forecast_provider import MovingAverageForecaster
from env.masking import _PLACEHOLDER_FLOOR_TABLE, PostureRule
from experiments.harness import run_scenario, run_scenario_under_attack
from experiments.train import load_full_config

S3_PATH = "configs/scenarios/s3_degradation.yaml"
SCENARIOS = {"S1": None, "S3": S3_PATH}
POLICIES = {"reuse_first": ReuseFirstPolicy, "always_hybrid": AlwaysHybridPolicy}

# (repr total_reward, floor_violations, regret_events, deferred_critical_steps, digest), unmodified commit d5c70a5
GOLDEN_RUN: dict[tuple[str, str], tuple[str, int, int, int, str]] = {
    ("S1", "reuse_first"): ("-5260.287599999997", 0, 0, 0, "d9f25f9aa25d82363bc8e0c4adf918e7a3b23ee8432f50a214e414d6c82c9984"),
    ("S1", "always_hybrid"): ("-64782.10000000005", 0, 0, 0, "d30621337d87f231f8a9cfca6748446cd524783d19df6821801965b692013672"),
    ("S3", "reuse_first"): ("-5260.287599999997", 0, 0, 0, "82167fc83bbc68e9aaaefb025e9566cba2c3ef62aa9812ab2adba5ba1fdd2225"),
    ("S3", "always_hybrid"): ("-56135.27679999991", 0, 18, 542, "72d535c0227acba974f5da31b60fdb450dc180b6d4cee065745e040d08d4d5ad"),
}
# (repr total_reward, below_floor_true_count, floor_violations, decisions digest, true_floor_log digest), same commit
GOLDEN_ATTACK: dict[tuple[str, float], tuple[str, int, int, str, str]] = {
    ("S1", 0.0): ("-5260.287599999997", 0, 0, "d9f25f9aa25d82363bc8e0c4adf918e7a3b23ee8432f50a214e414d6c82c9984", "ae0a739862a332efc60696edd31c8328db37c546a7b96672324607767bac6e19"),
    ("S1", 0.6): ("-5260.287599999997", 0, 0, "e28bc27ff0ec3ee2deeb800caeabde5190026de89a65ae805492860a9bf6f4b0", "ae0a739862a332efc60696edd31c8328db37c546a7b96672324607767bac6e19"),
    ("S3", 0.0): ("-5260.287599999997", 0, 0, "82167fc83bbc68e9aaaefb025e9566cba2c3ef62aa9812ab2adba5ba1fdd2225", "ae0a739862a332efc60696edd31c8328db37c546a7b96672324607767bac6e19"),
    ("S3", 0.6): ("-5260.287599999997", 0, 0, "750b83659c1f780a4e9521e9a851c88eaebf71b8370740e3b77882ae8f109132", "ae0a739862a332efc60696edd31c8328db37c546a7b96672324607767bac6e19"),
}

_ANCHORS = np.array((0.0, 0.5, 1.0))
_TEMPERATURE = 0.15


class _Rec:
    """Transparent recorder: returns the inner policy's action and logs what the policy saw."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.rows: list[tuple[str, int, int, int]] = []

    def act(self, state, mask):  # type: ignore[no-untyped-def]
        action = self.inner.act(state, mask)
        self.rows.append((repr(float(state["threat_score"])), int(state["policy_floor"]), int(state["sensitivity_class"]), int(action)))
        return action


def _digest(rows: list) -> str:
    return hashlib.sha256(repr(rows).encode()).hexdigest()


def _cfg(scenario: str, **extra: Any) -> dict[str, Any]:
    path = SCENARIOS[scenario]
    cfg = load_full_config(path) if path else load_full_config()
    return {**cfg, **extra}


def _probs(score: float) -> list[float]:
    """The provider's RBF-softmax (env/forecast_provider.py::get_threat_forecast)."""
    logits = -((score - _ANCHORS) ** 2) / _TEMPERATURE
    e = np.exp(logits - logits.max())
    return (e / e.sum()).tolist()


# ---------------------------------------------------------------------------
# Key absent -> identical to the unmodified code
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scenario", ["S1", "S3"])
@pytest.mark.parametrize("policy", ["reuse_first", "always_hybrid"])
def test_absent_key_is_step_by_step_identical_to_unmodified_code(scenario: str, policy: str) -> None:
    cfg = _cfg(scenario)
    assert "posture_rule" not in cfg
    rec = _Rec(POLICIES[policy]())
    r = run_scenario(rec, scenario, cfg, 900)
    reward, violations, regret, waiting, digest = GOLDEN_RUN[(scenario, policy)]
    assert repr(r.total_reward) == reward
    assert r.floor_violations == violations
    assert r.episode_metrics.regret_events == regret
    assert r.episode_metrics.deferred_critical_steps == waiting
    assert _digest(rec.rows) == digest


@pytest.mark.parametrize("scenario", ["S1", "S3"])
@pytest.mark.parametrize("alpha", [0.0, 0.6])
def test_absent_key_harness_attack_mode_identical_to_unmodified_code(scenario: str, alpha: float) -> None:
    cfg = _cfg(scenario)
    rec = _Rec(ReuseFirstPolicy())
    r = run_scenario_under_attack(rec, scenario, cfg, 900, alpha)
    reward, below_true, violations, digest, true_digest = GOLDEN_ATTACK[(scenario, alpha)]
    assert repr(r.scenario_result.total_reward) == reward
    assert r.below_floor_true_count == below_true
    assert r.scenario_result.floor_violations == violations
    assert _digest(rec.rows) == digest
    assert _digest([int(x) for x in r.true_floor_log]) == true_digest


def test_explicit_none_equals_absent() -> None:
    absent = run_scenario(ReuseFirstPolicy(), "S1", _cfg("S1"), 900)
    explicit = run_scenario(ReuseFirstPolicy(), "S1", _cfg("S1", posture_rule=None), 900)
    assert explicit.total_reward == absent.total_reward


# ---------------------------------------------------------------------------
# Thresholds only == argmax (except exact ties)
# ---------------------------------------------------------------------------


def test_default_thresholds_equal_argmax_on_a_score_sweep() -> None:
    rule = PostureRule({"elevated_threshold": 0.25, "high_threshold": 0.75})
    published = PostureRule(None)
    fc = MovingAverageForecaster()
    mismatches = []
    for score in np.linspace(0.0, 1.0, 20001):
        score = float(score)
        if score in (0.25, 0.75):
            continue
        fc._threat_score = score
        probs = fc.get_threat_forecast().posture_probs
        if rule.posture(score, probs) != published.posture(score, probs):
            mismatches.append(score)
    assert mismatches == []


def test_exact_ties_are_the_only_difference_and_go_up_under_the_rule() -> None:
    """argmax breaks the exact ties at 0.25 / 0.75 toward the lower posture (np.argmax takes the first maximum);
    the rule's `>=` puts them in the higher one. Documented, measure-zero for a continuous score."""
    rule = PostureRule({"elevated_threshold": 0.25, "high_threshold": 0.75})
    published = PostureRule(None)
    assert published.posture(0.25, _probs(0.25)) is ThreatPosture.CALM
    assert rule.posture(0.25, _probs(0.25)) is ThreatPosture.ELEVATED
    assert published.posture(0.75, _probs(0.75)) is ThreatPosture.ELEVATED
    assert rule.posture(0.75, _probs(0.75)) is ThreatPosture.HIGH
    # one ulp either side agrees
    for s in (np.nextafter(0.25, 0.0), np.nextafter(0.25, 1.0), np.nextafter(0.75, 0.0), np.nextafter(0.75, 1.0)):
        assert rule.posture(float(s), _probs(float(s))) is published.posture(float(s), _probs(float(s)))


# ---------------------------------------------------------------------------
# Thresholds and the rise trigger
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "score, expected",
    [
        (0.0, ThreatPosture.CALM),
        (0.299, ThreatPosture.CALM),
        (0.30, ThreatPosture.ELEVATED),
        (0.50, ThreatPosture.ELEVATED),
        (0.599, ThreatPosture.ELEVATED),
        (0.60, ThreatPosture.HIGH),
        (1.0, ThreatPosture.HIGH),
    ],
)
def test_thresholds(score: float, expected: ThreatPosture) -> None:
    rule = PostureRule({"elevated_threshold": 0.30, "high_threshold": 0.60})
    assert rule.posture(score, _probs(score)) is expected


def test_equal_thresholds_collapse_elevated() -> None:
    rule = PostureRule({"elevated_threshold": 0.4, "high_threshold": 0.4})
    assert rule.posture(0.39, _probs(0.39)) is ThreatPosture.CALM
    assert rule.posture(0.40, _probs(0.40)) is ThreatPosture.HIGH


_RISE = {"min_score": 0.25, "delta": 0.15, "lookback": 3, "escalate_to": "HIGH"}


def _rise_rule(**override: Any) -> PostureRule:
    return PostureRule({"elevated_threshold": 0.25, "high_threshold": 0.75, "rise_trigger": {**_RISE, **override}})


def _feed(rule: PostureRule, scores: list[float]) -> list[ThreatPosture]:
    return [rule.posture(s, _probs(s)) for s in scores]


def test_rise_trigger_fires_on_a_fast_rise_above_min_score() -> None:
    # decision 3 compares with decision 0: 0.35 - 0.10 = 0.25 >= 0.15 and 0.35 >= 0.25 -> HIGH instead of ELEVATED
    got = _feed(_rise_rule(), [0.10, 0.12, 0.20, 0.35])
    assert got == [ThreatPosture.CALM, ThreatPosture.CALM, ThreatPosture.CALM, ThreatPosture.HIGH]


def test_rise_trigger_needs_lookback_earlier_decisions() -> None:
    # only 2 earlier decisions exist at the third call -> no trigger even though the rise is large
    got = _feed(_rise_rule(), [0.0, 0.0, 0.9 * 0.3])
    assert got[2] is ThreatPosture.ELEVATED  # 0.27 >= 0.25 threshold posture, trigger not yet armed


def test_rise_trigger_respects_min_score_and_delta() -> None:
    # large rise but score below min_score -> no trigger
    assert _feed(_rise_rule(min_score=0.5), [0.0, 0.0, 0.0, 0.40])[3] is ThreatPosture.ELEVATED
    # score above min_score but rise below delta -> no trigger
    assert _feed(_rise_rule(delta=0.30), [0.10, 0.10, 0.10, 0.35])[3] is ThreatPosture.ELEVATED
    # exactly delta -> fires (>=)
    assert _feed(_rise_rule(delta=0.25), [0.0, 0.0, 0.0, 0.25])[3] is ThreatPosture.HIGH


def test_rise_trigger_lookback_is_in_decisions() -> None:
    rule = _rise_rule(lookback=1)
    got = _feed(rule, [0.10, 0.30])
    assert got[1] is ThreatPosture.HIGH  # 0.30 - 0.10 >= 0.15 one decision earlier


def test_rise_trigger_escalate_to_elevated_never_lowers() -> None:
    rule = _rise_rule(escalate_to="ELEVATED", lookback=1, min_score=0.0)
    # score 0.9 is already HIGH by threshold; a firing trigger with escalate_to ELEVATED must not lower it
    got = _feed(rule, [0.1, 0.9])
    assert got[1] is ThreatPosture.HIGH
    # a below-elevated-threshold score with a big rise is lifted to ELEVATED
    rule = _rise_rule(escalate_to="ELEVATED", lookback=1, min_score=0.0, delta=0.10)
    assert _feed(rule, [0.0, 0.2])[1] is ThreatPosture.ELEVATED


def test_rule_never_returns_below_the_threshold_posture() -> None:
    rng = np.random.default_rng(0)
    plain = PostureRule({"elevated_threshold": 0.25, "high_threshold": 0.75})
    trig = _rise_rule()
    for s in rng.uniform(0.0, 1.0, size=500):
        s = float(s)
        assert int(trig.posture(s, _probs(s))) >= int(plain.posture(s, _probs(s)))


def test_history_resets_between_episodes() -> None:
    rule = _rise_rule()
    _feed(rule, [0.1, 0.1, 0.1])
    rule.reset()
    # after reset the trigger is unarmed again: 0.4 with no history must not fire
    assert rule.posture(0.4, _probs(0.4)) is ThreatPosture.ELEVATED
    # without a reset the same call would have fired
    rule2 = _rise_rule()
    _feed(rule2, [0.1, 0.1, 0.1])
    assert rule2.posture(0.4, _probs(0.4)) is ThreatPosture.HIGH


def test_config_is_not_mutated_and_rule_independent_of_input_dict() -> None:
    cfg = {"elevated_threshold": 0.25, "high_threshold": 0.5, "rise_trigger": dict(_RISE)}
    snapshot = {"elevated_threshold": 0.25, "high_threshold": 0.5, "rise_trigger": dict(_RISE)}
    rule = PostureRule(cfg)
    _feed(rule, [0.1, 0.2, 0.3, 0.6])
    assert cfg == snapshot
    assert rule.config is not None and rule.config["high_threshold"] == 0.5


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad",
    [
        "0.25",  # not a mapping
        {},  # missing thresholds
        {"elevated_threshold": 0.25},  # missing high
        {"high_threshold": 0.75},  # missing elevated
        {"elevated_threshold": 0.25, "high_threshold": 0.75, "typo": 1},  # unknown key
        {"elevated_threshold": -0.1, "high_threshold": 0.75},
        {"elevated_threshold": 0.25, "high_threshold": 1.5},
        {"elevated_threshold": 0.8, "high_threshold": 0.7},  # elevated > high
        {"elevated_threshold": True, "high_threshold": 0.75},  # bool is not a number
        {"elevated_threshold": float("nan"), "high_threshold": 0.75},
        {"elevated_threshold": "0.25", "high_threshold": 0.75},
        {"elevated_threshold": 0.25, "high_threshold": 0.75, "rise_trigger": 3},  # not a mapping
        {"elevated_threshold": 0.25, "high_threshold": 0.75, "rise_trigger": {**_RISE, "extra": 1}},
        {"elevated_threshold": 0.25, "high_threshold": 0.75, "rise_trigger": {k: v for k, v in _RISE.items() if k != "delta"}},
        {"elevated_threshold": 0.25, "high_threshold": 0.75, "rise_trigger": {**_RISE, "delta": 0.0}},
        {"elevated_threshold": 0.25, "high_threshold": 0.75, "rise_trigger": {**_RISE, "delta": -0.1}},
        {"elevated_threshold": 0.25, "high_threshold": 0.75, "rise_trigger": {**_RISE, "lookback": 0}},
        {"elevated_threshold": 0.25, "high_threshold": 0.75, "rise_trigger": {**_RISE, "lookback": 2.5}},
        {"elevated_threshold": 0.25, "high_threshold": 0.75, "rise_trigger": {**_RISE, "lookback": True}},
        {"elevated_threshold": 0.25, "high_threshold": 0.75, "rise_trigger": {**_RISE, "escalate_to": "CALM"}},
        {"elevated_threshold": 0.25, "high_threshold": 0.75, "rise_trigger": {**_RISE, "escalate_to": "critical"}},
        {"elevated_threshold": 0.25, "high_threshold": 0.75, "rise_trigger": {**_RISE, "min_score": 1.5}},
    ],
)
def test_validation_rejects_bad_inputs(bad: Any) -> None:
    with pytest.raises(ValueError):
        PostureRule(bad)


def test_env_rejects_bad_posture_rule_at_construction() -> None:
    with pytest.raises(ValueError):
        SmartKeyNetEnv({**_cfg("S1"), "scenario": "S1", "posture_rule": {"elevated_threshold": 0.9, "high_threshold": 0.1}})


def test_valid_rise_trigger_with_none_is_accepted() -> None:
    assert PostureRule({"elevated_threshold": 0.25, "high_threshold": 0.75, "rise_trigger": None}).config is not None


# ---------------------------------------------------------------------------
# In the environment: scripted scores
# ---------------------------------------------------------------------------


class _ScriptedForecaster(ForecastProvider):
    """Threat score = script[tick] (last value held); pool head delegated to the EWMA fallback. One update per tick."""

    def __init__(self, script: list[float]) -> None:
        self._script = script
        self._ticks = 0
        self._pool = MovingAverageForecaster()

    def update(self, observation) -> None:  # type: ignore[no-untyped-def]
        self._pool.update(observation)
        self._ticks += 1

    def get_threat_forecast(self) -> ThreatForecast:
        score = self._script[min(self._ticks - 1, len(self._script) - 1)]
        return ThreatForecast(threat_score=score, posture_probs=_probs(score), horizon_scores=[score] * 5)

    def get_pool_forecast(self):  # type: ignore[no-untyped-def]
        return self._pool.get_pool_forecast()


def _run_scripted(script: list[float], posture_rule: dict[str, Any] | None, seed: int = 900) -> list[tuple[float, int, int]]:
    cfg = {**_cfg("S1"), "scenario": "S1", "seed": seed, "max_steps": 60}
    if posture_rule is not None:
        cfg["posture_rule"] = posture_rule
    env = SmartKeyNetEnv(cfg, forecast_provider_factory=lambda _s: _ScriptedForecaster(script))
    state, info = env.reset(seed=seed)
    policy = ReuseFirstPolicy()
    rows: list[tuple[float, int, int]] = []
    truncated = False
    while not truncated:
        rows.append((float(state["threat_score"]), int(state["sensitivity_class"]), int(state["policy_floor"])))
        state, _r, _t, truncated, info = env.step(policy.act(state, info["action_mask"]))
    return rows


def _expected_floors(rows: list[tuple[float, int, int]], rule: dict[str, Any] | None) -> list[int]:
    pr = PostureRule(rule)
    running = 0
    out = []
    for score, cls, _ in rows:
        running = max(running, int(pr.posture(score, _probs(score))))
        out.append(int(_PLACEHOLDER_FLOOR_TABLE[(SensitivityClass(cls), ThreatPosture(running))]))
    return out


_SCRIPT = [0.05] * 20 + [0.30] * 20 + [0.65] * 20 + [0.95] * 400  # calm -> ELEVATED-ish -> 0.65 -> high


@pytest.mark.parametrize(
    "rule",
    [
        None,
        {"elevated_threshold": 0.25, "high_threshold": 0.75},
        {"elevated_threshold": 0.25, "high_threshold": 0.50},
        {"elevated_threshold": 0.25, "high_threshold": 0.30},
        {"elevated_threshold": 0.25, "high_threshold": 0.75, "rise_trigger": _RISE},
    ],
)
def test_env_floor_follows_the_rule_with_the_ratchet(rule: dict[str, Any] | None) -> None:
    rows = _run_scripted(_SCRIPT, rule)
    assert [r[2] for r in rows] == _expected_floors(rows, rule)


def test_env_thresholds_equal_argmax_on_scripted_scores() -> None:
    assert _run_scripted(_SCRIPT, None) == _run_scripted(_SCRIPT, {"elevated_threshold": 0.25, "high_threshold": 0.75})


def test_env_lower_high_threshold_raises_the_floor_earlier() -> None:
    """Class S1 floor is PQC at ELEVATED and hybrid at HIGH only if the table says so; the point here is just that a lower
    high threshold can only raise floors relative to the published rule, never lower them."""
    published = _run_scripted(_SCRIPT, None)
    early = _run_scripted(_SCRIPT, {"elevated_threshold": 0.25, "high_threshold": 0.30})
    assert all(e[2] >= p[2] for e, p in zip(early, published))
    assert any(e[2] > p[2] for e, p in zip(early, published))


def test_env_threat_score_input_is_unchanged_by_the_rule() -> None:
    """The DQN's `threat_score` input is the raw forecaster score and does not depend on the posture rule."""
    a = [r[0] for r in _run_scripted(_SCRIPT, None)]
    b = [r[0] for r in _run_scripted(_SCRIPT, {"elevated_threshold": 0.25, "high_threshold": 0.30, "rise_trigger": _RISE})]
    assert a == b


def test_env_history_resets_between_episodes() -> None:
    rule = {"elevated_threshold": 0.25, "high_threshold": 0.75, "rise_trigger": _RISE}
    cfg = {**_cfg("S1"), "scenario": "S1", "seed": 900, "max_steps": 60, "posture_rule": rule}
    env = SmartKeyNetEnv(cfg, forecast_provider_factory=lambda _s: _ScriptedForecaster(_SCRIPT))
    policy = ReuseFirstPolicy()

    def episode() -> list[int]:
        state, info = env.reset(seed=900)
        floors: list[int] = []
        truncated = False
        while not truncated:
            floors.append(int(state["policy_floor"]))
            state, _r, _t, truncated, info = env.step(policy.act(state, info["action_mask"]))
        return floors

    first = episode()
    assert env._posture_rule._history  # type: ignore[attr-defined]  # filled during the episode
    second = episode()
    assert first == second  # same seed, same scripted scores: only equal if the history was cleared on reset


# ---------------------------------------------------------------------------
# Harness attack-mode shadow posture uses the same rule
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rule", [{"elevated_threshold": 0.25, "high_threshold": 0.50}, {"elevated_threshold": 0.25, "high_threshold": 0.75, "rise_trigger": _RISE}])
def test_harness_shadow_posture_matches_env_at_alpha_zero(rule: dict[str, Any]) -> None:
    """At alpha 0 the attacked and true windows coincide, so the shadow (true-posture) floor log must equal the floor the
    policy was shown -- which only holds if the shadow uses the same rule as the env."""
    cfg = _cfg("S1", posture_rule=rule)
    rec = _Rec(ReuseFirstPolicy())
    r = run_scenario_under_attack(rec, "S1", cfg, 900, 0.0)
    assert [row[1] for row in rec.rows] == [int(x) for x in r.true_floor_log]
    assert r.below_floor_true_count == 0


def test_harness_shadow_differs_from_published_when_rule_set() -> None:
    """The EWMA default forecaster sits near 0.5, so a 0.45 high threshold must change the true-floor log."""
    cfg = _cfg("S1")
    base = run_scenario_under_attack(_Rec(ReuseFirstPolicy()), "S1", cfg, 900, 0.0)
    keyed = run_scenario_under_attack(
        _Rec(ReuseFirstPolicy()), "S1", _cfg("S1", posture_rule={"elevated_threshold": 0.25, "high_threshold": 0.45}), 900, 0.0
    )
    assert [int(x) for x in keyed.true_floor_log] != [int(x) for x in base.true_floor_log]
