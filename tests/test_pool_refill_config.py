"""
tests/test_pool_refill_config.py

Optional `pool.mean_skr_kbps` config key (post-submission fix 3a, 2026-12-08).

Absent key -> `SmartKeyNetEnv.reset()` passes nothing to `SyntheticSKRQBERTrace`, so its dataclass
default (200.0 kbps) applies and every episode is bit-for-bit what it was before the key existed.

The golden numbers below were produced by running the same episodes (seed 900, 250 decisions,
`run_scenario`, default forecaster) on the UNMODIFIED code of commit 36058b5 (extracted with `git archive`
into a scratch directory), so they test "identical to before", not "identical to itself".
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from agents.baselines import AlwaysHybridPolicy
from agents.reuse_first import ReuseFirstPolicy
from env.environment import SmartKeyNetEnv
from env.pool_sim import SyntheticSKRQBERTrace
from experiments.harness import run_scenario
from experiments.train import load_full_config

S3_PATH = "configs/scenarios/s3_degradation.yaml"
SCENARIOS = {"S1": None, "S3": S3_PATH}

# (total_reward repr, regret_events, deferred_critical_steps) at seed 900, unmodified code of commit 36058b5
GOLDEN: dict[tuple[str, str], tuple[float, int, int]] = {
    ("S1", "always_hybrid"): (-64782.10000000005, 0, 0),
    ("S1", "reuse_first"): (-5260.287599999997, 0, 0),
    ("S3", "always_hybrid"): (-56135.27679999991, 18, 542),
    ("S3", "reuse_first"): (-5260.287599999997, 0, 0),
}
POLICIES = {"always_hybrid": AlwaysHybridPolicy, "reuse_first": ReuseFirstPolicy}


def _cfg(scenario: str, pool_extra: dict[str, Any] | None = None) -> dict[str, Any]:
    path = SCENARIOS[scenario]
    cfg = load_full_config(path) if path else load_full_config()
    cfg = {**cfg, "pool": {**cfg["pool"]}}
    if pool_extra:
        cfg["pool"].update(pool_extra)
    return cfg


@pytest.mark.parametrize("scenario", ["S1", "S3"])
@pytest.mark.parametrize("policy", ["always_hybrid", "reuse_first"])
def test_absent_key_is_bit_for_bit_identical_to_unmodified_code(scenario: str, policy: str) -> None:
    cfg = _cfg(scenario)
    assert "mean_skr_kbps" not in cfg["pool"]
    r = run_scenario(POLICIES[policy](), scenario, cfg, 900)
    reward, regret, waiting = GOLDEN[(scenario, policy)]
    assert r.total_reward == reward
    assert r.episode_metrics.regret_events == regret
    assert r.episode_metrics.deferred_critical_steps == waiting


@pytest.mark.parametrize("scenario", ["S1", "S3"])
@pytest.mark.parametrize("policy", ["always_hybrid", "reuse_first"])
def test_explicit_200_equals_absent(scenario: str, policy: str) -> None:
    absent = run_scenario(POLICIES[policy](), scenario, _cfg(scenario), 900)
    explicit = run_scenario(POLICIES[policy](), scenario, _cfg(scenario, {"mean_skr_kbps": 200.0}), 900)
    assert explicit.total_reward == absent.total_reward
    assert explicit.episode_metrics.regret_events == absent.episode_metrics.regret_events
    assert explicit.episode_metrics.deferred_critical_steps == absent.episode_metrics.deferred_critical_steps


@pytest.mark.parametrize("scenario", ["S1", "S3"])
def test_absent_key_trace_equals_direct_default_trace(scenario: str) -> None:
    """Tick by tick, the env's pool trace is the default SyntheticSKRQBERTrace for the same seed."""
    cfg = {**_cfg(scenario), "scenario": scenario}
    env = SmartKeyNetEnv(cfg)
    env.reset(seed=900)
    kwargs: dict[str, Any] = {}
    if scenario == "S3":
        q = cfg["qkd_degradation"]
        kwargs = {
            "spike_start": q["spike_start"],
            "spike_duration": q["spike_duration"],
            "spike_magnitude": q["spike_magnitude"],
            "spike_skr_multiplier": q["spike_skr_multiplier"],
        }
    direct = SyntheticSKRQBERTrace(n_steps=500, seed=900, **kwargs)
    expected = list(iter(direct))
    got = []
    it = iter(env._pool_sim._trace)  # type: ignore[union-attr]
    for _ in range(500):
        got.append(next(it))
    assert got == expected


def test_low_value_changes_refill_to_about_one_draw_per_tick() -> None:
    cfg = {**_cfg("S1", {"mean_skr_kbps": 0.256, "capacity_bits": 10_000_000, "initial_fill_frac": 0.0}), "scenario": "S1"}
    env = SmartKeyNetEnv(cfg)
    env.reset(seed=900)
    sim = env._pool_sim
    assert sim is not None
    assert sim._trace.mean_skr_kbps == 0.256  # type: ignore[attr-defined]
    sim.reset()
    fills = [0.0]
    for _ in range(2000):
        fills.append(sim.step().fill)
    refilled = np.diff(fills)
    assert abs(float(refilled.mean()) - 256.0) < 0.02 * 256.0  # ~256 bits per tick (10 % noise, 2000 ticks)
    # and it is genuinely different from the default 200 kbps (200,000 bits per tick)
    assert float(refilled.mean()) < 1000.0


def test_low_refill_makes_hybrid_demand_wait() -> None:
    """Behavioural check: AlwaysHybrid on a small, slow pool defers requests; on the default pool it never does."""
    slow = run_scenario(AlwaysHybridPolicy(), "S1", _cfg("S1", {"mean_skr_kbps": 0.128, "capacity_bits": 2560}), 900)
    assert slow.episode_metrics.regret_events > 0
    assert slow.floor_violations == 0


@pytest.mark.parametrize("bad", [0, 0.0, -1.0, -0.001, float("nan"), float("inf"), float("-inf"), "200", "fast", None, True, [200.0]])
def test_invalid_values_are_rejected(bad: Any) -> None:
    cfg = {**_cfg("S1", {"mean_skr_kbps": bad}), "scenario": "S1"}
    with pytest.raises(ValueError, match="mean_skr_kbps"):
        SmartKeyNetEnv(cfg)


@pytest.mark.parametrize("good", [1, 200, 0.128, 0.256, np.float64(1.0), np.int64(3)])
def test_valid_values_are_accepted(good: Any) -> None:
    cfg = {**_cfg("S1", {"mean_skr_kbps": good}), "scenario": "S1"}
    env = SmartKeyNetEnv(cfg)
    assert env._pool_mean_skr_kbps == float(good)
    assert math.isfinite(env._pool_mean_skr_kbps)
