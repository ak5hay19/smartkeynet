"""Tests for the optional named tenant profiles (`tenant_profiles_path`,
post-submission fix 2a) and the floor-derived `hybrid_mandatory_mode:
from_floor` (fix 2b), 2026-12-08.

The contract under test: with neither key set every scenario behaves exactly as
before; with `tenant_profiles_path` S1/S2/S3 draw requests from ten named
tenants with a fixed class (S4/S6 reject the key); with `from_floor` a request
counts as hybrid-mandatory iff its own floor is SERVE_HYBRID.
"""

from __future__ import annotations

import copy
import itertools
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from agents.baselines import AlwaysHybridPolicy, AlwaysPQCPolicy, RandomPolicy, StaticThresholdPolicy
from agents.reuse_first import ReuseFirstPolicy
from env.contracts import Action, SensitivityClass, ThreatPosture
from env.deferral_queue import DeferralQueue
from env.environment import SmartKeyNetEnv
from env.request_generator import (
    RequestGenerator,
    build_tenant_graph_from_profiles,
    load_tenant_profiles,
)
from experiments.harness import run_scenario
from experiments.train import load_full_config

_REPO = Path(__file__).resolve().parent.parent
PROFILES = "configs/tenant_profiles/india_sectors.yaml"
SCENARIO_CONFIGS = {
    "S1": None,
    "S2": "configs/scenarios/s2_hndl.yaml",
    "S3": "configs/scenarios/s3_degradation.yaml",
    "S6": "configs/scenarios/s6_migration.yaml",
}
SEED = 900
STEPS = 250


def _config(scenario: str, **extra: Any) -> dict[str, Any]:
    path = SCENARIO_CONFIGS[scenario]
    cfg = load_full_config(_REPO / path) if path else load_full_config()
    cfg = copy.deepcopy(cfg)
    cfg.update(extra)
    return cfg


def _drive(config: dict[str, Any], scenario: str, policy: Any, seed: int = SEED, steps: int = STEPS) -> dict[str, Any]:
    """Drive the env directly; record every decision's request, floor, mask, action and reward."""
    env = SmartKeyNetEnv({**config, "scenario": scenario, "seed": seed, "max_steps": steps})
    state, info = env.reset(seed=seed)
    decisions: list[tuple] = []
    regrets = 0
    total = 0.0
    truncated = False
    while not truncated:
        req = dict(env._current_request)
        mask = [bool(x) for x in info["action_mask"]]
        action = policy.act(state, info["action_mask"])
        floor = int(state["policy_floor"])
        state, reward, _, truncated, info = env.step(action)
        total += reward
        regrets += len(info["regret_events"])
        decisions.append((tuple(sorted(req.items())), floor, tuple(mask), int(action), float(reward)))
    return {"decisions": decisions, "regrets": regrets, "total": total}


# ---------------------------------------------------------------------------
# 1. Defaults unchanged
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scenario", ["S1", "S2", "S3", "S6"])
@pytest.mark.parametrize("policy_cls", [AlwaysHybridPolicy, ReuseFirstPolicy])
def test_default_unchanged_with_explicit_random_mode(scenario, policy_cls):
    neither = _drive(_config(scenario), scenario, policy_cls())
    explicit = _drive(_config(scenario, hybrid_mandatory_mode="random"), scenario, policy_cls())
    assert neither["decisions"] == explicit["decisions"]
    assert neither["regrets"] == explicit["regrets"]
    assert neither["total"] == explicit["total"]
    assert len(neither["decisions"]) == STEPS


def test_default_stream_is_the_random_stream_not_the_named_tenants():
    env = SmartKeyNetEnv({**_config("S1"), "scenario": "S1", "seed": SEED, "max_steps": 100})
    env.reset(seed=SEED)
    assert env._profile_graph is None
    assert env._hybrid_mandatory_mode == "random"
    tenants = set()
    for _ in range(100):
        tenants.add(env._current_request["tenant"])
        env.step(AlwaysHybridPolicy().act({}, env.action_mask()))
    assert tenants <= {"hospital", "fintech", "logging", "iot-telemetry"}


def test_unknown_hybrid_mandatory_mode_rejected():
    with pytest.raises(ValueError):
        SmartKeyNetEnv(_config("S1", hybrid_mandatory_mode="sometimes"))


# ---------------------------------------------------------------------------
# 2. Profiles
# ---------------------------------------------------------------------------


def test_profile_file_loads_ten_named_tenants_with_the_specified_mix():
    profiles = load_tenant_profiles(PROFILES)
    assert [p["tenant_id"] for p in profiles] == [f"tenant_{i}" for i in range(10)]
    assert [p["sensitivity_class"] for p in profiles] == [3, 3, 2, 2, 2, 1, 1, 1, 0, 0]
    assert all(p["traffic_weight"] == 1.0 for p in profiles)
    assert all(p["pqc_capable"] is True for p in profiles)
    assert all(p["basis"]["kind"] in ("source", "judgment") for p in profiles)


def test_profile_graph_has_the_attributes_request_generator_reads():
    graph = build_tenant_graph_from_profiles(load_tenant_profiles(PROFILES))
    tenants = {n: a for n, a in graph.nodes(data=True) if a.get("kind") == "tenant"}
    assert len(tenants) == 10
    for attrs in tenants.values():
        for key in ("sensitivity_class", "traffic_rate", "pqc_capable", "services", "display_name"):
            assert key in attrs


@pytest.mark.parametrize("scenario", ["S1", "S2", "S3"])
def test_profiles_every_request_has_its_tenants_fixed_class(scenario):
    profiles = {p["tenant_id"]: p for p in load_tenant_profiles(PROFILES)}
    cfg = _config(scenario, tenant_profiles_path=PROFILES)
    env = SmartKeyNetEnv({**cfg, "scenario": scenario, "seed": SEED, "max_steps": 300})
    env.reset(seed=SEED)
    seen_tenants: set[str] = set()
    for _ in range(300):
        req = env._current_request
        assert req["tenant"] in profiles
        assert req["sensitivity_class"] == profiles[req["tenant"]]["sensitivity_class"]
        assert req["service"] in profiles[req["tenant"]]["services"]
        seen_tenants.add(req["tenant"])
        env.step(AlwaysHybridPolicy().act({}, env.action_mask()))
    assert len(seen_tenants) >= 8  # equal weights -> nearly all ten tenants appear in 300 requests


def test_profiles_class_shares_over_2000_requests_near_20_30_30_20():
    graph = build_tenant_graph_from_profiles(load_tenant_profiles(PROFILES))
    reqs = list(itertools.islice(iter(RequestGenerator(graph, seed=7)), 2000))
    assert len(reqs) == 2000
    counts = Counter(r["sensitivity_class"] for r in reqs)
    for cls, want in ((0, 0.20), (1, 0.30), (2, 0.30), (3, 0.20)):
        assert abs(counts[cls] / 2000 - want) <= 0.05, (cls, counts)


def test_profiles_are_deterministic_per_seed():
    cfg = _config("S1", tenant_profiles_path=PROFILES)
    a = _drive(cfg, "S1", ReuseFirstPolicy())
    b = _drive(cfg, "S1", ReuseFirstPolicy())
    assert a["decisions"] == b["decisions"]


# ---------------------------------------------------------------------------
# 3. Rejections
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scenario", ["S4", "S6"])
def test_profiles_rejected_for_s4_and_s6(scenario):
    path = {"S4": "configs/scenarios/s4_ddos.yaml", "S6": "configs/scenarios/s6_migration.yaml"}[scenario]
    cfg = load_full_config(_REPO / path)
    cfg = {**cfg, "tenant_profiles_path": PROFILES}
    with pytest.raises(ValueError, match="tenant_profiles_path"):
        SmartKeyNetEnv(cfg)


def _write_profiles(tmp_path: Path, mutate) -> Path:
    doc = yaml.safe_load((_REPO / PROFILES).read_text(encoding="utf-8"))
    mutate(doc)
    out = tmp_path / "profiles.yaml"
    out.write_text(yaml.safe_dump(doc), encoding="utf-8")
    return out


def test_valid_copy_of_profiles_still_loads(tmp_path):
    assert len(load_tenant_profiles(_write_profiles(tmp_path, lambda d: None))) == 10


def test_invalid_duplicate_id_rejected(tmp_path):
    path = _write_profiles(tmp_path, lambda d: d["tenants"][1].__setitem__("id", "tenant_0"))
    with pytest.raises(ValueError, match="duplicate"):
        load_tenant_profiles(path)


def test_invalid_id_scheme_rejected(tmp_path):
    path = _write_profiles(tmp_path, lambda d: d["tenants"][9].__setitem__("id", "tenant_12"))
    with pytest.raises(ValueError, match="tenant_0"):
        load_tenant_profiles(path)


def test_invalid_class_rejected(tmp_path):
    path = _write_profiles(tmp_path, lambda d: d["tenants"][0].__setitem__("sensitivity_class", "S9"))
    with pytest.raises(ValueError, match="sensitivity_class"):
        load_tenant_profiles(path)


def test_invalid_service_rejected(tmp_path):
    path = _write_profiles(tmp_path, lambda d: d["tenants"][0].__setitem__("services", ["auth", "telepathy"]))
    with pytest.raises(ValueError, match="unknown service"):
        load_tenant_profiles(path)


@pytest.mark.parametrize("weight", [0, -1.0, "heavy", None])
def test_invalid_weight_rejected(tmp_path, weight):
    path = _write_profiles(tmp_path, lambda d: d["tenants"][0].__setitem__("traffic_weight", weight))
    with pytest.raises(ValueError, match="traffic_weight"):
        load_tenant_profiles(path)


def test_pqc_capable_true_loads_unchanged(tmp_path):
    # `pqc_capable` is reserved (T16): `true` for every tenant loads exactly as before.
    path = _write_profiles(tmp_path, lambda d: None)
    profiles = load_tenant_profiles(path)
    assert len(profiles) == 10
    assert all(p["pqc_capable"] is True for p in profiles)
    assert profiles == load_tenant_profiles(PROFILES)


def test_pqc_capable_false_rejected(tmp_path):
    path = _write_profiles(tmp_path, lambda d: d["tenants"][3].__setitem__("pqc_capable", False))
    with pytest.raises(ValueError, match="pqc_capable: false is not supported yet"):
        load_tenant_profiles(path)


def test_empty_profile_file_rejected(tmp_path):
    path = _write_profiles(tmp_path, lambda d: d.__setitem__("tenants", []))
    with pytest.raises(ValueError):
        load_tenant_profiles(path)


# ---------------------------------------------------------------------------
# 4. from_floor semantics
# ---------------------------------------------------------------------------


class _CheckingPolicy:
    """Wraps a policy; at every decision asserts the env's `hybrid_mandatory`
    (what the harness reads) equals `floor == SERVE_HYBRID`."""

    def __init__(self, inner: Any, env_box: list[Any]) -> None:
        self.inner = inner
        self.env_box = env_box
        self.n_hybrid_floor = 0
        self.n_decisions = 0

    def act(self, state, mask):
        env = self.env_box[0]
        is_hybrid_floor = int(state["policy_floor"]) == int(Action.SERVE_HYBRID)
        assert bool(env._current_request["hybrid_mandatory"]) == is_hybrid_floor
        self.n_hybrid_floor += is_hybrid_floor
        self.n_decisions += 1
        return self.inner.act(state, mask)


@pytest.mark.parametrize("profiles", [False, True])
def test_from_floor_defers_only_hybrid_floor_requests_and_reports_them_mandatory(monkeypatch, profiles):
    extra: dict[str, Any] = {"hybrid_mandatory_mode": "from_floor"}
    if profiles:
        extra["tenant_profiles_path"] = PROFILES
    cfg = _config("S3", **extra)
    if profiles:
        # With named tenants the sessions stay hybrid-keyed and REUSE keeps the mask non-empty, so the
        # published pool never forces a deferral in 250 steps; shrink it so deferrals really happen.
        cfg["pool"] = {**cfg["pool"], "bits_per_hybrid_draw": cfg["pool"]["capacity_bits"] * 0.5, "initial_fill_frac": 0.0}

    deferrals: list[tuple[int, int, bool]] = []  # (independent floor, class, flag on the enqueued request)
    real_enqueue = DeferralQueue.enqueue
    box: list[Any] = []

    def spy(self, request, bits_required, step, pool_fill_at_onset):
        env = box[0]
        threat_forecast = env._forecaster.get_threat_forecast()
        posture = ThreatPosture(int(np.argmax(threat_forecast.posture_probs)))
        floor = env._policy_table.floor(SensitivityClass(request["sensitivity_class"]), posture)
        deferrals.append((int(floor), int(request["sensitivity_class"]), bool(request["hybrid_mandatory"])))
        return real_enqueue(self, request, bits_required, step, pool_fill_at_onset)

    monkeypatch.setattr(DeferralQueue, "enqueue", spy)

    n_hybrid_floor = 0
    for seed in range(900, 908):
        env = SmartKeyNetEnv({**cfg, "scenario": "S3", "seed": seed, "max_steps": STEPS})
        box[:] = [env]
        policy = _CheckingPolicy(AlwaysHybridPolicy(), box)
        state, info = env.reset(seed=seed)
        truncated = False
        while not truncated:
            action = policy.act(state, info["action_mask"])
            state, _, _, truncated, info = env.step(action)
        assert policy.n_decisions == STEPS
        n_hybrid_floor += policy.n_hybrid_floor

    assert n_hybrid_floor > 0  # the per-decision check was exercised on real hybrid-floor requests
    assert len(deferrals) > 0  # deferrals really happened in this setup
    for floor, _cls, flag in deferrals:
        assert floor == int(Action.SERVE_HYBRID)  # nothing with a lower floor was ever deferred
        assert flag is True


def test_from_floor_does_not_mutate_the_stream_object_and_skips_the_coin_flip_prescreen():
    cfg = _config("S3", hybrid_mandatory_mode="from_floor")
    env = SmartKeyNetEnv({**cfg, "scenario": "S3", "seed": SEED, "max_steps": 50})
    env.reset(seed=SEED)
    assert env._hybrid_mandatory_mode == "from_floor"
    # coin-flip flag no longer decides anything: the flag on the request the agent sees is floor-derived
    for _ in range(50):
        assert bool(env._current_request["hybrid_mandatory"]) == (env._current_floor == Action.SERVE_HYBRID)
        env.step(AlwaysHybridPolicy().act({}, env.action_mask()))


def test_from_floor_changes_something_versus_random_in_s3():
    rnd = _drive(_config("S3"), "S3", AlwaysHybridPolicy())
    ff = _drive(_config("S3", hybrid_mandatory_mode="from_floor"), "S3", AlwaysHybridPolicy())
    assert rnd["decisions"] != ff["decisions"]


# ---------------------------------------------------------------------------
# 5. Safety
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scenario", ["S1", "S2", "S3"])
@pytest.mark.parametrize(
    "policy_factory",
    [
        lambda: ReuseFirstPolicy(),
        lambda: AlwaysPQCPolicy(),
        lambda: StaticThresholdPolicy(0.9),
        lambda: AlwaysHybridPolicy(),
        lambda: RandomPolicy(seed=0),
    ],
    ids=["reuse_first", "always_pqc", "threshold_0.9", "always_hybrid", "random"],
)
def test_no_floor_violations_under_profiles_and_from_floor(scenario, policy_factory):
    cfg = _config(scenario, tenant_profiles_path=PROFILES, hybrid_mandatory_mode="from_floor")
    for seed in (900, 901):
        res = run_scenario(policy_factory(), scenario, cfg, seed)
        assert res.floor_violations == 0
