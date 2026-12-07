"""
tests/test_floor_table_config.py

Post-submission fix 1c (2026-12-08): the floor table as an optional,
validated YAML input (`floor_table_path`). The central promise tested
here: with no table configured -- or with `configs/floor_tables/
report_table.yaml`, the generated copy of the submitted table -- behaviour
is identical, step for step, to the built-in `_PLACEHOLDER_FLOOR_TABLE`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from agents.baselines import AlwaysHybridPolicy, AlwaysPQCPolicy
from env.contracts import Action, SensitivityClass, ThreatPosture
from env.environment import SmartKeyNetEnv
from env.masking import (
    _FLOOR_TABLE_CALIBRATION,
    _PLACEHOLDER_FLOOR_TABLE,
    PolicyTable,
    load_floor_table,
    validate_floor_table,
)
from experiments.harness import run_scenario_under_attack
from experiments.train import load_full_config

_REPO_ROOT = Path(__file__).resolve().parent.parent
_REPORT_TABLE_REL = "configs/floor_tables/report_table.yaml"
_REPORT_TABLE = _REPO_ROOT / _REPORT_TABLE_REL

_SCENARIO_CONFIGS = {
    "S1": "configs/default.yaml",
    "S2": "configs/scenarios/s2_hndl.yaml",
    "S3": "configs/scenarios/s3_degradation.yaml",
}

_CELLS = [(sc, p) for sc in SensitivityClass for p in ThreatPosture]


# ---------------------------------------------------------------------------
# 1. The YAML equals the code
# ---------------------------------------------------------------------------


def test_report_table_yaml_equals_builtin_table_and_basis():
    table, basis = load_floor_table(_REPORT_TABLE)
    assert set(table) == set(_PLACEHOLDER_FLOOR_TABLE) and len(table) == 12
    for cell in _CELLS:
        assert table[cell] == _PLACEHOLDER_FLOOR_TABLE[cell], cell
    assert set(basis) == set(_FLOOR_TABLE_CALIBRATION) and len(basis) == 12
    for cell in _CELLS:
        assert basis[cell].kind == _FLOOR_TABLE_CALIBRATION[cell].kind, cell
        assert basis[cell].reasoning == _FLOOR_TABLE_CALIBRATION[cell].reasoning, cell


def test_load_floor_table_resolves_relative_path_against_repo_root(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # a cwd with no configs/ -- must still resolve
    table, _ = load_floor_table(_REPORT_TABLE_REL)
    assert table == _PLACEHOLDER_FLOOR_TABLE


# ---------------------------------------------------------------------------
# 2. PolicyTable equivalence, including the ratchet
# ---------------------------------------------------------------------------


def test_policy_table_default_and_yaml_give_identical_floors_incl_ratchet():
    yaml_table, _ = load_floor_table(_REPORT_TABLE)
    for ratchet in (None, ThreatPosture.ELEVATED, ThreatPosture.HIGH):
        default, from_yaml = PolicyTable(), PolicyTable(yaml_table)
        if ratchet is not None:
            default.ratchet_up(ratchet)
            from_yaml.ratchet_up(ratchet)
        for sc in SensitivityClass:
            for p in ThreatPosture:
                assert default.floor(sc, p) == from_yaml.floor(sc, p), (ratchet, sc, p)


def test_policy_table_default_is_the_builtin_dict():
    assert PolicyTable()._table is _PLACEHOLDER_FLOOR_TABLE


# ---------------------------------------------------------------------------
# 3. Validator
# ---------------------------------------------------------------------------


def _good_table() -> dict:
    return dict(_PLACEHOLDER_FLOOR_TABLE)


def test_validator_accepts_the_builtin_table_and_basis():
    validate_floor_table(_PLACEHOLDER_FLOOR_TABLE, _FLOOR_TABLE_CALIBRATION)


def test_validator_rejects_missing_cell():
    table = _good_table()
    del table[(SensitivityClass.S2, ThreatPosture.ELEVATED)]
    with pytest.raises(ValueError, match="missing"):
        validate_floor_table(table)
    with pytest.raises(ValueError, match="missing"):
        PolicyTable(table)


def test_validator_rejects_extra_cell():
    table = _good_table()
    table[("S4", ThreatPosture.CALM)] = Action.SERVE_PQC
    with pytest.raises(ValueError, match="extra"):
        validate_floor_table(table)


def test_validator_rejects_unknown_tier():
    table = _good_table()
    table[(SensitivityClass.S1, ThreatPosture.HIGH)] = "SERVE_QUANTUM"
    with pytest.raises(ValueError, match="illegal tier"):
        validate_floor_table(table)
    table[(SensitivityClass.S1, ThreatPosture.HIGH)] = Action.REUSE  # a real Action, but not a tier
    with pytest.raises(ValueError, match="illegal tier"):
        validate_floor_table(table)


def test_validator_rejects_non_monotone_row():
    table = _good_table()
    table[(SensitivityClass.S1, ThreatPosture.CALM)] = Action.SERVE_PQC
    table[(SensitivityClass.S1, ThreatPosture.ELEVATED)] = Action.SERVE_CLASSICAL
    table[(SensitivityClass.S1, ThreatPosture.HIGH)] = Action.SERVE_PQC
    with pytest.raises(ValueError, match="non-decreasing"):
        validate_floor_table(table)


def test_validator_rejects_unknown_basis_kind_and_basis_coverage():
    basis = dict(_FLOOR_TABLE_CALIBRATION)
    cell = (SensitivityClass.S0, ThreatPosture.CALM)
    basis[cell] = type(basis[cell])(kind="vibes", reasoning="x")
    with pytest.raises(ValueError, match="unknown kind"):
        validate_floor_table(_PLACEHOLDER_FLOOR_TABLE, basis)
    short = dict(_FLOOR_TABLE_CALIBRATION)
    del short[cell]
    with pytest.raises(ValueError, match="basis is missing"):
        validate_floor_table(_PLACEHOLDER_FLOOR_TABLE, short)


def _write_variant_yaml(tmp_path: Path, mutate) -> Path:
    doc = yaml.safe_load(_REPORT_TABLE.read_text(encoding="utf-8"))
    mutate(doc)
    path = tmp_path / "variant.yaml"
    path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return path


def test_loader_rejects_bad_files(tmp_path):
    def unknown_tier(doc):
        doc["cells"]["S1"]["HIGH"] = "SERVE_QUANTUM"

    def unknown_class(doc):
        doc["cells"]["S9"] = doc["cells"]["S0"]

    def non_monotone(doc):
        doc["cells"]["S3"] = {"CALM": "SERVE_HYBRID", "ELEVATED": "SERVE_PQC", "HIGH": "SERVE_HYBRID"}

    def bad_kind(doc):
        doc["basis"]["S0"]["CALM"]["kind"] = "vibes"

    for mutate in (unknown_tier, unknown_class, non_monotone, bad_kind):
        with pytest.raises(ValueError):
            load_floor_table(_write_variant_yaml(tmp_path, mutate))


# ---------------------------------------------------------------------------
# 4. Environment equivalence, step by step
# ---------------------------------------------------------------------------


def _config(scenario: str, floor_table_path: str | None, max_steps: int = 250) -> dict[str, Any]:
    config = load_full_config(_REPO_ROOT / _SCENARIO_CONFIGS[scenario])
    config["max_steps"] = max_steps
    if floor_table_path is not None:
        config["floor_table_path"] = floor_table_path
    return config


def _run_trace(config: dict[str, Any], policy, seed: int = 900) -> dict[str, Any]:
    """Run one episode on the env directly and log every step's floor,
    mask, chosen action and reward."""
    env = SmartKeyNetEnv(config)
    state, info = env.reset(seed=seed)
    floors, masks, actions, rewards = [], [], [], []
    truncated = False
    while not truncated:
        mask = info["action_mask"]
        floors.append(int(state["policy_floor"]))
        masks.append(tuple(bool(m) for m in np.asarray(mask)))
        action = policy.act(state, mask)
        actions.append(int(action))
        state, reward, terminated, truncated, info = env.step(action)
        rewards.append(float(reward))
    return {
        "floors": floors,
        "masks": masks,
        "actions": actions,
        "rewards": rewards,
        "total_reward": float(sum(rewards)),
        "n": len(rewards),
    }


@pytest.mark.parametrize("scenario", ["S1", "S2", "S3"])
@pytest.mark.parametrize("policy_cls", [AlwaysHybridPolicy, AlwaysPQCPolicy])
def test_environment_identical_with_and_without_report_table(scenario, policy_cls):
    without = _run_trace(_config(scenario, None), policy_cls())
    with_key = _run_trace(_config(scenario, _REPORT_TABLE_REL), policy_cls())
    assert without["n"] >= 250
    assert with_key == without  # every floor, mask, action, reward and the totals


def test_s2_trace_actually_exercises_a_raised_posture():
    """Guard for the S2 case above: the scripted threat must really raise
    the floor at some point, or the equivalence there would be vacuous."""
    trace = _run_trace(_config("S2", None), AlwaysPQCPolicy())
    assert len(set(trace["floors"])) > 1


def test_environment_floor_table_property():
    env_default = SmartKeyNetEnv(_config("S1", None))
    assert env_default.floor_table is _PLACEHOLDER_FLOOR_TABLE
    env_yaml = SmartKeyNetEnv(_config("S1", _REPORT_TABLE_REL))
    assert env_yaml.floor_table == _PLACEHOLDER_FLOOR_TABLE


# ---------------------------------------------------------------------------
# 5. Harness equivalence under attack
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("alpha", [0.0, 0.6])
def test_harness_under_attack_identical_with_and_without_report_table(alpha):
    base = run_scenario_under_attack(
        AlwaysPQCPolicy(), "S2", _config("S2", None, max_steps=150), seed=7, alpha=alpha
    )
    keyed = run_scenario_under_attack(
        AlwaysPQCPolicy(), "S2", _config("S2", _REPORT_TABLE_REL, max_steps=150), seed=7, alpha=alpha
    )
    assert keyed == base  # dataclass equality: every field, incl. per-decision logs


# ---------------------------------------------------------------------------
# 6. Plumbing: a different table really takes effect everywhere
# ---------------------------------------------------------------------------


def _raised_table_file(tmp_path: Path) -> Path:
    """Report table with (S0, ELEVATED) raised to SERVE_PQC -- a single
    cell, still monotone (S0 row becomes CLASSICAL, PQC, PQC). Chosen
    because the EWMA forecaster sits at ELEVATED in the S1 config, so
    S0 requests really do hit this cell in both the env and the harness.
    (S0/CALM cannot be raised alone: S0/ELEVATED is SERVE_CLASSICAL, so
    that row would become non-monotone.)"""

    def mutate(doc):
        doc["name"] = "raised_s0_elevated"
        doc["cells"]["S0"]["ELEVATED"] = "SERVE_PQC"

    return _write_variant_yaml(tmp_path, mutate)


def _only_classical_to_pqc_changes(base_log, raised_log):
    changed = [(b, r) for b, r in zip(base_log, raised_log) if b != r]
    assert len(base_log) == len(raised_log)
    assert changed, "the raised cell was never reached -- test would be vacuous"
    assert all(b == Action.SERVE_CLASSICAL and r == Action.SERVE_PQC for b, r in changed)


def test_raised_table_changes_exactly_that_cell_in_the_environment(tmp_path):
    path = _raised_table_file(tmp_path)
    table, _ = load_floor_table(path)
    changed = {c for c in _CELLS if table[c] != _PLACEHOLDER_FLOOR_TABLE[c]}
    assert changed == {(SensitivityClass.S0, ThreatPosture.ELEVATED)}

    env = SmartKeyNetEnv(_config("S1", str(path)))
    assert env.floor_table[(SensitivityClass.S0, ThreatPosture.ELEVATED)] == Action.SERVE_PQC

    base = _run_trace(_config("S1", None), AlwaysPQCPolicy())
    raised = _run_trace(_config("S1", str(path)), AlwaysPQCPolicy())
    # Only floors that were SERVE_CLASSICAL (the S0 cell) moved, and only to PQC.
    _only_classical_to_pqc_changes(
        [Action(f) for f in base["floors"]], [Action(f) for f in raised["floors"]]
    )
    # A raised floor is enforced by the mask: no SERVE_CLASSICAL where the floor is PQC.
    for floor, mask in zip(raised["floors"], raised["masks"]):
        assert not any(mask[a] for a in range(floor))  # tiers below the floor are masked out


def test_harness_shadow_floor_follows_the_configured_table(tmp_path):
    path = _raised_table_file(tmp_path)
    base = run_scenario_under_attack(
        AlwaysPQCPolicy(), "S1", _config("S1", None), seed=900, alpha=0.0
    )
    raised = run_scenario_under_attack(
        AlwaysPQCPolicy(), "S1", _config("S1", str(path)), seed=900, alpha=0.0
    )
    # The shadow (TRUE-posture) floor log moved exactly where the raised cell is hit ...
    _only_classical_to_pqc_changes(base.true_floor_log, raised.true_floor_log)
    # ... and AlwaysPQCPolicy never serves below any floor in this table.
    assert raised.scenario_result.floor_violations == 0
    assert raised.below_floor_true_count == 0
