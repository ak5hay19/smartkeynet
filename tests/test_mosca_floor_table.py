"""
tests/test_mosca_floor_table.py

Post-submission fix 1a (2026-12-08): the Mosca-derived floor table. No simulator,
environment or training is involved; these tests only exercise the derivation
function, the generated YAML and the shared validator.
"""
from __future__ import annotations

import copy
import random

import pytest

from env.contracts import Action, SensitivityClass, ThreatPosture
from env.masking import load_floor_table, validate_floor_table
from experiments.derive_mosca_floor_table import (
    DEFAULT_PARAMS,
    boundary_cells,
    derive_floor_table,
    load_params,
    with_overrides,
)

C, P, H = Action.SERVE_CLASSICAL, Action.SERVE_PQC, Action.SERVE_HYBRID
S0, S1, S2, S3 = (SensitivityClass.S0, SensitivityClass.S1, SensitivityClass.S2, SensitivityClass.S3)
CALM, ELEV, HIGH = ThreatPosture.CALM, ThreatPosture.ELEVATED, ThreatPosture.HIGH
TABLE_PATH = "configs/floor_tables/mosca_table.yaml"


@pytest.fixture(scope="module")
def params():
    return load_params(DEFAULT_PARAMS)


def _minimal(x, y, z, h):
    """A params dict with only the numeric values (cites/tags fall back to defaults)."""
    return {
        "x": {sc.name: {"value": x[i]} for i, sc in enumerate(SensitivityClass)},
        "y": {"value": y},
        "z": {p.name: {"value": z[i]} for i, p in enumerate(ThreatPosture)},
        "H": {"value": h},
    }


# 1. generated file == derived table ----------------------------------------
def test_generated_yaml_equals_derived_table(params):
    table, basis = derive_floor_table(params)
    loaded_table, loaded_basis = load_floor_table(TABLE_PATH)
    assert loaded_table == table
    assert loaded_basis == basis
    assert len(table) == 12


def test_parameters_file_values_match_the_task_inputs(params):
    assert params["reference_year"] == 2026
    assert [params["x"][s]["value"] for s in ("S0", "S1", "S2", "S3")] == [0, 6, 8, 50]
    assert params["y"]["value"] == 9
    assert [params["z"][p]["value"] for p in ("CALM", "ELEVATED", "HIGH")] == [15, 10, 5]
    assert params["H"]["value"] == 20
    assert {params["x"]["S0"]["tag"], params["H"]["tag"]} == {"judgment"}
    assert params["x"]["S1"]["tag"] == params["x"]["S2"]["tag"] == "source_proxy"
    for node in (params["x"]["S3"], params["y"], *params["z"].values()):
        assert node["tag"] == "source_and_judgment"


def test_every_cell_is_citation_with_judgment_and_names_its_inputs(params):
    _, basis = derive_floor_table(params)
    for (sc, p), b in basis.items():
        assert b.kind == "citation_with_judgment"
        assert "Input tags:" in b.reasoning
        assert f"z=" in b.reasoning and "H=20" in b.reasoning


# 2. monotonicity property ---------------------------------------------------
def test_random_parameter_sets_always_pass_the_validator():
    rng = random.Random(20261208)
    for _ in range(200):
        x = [rng.uniform(0, 80) for _ in SensitivityClass]
        y = rng.uniform(0, 30)
        z = sorted((rng.uniform(0, 40) for _ in ThreatPosture), reverse=True)
        h = rng.uniform(0.1, 100)
        table, basis = derive_floor_table(_minimal(x, y, z, h))
        validate_floor_table(table, basis)  # must not raise
        for sc in SensitivityClass:
            row = [int(table[(sc, p)]) for p in ThreatPosture]
            assert row == sorted(row)


# 3. input validation --------------------------------------------------------
def test_z_increasing_with_posture_is_rejected(params):
    bad = with_overrides(params, z=(5, 10, 15))
    with pytest.raises(ValueError, match="non-increasing"):
        derive_floor_table(bad)
    with pytest.raises(ValueError):
        derive_floor_table(with_overrides(params, z=(15, 5, 10)))


@pytest.mark.parametrize(
    "override",
    [{"y": -1}, {"H": -1}, {"x_S0": -0.5}, {"x_S3": -3}, {"z": (15, 10, -1)}],
)
def test_negative_values_are_rejected(params, override):
    with pytest.raises(ValueError):
        derive_floor_table(with_overrides(params, **override))


def test_non_numeric_value_is_rejected(params):
    bad = copy.deepcopy(params)
    bad["y"]["value"] = "nine"
    with pytest.raises(ValueError):
        derive_floor_table(bad)


# 4. boundary rule -----------------------------------------------------------
def test_x_plus_y_equal_z_is_classical_strict_inequality():
    table, _ = derive_floor_table(_minimal([6, 6, 6, 6], 9, [15, 15, 15], 100))
    assert all(v is C for v in table.values())
    # one unit more and it flips
    table, _ = derive_floor_table(_minimal([6.5, 6.5, 6.5, 6.5], 9, [15, 15, 15], 100))
    assert all(v is P for v in table.values())


def test_x_equal_H_is_hybrid():
    table, _ = derive_floor_table(_minimal([20, 20, 20, 20], 0, [15, 15, 15], 20))
    assert all(v is H for v in table.values())
    table, _ = derive_floor_table(_minimal([19.9, 19.9, 19.9, 19.9], 0, [15, 15, 15], 20))
    assert all(v is P for v in table.values())


def test_default_boundary_cells_is_only_s1_calm(params):
    b = boundary_cells(params)
    assert len(b) == 1 and b[0].startswith("(S1, CALM)")


# 5. hand-checked cells, computed independently of the function --------------
def test_hand_checked_default_cells(params):
    x = {S0: 0, S1: 6, S2: 8, S3: 50}
    y, h = 9, 20
    z = {CALM: 15, ELEV: 10, HIGH: 5}

    def by_hand(sc, p):
        if x[sc] >= h:
            return H
        return P if x[sc] + y > z[p] else C

    expected = {
        S0: (C, C, P),
        S1: (C, P, P),
        S2: (P, P, P),
        S3: (H, H, H),
    }
    table, _ = derive_floor_table(params)
    for sc, row in expected.items():
        assert tuple(table[(sc, p)] for p in (CALM, ELEV, HIGH)) == row
        assert tuple(by_hand(sc, p) for p in (CALM, ELEV, HIGH)) == row
