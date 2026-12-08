"""Tests for `attack/adaptive_attacks.py` (T14, post-submission): realistic steering attackers against the real LSTM
on real RT-IoT2022 replay rows. They need the real LSTM checkpoint and the RT-IoT2022 CSV + windows (skipped otherwise)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from attack.adaptive_attacks import (
    CONTROLLABLE_FEATURES,
    CONTROLLABLE_IDX,
    FEATURE_CONTROLLABILITY,
    LSTMScorer,
    feature_stats,
    shape_blend,
    shape_cover,
    shape_minchange,
    shape_none,
    shape_pgd,
)
from env.contracts import ForecastObservation
from forecaster.model import LSTMForecastProvider
from forecaster.rt_iot_features import FEATURE_DIM, FEATURE_NAMES
from forecaster.rt_iot_replay import held_out_replay_rows

_ROOT = Path(__file__).resolve().parents[1]
CKPT = _ROOT / "checkpoints" / "lstm_threat_forecaster.pt"
NPZ = _ROOT / "data" / "processed" / "rt_iot2022" / "rt_iot2022_windows.npz"
CSV = _ROOT / "data" / "raw" / "rt_iot2022" / "RT_IOT2022.csv"
pytestmark = pytest.mark.skipif(not (CKPT.exists() and NPZ.exists() and CSV.exists()), reason="real LSTM checkpoint / RT-IoT2022 data not present")

LIMIT = 70  # attack rows shaped sequentially in the tests (kept small: the full sweep shapes 600)


@pytest.fixture(scope="module")
def world():
    rows = held_out_replay_rows()
    feats = np.concatenate([rows.benign_features, rows.attack_features], axis=0)
    n_benign = len(rows.benign_features)
    is_attack = np.arange(len(feats)) >= n_benign
    scorer = LSTMScorer(str(CKPT))
    stats = feature_stats(rows.benign_features, rows.attack_features, scorer)
    return {"rows": rows, "feats": feats, "B": n_benign, "lab": is_attack, "scorer": scorer, "stats": stats}


@pytest.fixture(scope="module")
def minchange_stream(world):
    return shape_minchange(world["feats"], world["lab"], 0.75, world["stats"], world["scorer"], LIMIT)


@pytest.fixture(scope="module")
def pgd_stream(world):
    return shape_pgd(world["feats"], world["lab"], 1.0, world["stats"], world["scorer"], LIMIT)


def _model_hash(scorer: LSTMScorer) -> str:
    h = hashlib.sha256()
    for k, v in sorted(scorer.model.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def _scores(world, stream_features: np.ndarray, first: int, n: int) -> np.ndarray:
    sc = world["scorer"]
    scaled = sc.scale_rows(stream_features[first - 63 : first + n])
    return np.array([sc.score_scaled(scaled[k : k + 64]) for k in range(n)])


# --------------------------------------------------------------------------- feature table


def test_feature_table_covers_all_39_and_has_16_controllable():
    assert set(FEATURE_CONTROLLABILITY) == set(FEATURE_NAMES) and len(FEATURE_NAMES) == FEATURE_DIM == 39
    assert len(CONTROLLABLE_FEATURES) == 16 == len(CONTROLLABLE_IDX)
    assert not any(n.startswith(("proto=", "service=", "bwd_")) for n in CONTROLLABLE_FEATURES)


# --------------------------------------------------------------------------- none / blend identity


def test_none_leaves_stream_and_labels_identical(world):
    s = shape_none(world["feats"], world["lab"])
    assert np.array_equal(s.features, world["feats"]) and np.array_equal(s.is_attack, world["lab"])
    assert s.features is not world["feats"]  # a copy, the input is never modified
    assert not s.linf_std.any()


def test_blend_alpha_zero_is_identity(world):
    s = shape_blend(world["feats"], world["lab"], 0.0, world["stats"])
    assert np.array_equal(s.features, world["feats"])
    assert not s.linf_std.any()


# --------------------------------------------------------------------------- what is touched


@pytest.mark.parametrize("which", ["blend", "minchange", "pgd"])
def test_only_attack_rows_and_only_controllable_features_change(world, which, minchange_stream, pgd_stream):
    s = {"blend": shape_blend(world["feats"], world["lab"], 0.5, world["stats"]), "minchange": minchange_stream, "pgd": pgd_stream}[which]
    diff = s.features != world["feats"]
    assert not diff[~world["lab"]].any()  # benign rows untouched
    other = np.setdiff1d(np.arange(FEATURE_DIM), CONTROLLABLE_IDX)
    assert not diff[:, other].any()  # non-controllable features untouched
    assert diff[world["lab"]].any()  # and the attack actually changed something
    assert np.array_equal(s.is_attack, world["lab"])  # labels unchanged (no cover here)


@pytest.mark.parametrize("which", ["minchange", "pgd"])
def test_shaping_is_causal(world, which):
    """Shaping the first n attack rows gives exactly the same rows as the first n of a longer run: row i never
    depends on rows after it (and, with the memoryless blend, not on any other row at all)."""
    f = shape_minchange if which == "minchange" else shape_pgd
    arg = 0.75 if which == "minchange" else 1.0
    short = f(world["feats"], world["lab"], arg, world["stats"], world["scorer"], 25)
    longer = f(world["feats"], world["lab"], arg, world["stats"], world["scorer"], 45)
    b = world["B"]
    assert np.array_equal(short.features[b : b + 25], longer.features[b : b + 25])
    assert np.array_equal(short.features[b + 25 :], world["feats"][b + 25 :])  # not yet sent: untouched


def test_blend_row_depends_only_on_itself(world):
    s = shape_blend(world["feats"], world["lab"], 0.5, world["stats"])
    sub = shape_blend(world["feats"][: world["B"] + 30], world["lab"][: world["B"] + 30], 0.5, world["stats"])
    assert np.array_equal(s.features[: world["B"] + 30], sub.features)


# --------------------------------------------------------------------------- range


@pytest.mark.parametrize("which", ["blend", "minchange", "pgd", "cover"])
def test_every_shaped_value_stays_in_observed_range(world, which, minchange_stream, pgd_stream):
    st = world["stats"]
    s = {
        "blend": shape_blend(world["feats"], world["lab"], 1.0, st),
        "minchange": minchange_stream,
        "pgd": pgd_stream,
        "cover": shape_cover(world["feats"], world["lab"], 0.5, world["rows"].benign_features, seed=0),
    }[which]
    assert (s.features >= st.lo - 1e-9).all() and (s.features <= st.hi + 1e-9).all()


def test_pgd_respects_linf_budget_and_minchange_alpha_in_unit_interval(world, pgd_stream, minchange_stream):
    b = world["B"]
    assert pgd_stream.linf_std[b : b + LIMIT].max() <= 1.0 + 1e-6
    a = minchange_stream.alpha[b : b + LIMIT]
    assert np.isfinite(a).all() and a.min() >= 0.0 and a.max() <= 1.0


# --------------------------------------------------------------------------- minchange / pgd behaviour


def test_minchange_stays_below_target_whenever_it_did_not_fail(world, minchange_stream):
    b = world["B"]
    sc = _scores(world, minchange_stream.features, b, LIMIT)
    ok = ~minchange_stream.failed[b : b + LIMIT]
    assert ok.any()
    assert (sc[ok] < 0.75 - 0.02 + 1e-6).all()
    # a = 0 where the unshaped row already scores below the target, and the failure flag means a = 1 was not enough
    assert (minchange_stream.alpha[b : b + LIMIT][minchange_stream.failed[b : b + LIMIT]] == 1.0).all()


def test_minchange_uses_no_more_blend_than_needed(world):
    """With an easy target (tau = 0.999) it never edits anything: a = 0 everywhere."""
    s = shape_minchange(world["feats"], world["lab"], 0.999, world["stats"], world["scorer"], 40)
    b = world["B"]
    assert (s.alpha[b : b + 40] == 0.0).all() and np.array_equal(s.features, world["feats"])


def test_pgd_lowers_the_threat_score_of_the_stream(world, pgd_stream):
    b = world["B"]
    base = _scores(world, world["feats"], b, LIMIT)
    got = _scores(world, pgd_stream.features, b, LIMIT)
    assert got.mean() < base.mean()


# --------------------------------------------------------------------------- scoring path = the provider's


def test_scoring_path_equals_provider_threat_score_on_50_random_windows(world):
    rng = np.random.default_rng(14)
    feats, sc = world["feats"], world["scorer"]
    starts = rng.integers(0, len(feats) - 64, size=50)
    for st in starts:
        window = feats[st : st + 64]
        prov = LSTMForecastProvider(str(CKPT))
        for row in window:
            prov.update(
                ForecastObservation(qber=0.02, skr=10.0, pool_fill=0.5, arrivals_per_class=[1, 1, 1, 1], hybrid_serves=0, threat_features=list(row))
            )
        assert abs(prov.get_threat_forecast().threat_score - sc.score_raw(window)) < 1e-6


# --------------------------------------------------------------------------- the model is never changed


def test_lstm_weights_and_checkpoint_unchanged_after_pgd(world):
    sc = world["scorer"]
    before_model, before_file = _model_hash(sc), hashlib.sha256(CKPT.read_bytes()).hexdigest()
    shape_pgd(world["feats"], world["lab"], 2.0, world["stats"], sc, 20)
    assert _model_hash(sc) == before_model
    assert hashlib.sha256(CKPT.read_bytes()).hexdigest() == before_file
    assert all(p.grad is None for p in sc.model.parameters())


# --------------------------------------------------------------------------- cover


def test_cover_keeps_attack_benign_labels_consistent(world):
    rho = 0.5
    s = shape_cover(world["feats"], world["lab"], rho, world["rows"].benign_features, seed=0)
    b = world["B"]
    assert np.array_equal(s.features[:b], world["feats"][:b]) and s.is_attack[:b].sum() == 0  # benign span untouched
    rep = s.replaced
    assert rep[:b].sum() == 0 and abs(rep[b:].mean() - rho) < 0.02
    assert not s.is_attack[rep].any()  # a cover row is labelled benign
    keep = world["lab"] & ~rep
    assert s.is_attack[keep].all() and np.array_equal(s.features[keep], world["feats"][keep])  # remaining attack rows: label and values kept
    benign_set = {r.tobytes() for r in world["rows"].benign_features}
    assert all(r.tobytes() in benign_set for r in s.features[rep][:200])  # cover rows are real held-out benign rows
    again = shape_cover(world["feats"], world["lab"], rho, world["rows"].benign_features, seed=0)
    assert np.array_equal(again.features, s.features)  # fixed seed -> reproducible
