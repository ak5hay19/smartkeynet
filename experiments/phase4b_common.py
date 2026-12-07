"""
scratchpad/phase4b_common.py -- NOT COMMITTED (repo scratchpad convention).

Addition E Phase 4b (full experimental campaign under the real
forecaster + recalibrated floor table). Shared helpers used by every
phase4b_*.py script in this directory.

Real-forecaster choice, decided and documented here rather than
silently assumed (investigated first, per this repo's Hard Rule 7
discipline):

- For ordinary training/evaluation (Gate W3 S1/S3, the S3
  masked-vs-soft-reward comparison, S2/S1/S3 retraining, S6): use
  `RTIoT2022ReplayProvider`, fed real held-out RT-IoT2022 rows
  (benign span then attack span concatenated, real chronological CSV
  order preserved -- see `benign_row_range`/`attack_row_range` in
  `forecaster/rt_iot_replay.py`). This is the genuinely
  network-data-driven option Addition E's whole point was to build.

- For the S5 dose-response sweep specifically: `RTIoT2022ReplayProvider`
  is UNUSABLE as the attacked base provider. Verified by reading
  `RTIoT2022ReplayProvider.update()` (forecaster/rt_iot_replay.py):
  it ignores `observation["threat_features"]` entirely and always
  pulls the next row from its own internal replay stream. But
  `attack/attacking_provider.py::AttackingForecastProvider` works
  EXCLUSIVELY by shaping `observation["threat_features"]` before
  forwarding to whatever it wraps -- against a replay provider that
  never reads that field, the attack would have provably zero effect
  at any alpha, which would silently invalidate the whole sweep (not
  because masking held, but because there'd be nothing to attack).
  So S5 instead uses bare `LSTMForecastProvider` (the same real
  trained checkpoint, consuming `observation["threat_features"]` --
  the synthetic 2-dim placeholder zero-padded to 39-dim, exactly as
  Addition E Phase 4a's own live sanity check did) as the
  attackable base/shadow provider. This is a real, load-bearing
  asymmetry in this session's methodology, reported here plainly
  rather than glossed over.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from forecaster.model import LSTMForecastProvider
from forecaster.rt_iot_replay import RTIoT2022ReplayProvider, held_out_replay_rows

LSTM_CHECKPOINT = str(Path(__file__).resolve().parent.parent / "checkpoints" / "lstm_threat_forecaster.pt")

_replay_rows = None


def _get_replay_rows():
    global _replay_rows
    if _replay_rows is None:
        _replay_rows = held_out_replay_rows()
    return _replay_rows


def combined_replay_features() -> np.ndarray:
    """Real held-out benign rows followed by real held-out attack rows,
    concatenated in that order -- the same relative order they occupy
    in the real raw RT-IoT2022 CSV (benign_row_range starts at 9,984,
    attack_row_range starts at 100,960 -- benign genuinely precedes
    attack in the source file). 24,640 real rows total. No shuffling,
    no fabrication -- `RTIoT2022ReplayProvider.update()` wraps via
    modulo once a training run's step count exceeds this length."""
    rows = _get_replay_rows()
    return np.concatenate([rows.benign_features, rows.attack_features], axis=0)


def replay_provider_factory(start_offset_base: int = 0):
    """Returns a `forecast_provider_factory(episode_seed) -> ForecastProvider`
    closure building a fresh `RTIoT2022ReplayProvider` per episode --
    matches this codebase's existing convention that a
    `*_provider_factory` is always a FACTORY, never a shared instance,
    since `ForecastProvider`s carry per-episode buffer state that must
    not leak across episodes/seeds.

    `start_offset_base` lets different training/eval seeds start at a
    different real point in the combined replay stream (mirrors
    `forecaster/replay_campaign.py`'s own `start_offset = seed *
    max_steps` convention) -- still real data, a different real slice.
    """
    features = combined_replay_features()

    def factory(episode_seed: int | None):
        offset = start_offset_base + (episode_seed or 0)
        return RTIoT2022ReplayProvider(LSTM_CHECKPOINT, features, start_offset=offset)

    return factory


def lstm_provider_factory():
    """Zero-arg factory building a fresh, real, trained `LSTMForecastProvider`
    fed by the ordinary `observation["threat_features"]` channel --
    the attackable option for S5, per this module's docstring."""
    return lambda: LSTMForecastProvider(LSTM_CHECKPOINT)
