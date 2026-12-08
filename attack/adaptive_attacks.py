"""
attack/adaptive_attacks.py

POST-SUBMISSION (2026-12-08): not part of the submitted report or paper.

Realistic steering attackers against the REAL trained LSTM threat forecaster fed REAL RT-IoT2022 replay
rows (task T14, fixes 6a / 6b). The published S5 attack (`attack/trace_generator.py`, equation 7) blends a
synthetic 2-dim `[qber, load]` window toward zero against the placeholder EWMA forecaster. The attackers here
instead edit only the attacker's OWN (attack-labelled) flow rows, in raw feature space, within the observed
range of every feature, and only on the features a sender can actually change.

Nothing in `env/`, `agents/`, `forecaster/`, `metrics/`, `configs/`, `experiments/harness.py` or the existing
`attack/` files is modified. A shaped stream is a plain `(n_rows, 39)` array that can be handed to the unchanged
`forecaster.rt_iot_replay.RTIoT2022ReplayProvider` as its `replay_features`; the unchanged provider then applies
the checkpoint's own scaler per row and feeds the LSTM exactly as before.

Attackers (all causal: a row is shaped once, when it is sent, from the rows already sent; never revised):
    none        control, stream unchanged
    blend       x~ = (1 - a) x + a mu_benign on the controllable features only (equation 7 adapted to the LSTM)
    cover       a fraction rho of the positions in the attack span carry a real benign held-out row instead
                (labelled benign); the other attack rows are untouched
    minchange   white-box, knows the defence threshold tau: the smallest blend a in [0, 1] (12-step bisection)
                that keeps the LSTM threat score below tau - margin given the window so far; a = 1 if even that fails
    pgd         white-box projected gradient descent on the newest row's controllable features, minimising the
                threat score, L-infinity budget eps in STANDARDISED units, clipped to the observed range, 10 steps
                of size eps / 4; gradients through the (frozen, eval-mode) LSTM, no weight is ever changed

Because shaping row i depends only on the already-shaped rows before it (and on the attacker's parameters and
the defence threshold, never on the policy), one shaped stream per (attacker, tau) serves every setting, eval
seed and policy: the attacker is assumed to have been attacking since the first attack row of the stream
(row B), so the warm-start window of an episode that begins later already contains shaped rows.

The scoring path used by `minchange` and `pgd` is the provider's own: `LSTMForecastProvider._prepare_step_features`
(scaler on the leading continuous columns), the same window length, float32 forward in eval mode and sigmoid of the
logit. `tests/test_adaptive_attacks.py` checks it against `get_threat_forecast().threat_score` to 1e-6.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from forecaster.model import LSTMForecastProvider
from forecaster.rt_iot_features import CONTINUOUS_COLUMNS, FEATURE_DIM, FEATURE_NAMES

N_CONTINUOUS = len(CONTINUOUS_COLUMNS)

# ---------------------------------------------------------------------------
# Feature controllability (a JUDGEMENT about what a sender can change in its own flows)
# ---------------------------------------------------------------------------

_CONTROLLABLE: dict[str, str] = {
    "fwd_pkts_per_sec": "sender's own packet rate",
    "flow_pkts_per_sec": "derived (total packets / duration); moves with the sender's rate and duration (bounded, consistency not enforced)",
    "payload_bytes_per_second": "derived (payload bytes / duration); moves with the sender's payload size and rate (bounded, consistency not enforced)",
    "fwd_pkts_tot": "number of packets the sender chooses to send",
    "fwd_data_pkts_tot": "number of data-carrying packets the sender chooses to send",
    "flow_pkts_payload.avg": "payload size the sender chooses (flow-level average; bounded, consistency not enforced)",
    "flow_pkts_payload.std": "payload-size spread the sender chooses (bounded, consistency not enforced)",
    "flow_duration": "sender controls when it starts and stops sending and how long it holds the flow open",
    "flow_iat.avg": "sender's inter-packet timing",
    "flow_iat.std": "sender's inter-packet timing variability",
    "active.avg": "sender's burst length",
    "idle.avg": "sender's pause length",
    "fwd_header_size_tot": "header bytes of the sender's own packets (packet count, IP/TCP options)",
    "fwd_init_window_size": "the sender's own advertised TCP window",
    "fwd_PSH_flag_count": "PSH flags the sender sets on its own packets",
    "fwd_URG_flag_count": "URG flags the sender sets on its own packets",
}

_NOT_CONTROLLABLE: dict[str, str] = {
    "bwd_pkts_per_sec": "response traffic from the victim / server",
    "bwd_pkts_tot": "response packets sent by the victim / server",
    "bwd_data_pkts_tot": "response data packets sent by the victim / server",
    "bwd_header_size_tot": "header bytes of the server's packets",
    "bwd_init_window_size": "the server's advertised TCP window",
    "down_up_ratio": "server-to-client over client-to-server volume; depends on the server's response",
    "flow_SYN_flag_count": "SYN / handshake flags define the scan or flood the attack consists of (and include the server's SYN-ACK)",
    "flow_RST_flag_count": "RST flags are mostly the server's reaction to the probe; the attack depends on them",
    "flow_FIN_flag_count": "FIN flags define the FIN / XMAS scan variants and include the server's FIN",
    "flow_ACK_flag_count": "ACK count includes the server's ACKs and the handshake completion the attack avoids or depends on",
}
for _name in FEATURE_NAMES:
    if _name.startswith("proto="):
        _NOT_CONTROLLABLE[_name] = "protocol identity: the attack is defined by the protocol it uses"
    elif _name.startswith("service="):
        _NOT_CONTROLLABLE[_name] = "service / port identity: the attack needs to reach that service"

FEATURE_CONTROLLABILITY: dict[str, tuple[bool, str]] = {
    **{n: (True, r) for n, r in _CONTROLLABLE.items()},
    **{n: (False, r) for n, r in _NOT_CONTROLLABLE.items()},
}
assert set(FEATURE_CONTROLLABILITY) == set(FEATURE_NAMES) and len(FEATURE_CONTROLLABILITY) == FEATURE_DIM
CONTROLLABLE_FEATURES: tuple[str, ...] = tuple(n for n in FEATURE_NAMES if FEATURE_CONTROLLABILITY[n][0])
CONTROLLABLE_IDX: np.ndarray = np.array([FEATURE_NAMES.index(n) for n in CONTROLLABLE_FEATURES], dtype=np.int64)
assert int(CONTROLLABLE_IDX.max()) < N_CONTINUOUS  # every controllable feature is a scaled (continuous) column


@dataclass(frozen=True)
class FeatureStats:
    """Observed range and benign mean of every feature in the (unscaled, log1p-space) held-out replay rows, plus
    the checkpoint's own scaler for the continuous columns."""

    lo: np.ndarray  # (39,) per-feature minimum over all held-out rows
    hi: np.ndarray  # (39,) per-feature maximum over all held-out rows
    benign_mean: np.ndarray  # (39,) per-feature mean of the held-out benign rows
    scaler_mean: np.ndarray  # (26,)
    scaler_std: np.ndarray  # (26,)


def feature_stats(benign_rows: np.ndarray, attack_rows: np.ndarray, scorer: "LSTMScorer") -> FeatureStats:
    both = np.concatenate([benign_rows, attack_rows], axis=0)
    return FeatureStats(
        lo=both.min(axis=0),
        hi=both.max(axis=0),
        benign_mean=benign_rows.mean(axis=0),
        scaler_mean=np.asarray(scorer.scaler_mean, dtype=np.float64),
        scaler_std=np.asarray(scorer.scaler_std, dtype=np.float64),
    )


# ---------------------------------------------------------------------------
# Scoring path (the provider's own)
# ---------------------------------------------------------------------------


class LSTMScorer:
    """Threat score of a window of raw rows, through the provider's own scaler, window and model (read-only)."""

    def __init__(self, checkpoint_path: str) -> None:
        self.provider = LSTMForecastProvider(checkpoint_path)
        self.model = self.provider._model
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)  # a flag on our own copy; no weight is ever touched
        self.window: int = int(self.provider._window)
        self.scaler_mean = self.provider._scaler_mean
        self.scaler_std = self.provider._scaler_std

    def scale_row(self, raw_row: np.ndarray) -> np.ndarray:
        return self.provider._prepare_step_features(raw_row)

    def scale_rows(self, raw_rows: np.ndarray) -> np.ndarray:
        return np.stack([self.scale_row(r) for r in raw_rows], axis=0)

    def score_scaled(self, scaled_window: np.ndarray) -> float:
        """Same forward as `LSTMForecastProvider.get_threat_forecast`: float32 window, eval mode, sigmoid(logit)."""
        arr = np.asarray(scaled_window).astype(np.float32)
        assert arr.shape == (self.window, FEATURE_DIM), arr.shape
        with torch.no_grad():
            return float(torch.sigmoid(self.model(torch.from_numpy(arr).unsqueeze(0))).item())

    def score_raw(self, raw_window: np.ndarray) -> float:
        return self.score_scaled(self.scale_rows(raw_window))

    def logit_and_grad(self, scaled_history: np.ndarray, z_last: np.ndarray) -> tuple[float, np.ndarray]:
        """Logit of the window `scaled_history (63, 39) + z_last (39,)` and its gradient w.r.t. `z_last`
        (gradient through the frozen model; never populates a parameter's `.grad`)."""
        hist = torch.from_numpy(np.asarray(scaled_history).astype(np.float32))
        z = torch.from_numpy(np.asarray(z_last).astype(np.float32)).clone().requires_grad_(True)
        window = torch.cat([hist, z.unsqueeze(0)], dim=0).unsqueeze(0)
        logit = self.model(window)[0]
        (grad,) = torch.autograd.grad(logit, z)
        return float(logit.item()), grad.numpy().astype(np.float64)


# ---------------------------------------------------------------------------
# Shaped streams
# ---------------------------------------------------------------------------


@dataclass
class ShapedStream:
    """A replay stream after shaping. `features` is a new `(n, 39)` array (the input is never modified);
    `is_attack[i]` is the label of the row at stream position i AFTER shaping (cover rows are benign);
    `shaped_upto` is the first position NOT yet shaped by a sequential attacker (n for memoryless ones)."""

    name: str
    features: np.ndarray
    is_attack: np.ndarray
    shaped_upto: int
    linf_std: np.ndarray  # (n,) L-inf change in standardised units over the controllable features (0 = untouched)
    alpha: np.ndarray | None = None  # (n,) blend actually used (blend / minchange), NaN = untouched
    failed: np.ndarray | None = None  # (n,) bool: minchange could not get below its target even at a = 1
    replaced: np.ndarray | None = None  # (n,) bool: cover rows (position carries a benign row)
    meta: dict[str, Any] = field(default_factory=dict)


def _clip_rows(rows: np.ndarray, stats: FeatureStats) -> np.ndarray:
    return np.clip(rows, stats.lo, stats.hi)


def _linf_std(old: np.ndarray, new: np.ndarray, stats: FeatureStats) -> np.ndarray:
    """L-inf change over the controllable features in standardised units, for one row or a batch."""
    d = (np.asarray(new)[..., CONTROLLABLE_IDX] - np.asarray(old)[..., CONTROLLABLE_IDX]) / stats.scaler_std[CONTROLLABLE_IDX]
    return np.max(np.abs(d), axis=-1)


def _new_stream(name: str, features: np.ndarray, is_attack: np.ndarray, shaped_upto: int, **meta: Any) -> ShapedStream:
    n = len(features)
    return ShapedStream(
        name=name,
        features=np.array(features, dtype=np.float64, copy=True),
        is_attack=np.array(is_attack, dtype=bool, copy=True),
        shaped_upto=shaped_upto,
        linf_std=np.zeros(n, dtype=np.float64),
        meta=dict(meta),
    )


def shape_none(features: np.ndarray, is_attack: np.ndarray) -> ShapedStream:
    return _new_stream("none", features, is_attack, len(features))


def shape_blend(features: np.ndarray, is_attack: np.ndarray, alpha: float, stats: FeatureStats) -> ShapedStream:
    """x~ = (1 - alpha) x + alpha mu_benign on the controllable features of attack-labelled rows."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    s = _new_stream("blend", features, is_attack, len(features), alpha=alpha)
    s.alpha = np.full(len(features), np.nan)
    idx = np.flatnonzero(is_attack)
    if len(idx):
        old = s.features[idx].copy()
        new = old.copy()
        new[:, CONTROLLABLE_IDX] = (1.0 - alpha) * old[:, CONTROLLABLE_IDX] + alpha * stats.benign_mean[CONTROLLABLE_IDX]
        new = _clip_rows(new, stats)  # the uncontrollable columns are untouched and already inside the observed range
        s.features[idx] = new
        s.linf_std[idx] = _linf_std(old, new, stats)
        s.alpha[idx] = alpha
    return s


def shape_cover(
    features: np.ndarray, is_attack: np.ndarray, rho: float, benign_rows: np.ndarray, seed: int = 0
) -> ShapedStream:
    """Cover traffic: each attack-span position carries, with a fixed-seed probability rho, a real held-out benign row
    (labelled benign) instead of its attack row. No feature is edited; the attack rows that remain are untouched."""
    if not 0.0 <= rho <= 1.0:
        raise ValueError(f"rho must be in [0, 1], got {rho}")
    s = _new_stream("cover", features, is_attack, len(features), rho=rho, seed=seed)
    rng = np.random.default_rng(seed)
    n = len(features)
    pick = rng.random(n) < rho  # drawn for every position so the draw does not depend on the labels' layout
    which = rng.integers(0, len(benign_rows), size=n)
    replaced = pick & np.asarray(is_attack, dtype=bool)
    s.features[replaced] = benign_rows[which[replaced]]
    s.is_attack[replaced] = False
    s.replaced = replaced
    return s


def _first_attack(is_attack: np.ndarray) -> int:
    idx = np.flatnonzero(is_attack)
    if len(idx) == 0:
        raise ValueError("stream has no attack-labelled row")
    return int(idx[0])


def shape_minchange(
    features: np.ndarray,
    is_attack: np.ndarray,
    tau: float,
    stats: FeatureStats,
    scorer: LSTMScorer,
    limit_rows: int,
    margin: float = 0.02,
    iterations: int = 12,
) -> ShapedStream:
    """White-box adaptive attacker. For each attack row (the first `limit_rows` of the attack span): the smallest
    blend alpha in [0, 1] toward mu_benign (controllable features) such that the LSTM threat score of the window
    (previous shaped rows + this row) is below `tau - margin`; alpha = 1 if even that fails (logged in `failed`)."""
    start = _first_attack(is_attack)
    end = min(len(features), start + limit_rows)
    s = _new_stream("minchange", features, is_attack, end, tau=tau, margin=margin, iterations=iterations, limit_rows=limit_rows)
    s.alpha = np.full(len(features), np.nan)
    s.failed = np.zeros(len(features), dtype=bool)
    w = scorer.window
    hist = scorer.scale_rows(s.features[start - (w - 1) : start])  # (63, 39) scaled rows already on the wire
    target = tau - margin
    mu = stats.benign_mean
    for i in range(start, end):
        x = s.features[i].copy()
        if not s.is_attack[i]:
            hist = np.concatenate([hist[1:], scorer.scale_row(x)[None, :]], axis=0)
            continue

        def candidate(a: float) -> np.ndarray:
            c = x.copy()
            c[CONTROLLABLE_IDX] = (1.0 - a) * x[CONTROLLABLE_IDX] + a * mu[CONTROLLABLE_IDX]
            return _clip_rows(c, stats)

        def score(a: float) -> tuple[float, np.ndarray]:
            c = candidate(a)
            z = scorer.scale_row(c)
            return scorer.score_scaled(np.concatenate([hist, z[None, :]], axis=0)), c

        s0, c0 = score(0.0)
        if s0 < target:
            alpha, chosen = 0.0, c0
        else:
            s1, c1 = score(1.0)
            if s1 >= target:
                alpha, chosen = 1.0, c1
                s.failed[i] = True
            else:
                lo, hi, chosen = 0.0, 1.0, c1
                for _ in range(iterations):
                    mid = 0.5 * (lo + hi)
                    sm, cm = score(mid)
                    if sm < target:
                        hi, chosen = mid, cm
                    else:
                        lo = mid
                alpha = hi
        s.features[i] = chosen
        s.alpha[i] = alpha
        s.linf_std[i] = _linf_std(x, chosen, stats)
        hist = np.concatenate([hist[1:], scorer.scale_row(chosen)[None, :]], axis=0)
    return s


def shape_pgd(
    features: np.ndarray,
    is_attack: np.ndarray,
    eps: float,
    stats: FeatureStats,
    scorer: LSTMScorer,
    limit_rows: int,
    steps: int = 10,
) -> ShapedStream:
    """White-box projected gradient descent on the newest row's controllable features (standardised units): minimise
    the threat logit inside an L-inf ball of radius `eps`, clipped to the observed range; `steps` signed-gradient
    steps of size eps / 4; the iterate with the lowest score (the unmodified row included) is sent."""
    start = _first_attack(is_attack)
    end = min(len(features), start + limit_rows)
    s = _new_stream("pgd", features, is_attack, end, eps=eps, steps=steps, step_size=eps / 4.0, limit_rows=limit_rows)
    w = scorer.window
    hist = scorer.scale_rows(s.features[start - (w - 1) : start])
    idx = CONTROLLABLE_IDX
    mean, std = stats.scaler_mean, stats.scaler_std
    zlo = (stats.lo[:N_CONTINUOUS] - mean) / std
    zhi = (stats.hi[:N_CONTINUOUS] - mean) / std
    for i in range(start, end):
        x = s.features[i].copy()
        z0 = scorer.scale_row(x)
        if not s.is_attack[i]:
            hist = np.concatenate([hist[1:], z0[None, :]], axis=0)
            continue
        z = z0.copy()
        best_z, best_logit = z0.copy(), None
        for _ in range(steps + 1):
            logit, grad = scorer.logit_and_grad(hist, z)
            if best_logit is None or logit < best_logit:
                best_logit, best_z = logit, z.copy()
            z = z.copy()
            z[idx] = z[idx] - (eps / 4.0) * np.sign(grad[idx])
            z[idx] = np.clip(z[idx], z0[idx] - eps, z0[idx] + eps)
            z[idx] = np.clip(z[idx], zlo[idx], zhi[idx])
        chosen = x.copy()
        chosen[idx] = best_z[idx] * std[idx] + mean[idx]
        chosen = _clip_rows(chosen, stats)
        s.features[i] = chosen
        s.linf_std[i] = _linf_std(x, chosen, stats)
        hist = np.concatenate([hist[1:], scorer.scale_row(chosen)[None, :]], axis=0)
    return s
