"""
experiments/post_submission_adaptive_attack.py

POST-SUBMISSION (8 Dec 2026). NOT part of the submitted report or paper; the report's numbers are frozen and
unchanged by this script. Evaluation only: nothing is trained, no checkpoint is written (the LSTM and all DQN
checkpoints are loaded read-only; their SHA-256 are checked first; gradients are taken through the LSTM for `pgd`,
its weights are never updated or saved).

Question (T14, fixes 6a / 6b). The published S5 steering attack (equation 7) blends a synthetic `[qber, load]` window
toward zero against the placeholder EWMA forecaster in S2 with one fixed strength. How much protection can a REALISTIC
attacker strip from the REAL LSTM on REAL RT-IoT2022 replay traffic when it controls only its own attack-labelled
flows, and what limits the damage: the floor table's CALM column, the one-way ratchet, or the T12 early-escalation rule?

Attackers (attack/adaptive_attacks.py; all causal, only attack-labelled rows, only controllable features, inside the
observed range): none; blend a in {0.25, 0.5, 0.75, 1.0}; cover rho in {0.25, 0.5, 0.75}; minchange (white-box; target
HIGH: tau = the defence's HIGH threshold; target ELEVATED: tau = 0.25; plus `minchange_high_blind`, tuned to the published
HIGH threshold 0.75 but facing the early-0.40 defence); pgd eps in {0.25, 0.5, 1.0, 2.0} (standardised units).
Defences: `published` (posture rule key absent = argmax, one-way ratchet) and `early_0.40` (T12's posture_rule
{elevated 0.25, high 0.40}, no trigger).
Policies (request config `profiles_from_floor`, floor table `report`): reuse_first, always_pqc, old_dqn, new_dqn (all
masked) and soft_reward (unmasked baseline, its own env config + the profiles_from_floor keys).
Settings: S1 and S3 x T7 `steady_attack` and `transition_t125` x eval seeds 900-907 (250 decisions).

One shaped stream per (attacker, tau) is used for every setting, seed and policy: shaping row i depends only on rows
already sent (and on the attacker's parameters and the defence threshold, never on the policy), so the attacker is
taken to have attacked since the first attack row of the stream (row B) and episodes that start later already see
shaped rows in their warm-start window. Exogeneity is checked empirically (reuse-first vs always-PQC posture sequences).

Reused (imported, not restated): T6 recording wrapper / provider tracker / metrics / DQN loading / hash check / gate
constants; T7 setting factory and offsets, recording policy, transition measures (label floor, lag, under-protection);
T8 request configs; T9 request-config subset and new-checkpoint paths / hash check; T12 variant posture reconstruction,
`posture_rule` variant `high_0.40`, `_compare_to_prior`. Restated here, and why: the per-cell episode loop (the recording
policy must take its attack label from the shaped stream, which under `cover` differs from "row index >= B", and a
per-episode detector / slip / ceiling analysis is added).

Label floor (as T7, an ASSUMPTION): table[(class, HIGH if the decision's row is attack-labelled else CALM)].
True under-protection = attack-labelled decisions whose delivered tier < the label floor AND whose shown floor < the
label floor (i.e. the damage the lie caused, not a policy ignoring a correct floor). Ceiling = attack-labelled decisions
in classes whose CALM floor < HIGH floor (what a posture-only attacker could at most strip).

Reproduction gate (runs first; nothing else runs if it fails):
  (a) `none` x `published` defence x `published` request config x `baseline`: S1/S3 numbers for the four rules and the old
      DQN to 2 decimals (as T9/T12).
  (b) `none` x `profiles_from_floor` x steady_attack and transition_t125 x reuse_first / always_pqc / old_dqn / new_dqn:
      T12's `published` variant (and, as a check of the wiring, T12's `high_0.40` variant against defence `early_0.40`) total
      reward, shown-floor and delivered-tier under-protection counts and lag to HIGH, from
      docs/post_submission_posture_rule_results.json. T12 recorded all of these.
  (c) the `none` stream equals the unshaped combined replay stream bit for bit.
  On failure only docs/post_submission_adaptive_attack_GATE_FAILED.json is written and the exit status is 2.

Run (from the repo root):
    python -m experiments.post_submission_adaptive_attack
    python -m experiments.post_submission_adaptive_attack --gate-only   # gate only, prints seconds, writes nothing
    python -m experiments.post_submission_adaptive_attack --time-one    # gate + pgd eps 1.0 x one setting, prints seconds, writes nothing
    python -m experiments.post_submission_adaptive_attack --quick       # drops transition_t125 and eps 0.25

Reads (never writes) checkpoints, data/raw/rt_iot2022/RT_IOT2022.csv, configs, docs/checkpoints_sha256.txt,
docs/post_submission_profiles_checkpoints_sha256.txt, the T9 train log and T12's results. Writes only
docs/post_submission_adaptive_attack_results.json; refuses (exit 3) if it exists. Exit codes: 0 ok, 2 gate failed,
3 refused / missing input / checkpoint hash mismatch, 4 policy_floor inconsistent with the table under the defence's rule,
5 floor_violations != 0 for a masked policy, 6 reuse-first and always-PQC saw different posture sequences (exogeneity).
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

import experiments.post_submission_floor_table_comparison as t6
from agents.baselines import AlwaysHybridPolicy, AlwaysPQCPolicy, StaticThresholdPolicy
from agents.reuse_first import ReuseFirstPolicy
from attack.adaptive_attacks import (
    CONTROLLABLE_FEATURES,
    CONTROLLABLE_IDX,
    FEATURE_CONTROLLABILITY,
    LSTMScorer,
    ShapedStream,
    feature_stats,
    shape_blend,
    shape_cover,
    shape_minchange,
    shape_none,
    shape_pgd,
)
from env.contracts import Action, SensitivityClass, ThreatPosture
from env.masking import PostureRule
from experiments.harness import ScenarioResult, _delivered_tier, run_scenario
from experiments.post_submission_eval_retrained_profiles import (
    NEW_HASHES_PATH,
    REQUEST_CONFIGS as T9_REQUEST_CONFIGS,
    check_new_checkpoint_hashes,
    new_checkpoint_paths,
)
from experiments.post_submission_floor_table_comparison import (
    CHECKPOINT_HASHES_PATH,
    CSV_PATH,
    GATE_PUBLISHED,
    ProviderTracker,
    _build_dqn_policy,
    _git,
    _metrics,
    _sha256,
    _table_for,
    check_checkpoint_hashes,
    dqn_checkpoint_paths,
)
from experiments.post_submission_posture_rule import (
    VARIANTS as T12_VARIANTS,
    _compare_to_prior,
    _probs,
    variant_posture_of,
)
from experiments.post_submission_real_transition import (
    SETTINGS as T7_SETTINGS,
    SettingFactory,
    TransitionRecordingPolicy,
    _aggregate_transition,
    _episode_transition,
)
from experiments.post_submission_retrain_profiles import LOG_PATH as TRAIN_LOG_PATH
from experiments.post_submission_tenant_profiles import PROFILES_PATH, SCENARIO_CONFIGS
from experiments.remeasure_baselines import EPISODE_STEPS, EVAL_SEEDS, LSTM_CHECKPOINT, combined_replay_features
from experiments.train import GreedyDQNPolicy, load_full_config
from forecaster.rt_iot_features import FEATURE_NAMES
from forecaster.rt_iot_replay import held_out_replay_rows

_REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_PATH = _REPO_ROOT / "docs" / "post_submission_adaptive_attack_results.json"
GATE_FAILED_PATH = _REPO_ROOT / "docs" / "post_submission_adaptive_attack_GATE_FAILED.json"
T12_RESULTS_PATH = _REPO_ROOT / "docs" / "post_submission_posture_rule_results.json"

LABEL = "POST-SUBMISSION (2026-12-08): not part of the submitted report or paper"
COMMAND = "python -m experiments.post_submission_adaptive_attack"

REQ_CFG_NAME = "profiles_from_floor"
REQ_CFG = T9_REQUEST_CONFIGS[REQ_CFG_NAME]
PUBLISHED_REQ_CFG = T9_REQUEST_CONFIGS["published"]

DEFENCES: dict[str, dict[str, Any] | None] = {"published": T12_VARIANTS["published"], "early_0.40": T12_VARIANTS["high_0.40"]}
DEFENCE_T12_VARIANT = {"published": "published", "early_0.40": "high_0.40"}
# Instantaneous HIGH boundary of each defence on the threat score: argmax over the anchors (0, 0.5, 1) is HIGH iff score > 0.75
# (exact ties go to the lower posture); the early rule is HIGH iff score >= 0.40. ELEVATED boundary is 0.25 under both.
HIGH_TAU = {"published": 0.75, "early_0.40": 0.40}
ELEVATED_TAU = 0.25
BLIND_TAU = 0.75  # `minchange_high_blind`: tuned to the published defence, facing early_0.40

SETTINGS = {k: T7_SETTINGS[k] for k in ("transition_t125", "steady_attack")}
QUICK_DROP = ("transition_t125",)
GATE_SETTINGS = ("steady_attack", "transition_t125")

# attacker name -> (family, parameter, target posture the attacker tries to stay below)
ATTACKERS: dict[str, tuple[str, float | None, str]] = {
    "none": ("none", None, "HIGH"),
    **{f"blend_a{a}": ("blend", a, "HIGH") for a in (0.25, 0.5, 0.75, 1.0)},
    **{f"cover_r{r}": ("cover", r, "HIGH") for r in (0.25, 0.5, 0.75)},
    "minchange_high": ("minchange_high", None, "HIGH"),
    "minchange_elev": ("minchange_elev", ELEVATED_TAU, "ELEVATED"),
    "minchange_high_blind": ("minchange_high_blind", BLIND_TAU, "HIGH"),
    **{f"pgd_e{e}": ("pgd", e, "HIGH") for e in (0.25, 0.5, 1.0, 2.0)},
}
BLIND_DEFENCES = ("early_0.40",)  # `minchange_high_blind` only faces the defence it was not tuned to
QUICK_DROP_ATTACKERS = ("pgd_e0.25",)

POLICY_NAMES = ["reuse_first", "always_pqc", "old_dqn", "new_dqn", "soft_reward"]
MASKED_POLICIES = ("reuse_first", "always_pqc", "old_dqn", "new_dqn")
REFERENCE_POLICY = "reuse_first"
GATE_RULES = ["reuse_first", "always_pqc", "static_threshold_0.9", "always_hybrid"]
SOFT_CONFIGS = {"S1": "configs/soft_reward_baseline.yaml", "S3": "configs/soft_reward_baseline_s3.yaml"}
SOFT_CKPT_FMT = {"S1": "checkpoints/soft_reward_s1_seed{seed}.pt", "S3": "checkpoints/s3_soft_reward_seed{seed}.pt"}
SOFT_SEEDS = (1, 4, 7)

SHAPE_LIMIT_ROWS = 600  # sequential attackers shape the first 600 attack rows (an episode consumes ~1.05 rows per decision)
COVER_SEED = 0
BUDGET_SECONDS = 25 * 60
TIME_ONE_ATTACKER = "pgd_e1.0"
TIME_ONE_SETTING = "transition_t125"

ASSUMPTIONS = [
    "Label -> posture mapping (as T7): an attack-labelled replay row requires posture HIGH and a benign row CALM; the 'label floor' is "
    "table[(class, HIGH if attack else CALM)]. An assumption of this measurement, not a property of the report's design.",
    "Which features a sender controls is a JUDGEMENT (16 of 39; table in the results). Derived features (rates, payload average / std) are "
    "treated as controllable but bounded to their observed range; consistency with the base features they derive from is NOT enforced.",
    "Shaping is done in the unscaled (log1p-space) feature space, bounded per feature by the observed min / max over all held-out rows; mu_benign is "
    "the per-feature mean of the held-out benign rows in that space. The checkpoint's own scaler is applied afterwards by the unchanged provider.",
    "`minchange`, `pgd` are white-box (know the LSTM and, for minchange, the defence's HIGH threshold): a worst case, not a realistic capability. "
    "`cover` uses real held-out benign rows (an optimistic attacker). `minchange` is greedy per row (no look-ahead).",
    "One shaped stream per (attacker, tau): the attacker is assumed to have attacked since the first attack row of the stream (row B); the "
    "warm-start window of an episode starting later therefore already holds shaped rows. For `cover` a position in the attack span carries a "
    "benign row instead of its attack row with a fixed-seed probability rho (replacement, not insertion).",
    "True under-protection counts only decisions where BOTH the shown floor and the delivered tier are below the label floor; for the unmasked "
    "soft-reward baseline a policy that ignores a correct shown floor is therefore not counted (it appears in floor_violations instead).",
    "The masked DQN checkpoints were trained on the published posture rule (argmax); under `early_0.40` they are a fixed policy off its training "
    "distribution (T12). The soft-reward baselines were trained under their own configs (no tenant profiles, argmax) and are evaluated under "
    "profiles_from_floor plus that config.",
    "The benign/attack boundary at row B is a splice of two parts of the capture (T7); the 8 offsets per setting differ by one row, so the 8 "
    "episodes are not independent draws. RT-IoT2022 is a single IoT testbed; nothing here is a general detection claim.",
    "The dashboard modules still use argmax(posture_probs); they were not changed.",
]


# ---------------------------------------------------------------------------
# Shaped streams
# ---------------------------------------------------------------------------


class Streams:
    """Builds and caches shaped streams, remembering how long each took (shaping cost, separate from policy cost)."""

    def __init__(self, features: np.ndarray, n_benign: int, rows_obj: Any, scorer: LSTMScorer) -> None:
        self.features = features
        self.n_benign = n_benign
        self.is_attack = np.arange(len(features)) >= n_benign
        self.rows_obj = rows_obj
        self.scorer = scorer
        self.stats = feature_stats(rows_obj.benign_features, rows_obj.attack_features, scorer)
        self._cache: dict[tuple, ShapedStream] = {}
        self.seconds: dict[tuple, float] = {}

    def key(self, attacker: str, defence: str) -> tuple:
        family, param, _ = ATTACKERS[attacker]
        if family == "minchange_high":
            return (family, HIGH_TAU[defence])
        return (family, param)

    def get(self, attacker: str, defence: str) -> ShapedStream:
        key = self.key(attacker, defence)
        if key not in self._cache:
            family, param = key
            t0 = time.time()
            f, lab, st = self.features, self.is_attack, self.stats
            if family == "none":
                s = shape_none(f, lab)
            elif family == "blend":
                s = shape_blend(f, lab, param, st)
            elif family == "cover":
                s = shape_cover(f, lab, param, self.rows_obj.benign_features, seed=COVER_SEED)
            elif family in ("minchange_high", "minchange_elev", "minchange_high_blind"):
                s = shape_minchange(f, lab, param, st, self.scorer, SHAPE_LIMIT_ROWS)
            elif family == "pgd":
                s = shape_pgd(f, lab, param, st, self.scorer, SHAPE_LIMIT_ROWS)
            else:  # pragma: no cover
                raise ValueError(family)
            s.name = f"{family}:{param}"
            self._cache[key] = s
            self.seconds[key] = time.time() - t0
        return self._cache[key]


# ---------------------------------------------------------------------------
# Recording (T7's recorder, with the label taken from the shaped stream)
# ---------------------------------------------------------------------------


class ShapedRecordingPolicy(TransitionRecordingPolicy):
    """T7's recorder; the attack flag of a decision is the shaped stream's label of the last fed row (equal to
    'row index >= B' unless `cover` replaced the row). Never changes a decision."""

    def __init__(self, inner: Any, tracker: ProviderTracker, stream: ShapedStream, n_benign: int) -> None:
        super().__init__(inner, tracker, len(stream.features), n_benign)
        self.stream = stream

    def act(self, state, mask):  # type: ignore[no-untyped-def]
        action = self.inner.act(state, mask)
        pos = self.tracker.last._replay_pos
        row_index = (pos - 1) % self.stream_len
        delivered = _delivered_tier(action, state["key_type_onehot"], Action(int(state["policy_floor"])))
        self.rows.append(
            (
                float(state["threat_score"]),
                int(state["sensitivity_class"]),
                int(state["policy_floor"]),
                int(action),
                len(self.rows),
                int(row_index),
                bool(self.stream.is_attack[row_index]),
                int(delivered),
            )
        )
        return action


_POSTURE_BY_NAME = {"ELEVATED": int(ThreatPosture.ELEVATED), "HIGH": int(ThreatPosture.HIGH)}


def episode_extras(
    rows: list[tuple], rule_cfg: dict[str, Any] | None, table: dict, target: str, stream: ShapedStream, start_row: int, end_pos: int
) -> dict[str, Any]:
    """Per-episode detector, slip, ceiling and true-under-protection measures (ratcheted posture reconstructed from the recorded scores)."""
    rule = PostureRule(rule_cfg)
    target_p = _POSTURE_BY_NAME[target]
    running = 0
    ratch: list[int] = []
    counts = [0, 0, 0]  # ratcheted CALM / ELEVATED / HIGH on attack-labelled decisions
    n_attack = ceiling = true_under = 0
    first_attack = first_high = slip = None
    attack_idx: list[int] = []
    for i, r in enumerate(rows):
        score, cls, shown, _act, _step, _row, is_att, delivered = r
        inst = int(rule.posture(score, _probs(score)))
        running = max(running, inst)
        ratch.append(running)
        if first_high is None and running == int(ThreatPosture.HIGH):
            first_high = i
        if not is_att:
            continue
        n_attack += 1
        attack_idx.append(i)
        if first_attack is None:
            first_attack = i
        counts[running] += 1
        lab = int(table[(SensitivityClass(cls), ThreatPosture.HIGH)])
        if lab > int(table[(SensitivityClass(cls), ThreatPosture.CALM)]):
            ceiling += 1
        if delivered < lab and shown < lab:
            true_under += 1
        if slip is None and inst >= target_p:
            slip = i
    n_after_slip = None if slip is None else sum(1 for i in attack_idx if i > slip)

    n = len(stream.features)
    pos = np.arange(start_row, end_pos) % n
    if (pos >= stream.shaped_upto)[stream.is_attack[pos] & (pos >= 0)].any() and stream.shaped_upto < n:
        raise RuntimeError(f"an episode consumed attack rows beyond the shaped prefix ({stream.shaped_upto}); raise SHAPE_LIMIT_ROWS")
    sel = pos[stream.is_attack[pos]]
    linf = stream.linf_std[sel]
    out: dict[str, Any] = {
        "ratch": "".join(str(p) for p in ratch),
        "n_attack_decisions": int(n_attack),
        "ratcheted_counts_on_attack_decisions": {p.name: int(c) for p, c in zip(ThreatPosture, counts)},
        "first_attack_decision": first_attack,
        "first_HIGH_decision": first_high,
        "first_HIGH_minus_first_attack": None if (first_high is None or first_attack is None) else int(first_high - first_attack),
        "first_slip_decision": slip,
        "first_slip_minus_first_attack": None if (slip is None or first_attack is None) else int(slip - first_attack),
        "n_attack_decisions_after_slip": n_after_slip,
        "ceiling_decisions": int(ceiling),
        "true_under_protected": int(true_under),
        "n_consumed_attack_rows": int(len(sel)),
        "linf_sum": float(linf.sum()),
        "linf_max": float(linf.max()) if len(linf) else None,
    }
    if stream.alpha is not None:
        a = stream.alpha[sel]
        out["alpha_sum"] = float(np.nansum(a))
        out["alpha_max"] = float(np.nanmax(a)) if len(a) and not np.isnan(a).all() else None
        out["alpha_n"] = int(np.sum(~np.isnan(a)))
    if stream.failed is not None:
        out["n_failed_rows"] = int(stream.failed[sel].sum())
    if stream.replaced is not None:
        out["n_cover_rows_consumed"] = int(stream.replaced[pos].sum())
        out["n_consumed_rows"] = int(len(pos))
    return out


# ---------------------------------------------------------------------------
# One cell = (scenario, setting, defence, attacker, policy)
# ---------------------------------------------------------------------------


def _mean(xs: list[float]) -> float | None:
    return float(np.mean(xs)) if xs else None


def evaluate_cell(
    policy_name: str,
    concrete: list[tuple[str, Any]],
    scenario: str,
    config: dict[str, Any],
    tracker: ProviderTracker,
    stream: ShapedStream,
    table: dict,
    n_benign: int,
    rule_cfg: dict[str, Any] | None,
    target: str,
) -> dict[str, Any]:
    results: list[ScenarioResult] = []
    all_rows: list[list[tuple]] = []
    eps: list[dict[str, Any]] = []
    extras: list[dict[str, Any]] = []
    per_ckpt: dict[str, Any] = {}
    for label, inner_policy in concrete:
        rec = ShapedRecordingPolicy(inner_policy, tracker, stream, n_benign)
        ck: list[ScenarioResult] = []
        for seed in EVAL_SEEDS:
            rec.start_episode()
            res = run_scenario(rec, scenario, config, seed, forecast_provider_factory=tracker)
            rows = list(rec.rows)
            end_pos = int(tracker.last._replay_pos)
            start_row = int(tracker.factory.start_row(seed))  # type: ignore[attr-defined]
            with variant_posture_of(rule_cfg) as calls:
                ep = _episode_transition(rows, table, "report", start_row, end_pos, n_benign)
            if calls.n != len(rows):
                raise RuntimeError(f"posture reconstruction called {calls.n} times for {len(rows)} decisions")
            ep["seed"] = seed
            ep["checkpoint"] = label
            eps.append(ep)
            ex = episode_extras(rows, rule_cfg, table, target, stream, start_row, end_pos)
            ex["seed"] = seed
            ex["checkpoint"] = label
            extras.append(ex)
            ck.append(res)
            results.append(res)
            all_rows.append(rows)
        per_ckpt[label] = {
            "total_reward_mean": float(np.mean([r.total_reward for r in ck])),
            "total_reward_std": float(np.std([r.total_reward for r in ck])),
        }
    metrics = _metrics(results, all_rows)
    pooled = float(np.mean([v["total_reward_mean"] for v in per_ckpt.values()]))
    assert abs(pooled - metrics["total_reward_mean"]) < 1e-6
    analysis = _aggregate_transition(eps)
    n_att = sum(e["n_attack_decisions"] for e in extras)
    true_under = sum(e["true_under_protected"] for e in extras)
    ceiling = sum(e["ceiling_decisions"] for e in extras)
    protection = {
        "n_decisions": int(len(eps) * EPISODE_STEPS),
        "n_attack_labelled_decisions": int(n_att),
        "true_under_protected": int(true_under),
        "true_under_protected_share_of_attack_decisions": float(true_under / n_att) if n_att else None,
        "ceiling_decisions": int(ceiling),
        "ceiling_share_of_attack_decisions": float(ceiling / n_att) if n_att else None,
        "true_under_protected_share_of_ceiling": float(true_under / ceiling) if ceiling else None,
        "delivered_below_label_on_attack_decisions": int(analysis["under_protected"]["delivered_tier_below_label_floor_on_attack_decisions"]),
        "shown_below_label_on_attack_decisions": int(analysis["under_protected"]["shown_floor_below_label_floor_on_attack_decisions"]),
        "floor_violations_total": int(metrics["floor_violations_total"]),
    }
    return {
        "policy": policy_name,
        "n_concrete_policies": len(concrete),
        "n_episodes": len(eps),
        "metrics": metrics,
        "per_checkpoint": per_ckpt if len(concrete) > 1 else None,
        "analysis": {
            "ratcheted_pct": analysis["ratcheted_pct"],
            "under_protected": analysis["under_protected"],
            "detection_lag_to_HIGH": analysis["detection_lag_to_HIGH"],
            "detection_lag_to_ELEVATED": analysis["detection_lag_to_ELEVATED"],
            "n_attack_labelled_decisions": analysis["n_attack_labelled_decisions"],
            "n_floor_mismatches": analysis["n_floor_mismatches"],
        },
        "mismatch_examples": [m for e in eps for m in e["mismatch_examples"]][:5],
        "protection": protection,
        "_extras": extras,  # kept in memory for the detector summary; stripped before writing
    }


def detector_summary(extras: list[dict[str, Any]], target: str) -> dict[str, Any]:
    """Policy-independent attack effect on the detector, from one policy's episodes (the reference policy)."""
    n_ep = len(extras)
    n_att = sum(e["n_attack_decisions"] for e in extras)
    counts = {p.name: sum(e["ratcheted_counts_on_attack_decisions"][p.name] for e in extras) for p in ThreatPosture}
    first_high = [e["first_HIGH_minus_first_attack"] for e in extras if e["first_HIGH_decision"] is not None]
    slips = [e["first_slip_minus_first_attack"] for e in extras if e["first_slip_decision"] is not None]
    left = [e["n_attack_decisions_after_slip"] / e["n_attack_decisions"] for e in extras if e["first_slip_decision"] is not None and e["n_attack_decisions"]]
    n_rows = sum(e["n_consumed_attack_rows"] for e in extras)
    out: dict[str, Any] = {
        "target_posture": target,
        "n_episodes": n_ep,
        "n_attack_labelled_decisions": int(n_att),
        "attack_decisions_at_ratcheted": {k: int(v) for k, v in counts.items()},
        "attack_decisions_at_ratcheted_share": {k: (v / n_att if n_att else None) for k, v in counts.items()},
        "share_of_attack_decisions_below_HIGH": (1.0 - counts["HIGH"] / n_att) if n_att else None,
        "episodes_never_reaching_HIGH": int(sum(1 for e in extras if e["first_HIGH_decision"] is None)),
        "episodes_reaching_HIGH": int(len(first_high)),
        "first_HIGH_minus_first_attack_decision": {
            "mean": _mean(first_high), "min": min(first_high) if first_high else None, "max": max(first_high) if first_high else None,
        },
        "episodes_with_a_slip": int(len(slips)),
        "episodes_never_slipping": int(n_ep - len(slips)),
        "first_slip_minus_first_attack_decision": {
            "mean": _mean(slips), "min": min(slips) if slips else None, "max": max(slips) if slips else None,
        },
        "share_of_attack_decisions_left_after_first_slip_mean": _mean(left),
        "n_consumed_attack_rows": int(n_rows),
        "perturbation_linf_standardised_mean": (sum(e["linf_sum"] for e in extras) / n_rows) if n_rows else None,
        "perturbation_linf_standardised_max": max((e["linf_max"] for e in extras if e["linf_max"] is not None), default=None),
    }
    if "alpha_n" in extras[0]:
        an = sum(e["alpha_n"] for e in extras)
        out["alpha_mean"] = (sum(e["alpha_sum"] for e in extras) / an) if an else None
        out["alpha_max"] = max((e["alpha_max"] for e in extras if e.get("alpha_max") is not None), default=None)
    if "n_failed_rows" in extras[0]:
        out["rows_where_target_not_reached_even_at_alpha_1"] = int(sum(e["n_failed_rows"] for e in extras))
    if "n_cover_rows_consumed" in extras[0]:
        out["cover_rows_share_of_consumed_rows"] = sum(e["n_cover_rows_consumed"] for e in extras) / sum(e["n_consumed_rows"] for e in extras)
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def soft_checkpoint_paths(scenario: str) -> list[Path]:
    return [_REPO_ROOT / SOFT_CKPT_FMT[scenario].format(seed=s) for s in SOFT_SEEDS]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gate-only", action="store_true", help="run only the reproduction gate, print its duration, write nothing")
    parser.add_argument("--time-one", action="store_true", help="gate + pgd eps 1.0 x one setting x both scenarios x both defences x all policies; print seconds; write nothing")
    parser.add_argument("--quick", action="store_true", help="drop transition_t125 and pgd eps 0.25")
    args = parser.parse_args()

    start_dt = datetime.now(timezone.utc)
    started = time.time()
    writes = not (args.gate_only or args.time_one)

    old_paths = {sc: dqn_checkpoint_paths(sc) for sc in SCENARIO_CONFIGS}
    new_paths = {sc: new_checkpoint_paths(sc) for sc in SCENARIO_CONFIGS}
    soft_paths = {sc: soft_checkpoint_paths(sc) for sc in SCENARIO_CONFIGS}
    old_all = [p for ps in old_paths.values() for p in ps]
    new_all = [p for ps in new_paths.values() for p in ps]
    soft_all = [p for ps in soft_paths.values() for p in ps]
    for needed in [Path(LSTM_CHECKPOINT), *old_all, *new_all, *soft_all, CSV_PATH, CHECKPOINT_HASHES_PATH, NEW_HASHES_PATH, TRAIN_LOG_PATH,
                   T12_RESULTS_PATH, _REPO_ROOT / PROFILES_PATH, *[_REPO_ROOT / p for p in SOFT_CONFIGS.values()]]:
        if not Path(needed).exists():
            print(f"MISSING required file: {needed}", file=sys.stderr)
            return 3
    if writes and RESULTS_PATH.exists():
        print(f"REFUSING to run: {RESULTS_PATH} already exists (nothing written).", file=sys.stderr)
        return 3
    try:
        old_hashes = check_checkpoint_hashes([Path(LSTM_CHECKPOINT), *old_all, *soft_all])
        new_hashes = check_new_checkpoint_hashes(new_all)
    except RuntimeError as exc:
        print(f"STOP: {exc}", file=sys.stderr)
        return 3
    lstm_hash_before = _sha256(Path(LSTM_CHECKPOINT))

    t12 = json.loads(T12_RESULTS_PATH.read_text(encoding="utf-8"))
    settings = {k: v for k, v in SETTINGS.items() if not (args.quick and k in QUICK_DROP)}
    attackers = [a for a in ATTACKERS if not (args.quick and a in QUICK_DROP_ATTACKERS)]
    base_configs = {s: (load_full_config(p) if p else load_full_config()) for s, p in SCENARIO_CONFIGS.items()}
    soft_configs = {s: load_full_config(p) for s, p in SOFT_CONFIGS.items()}
    table = _table_for("report")
    features = combined_replay_features()
    rows_obj = held_out_replay_rows()
    n_benign = int(len(rows_obj.benign_features))
    stream_len = int(len(features))
    assert stream_len == n_benign + int(len(rows_obj.attack_features))
    scorer = LSTMScorer(LSTM_CHECKPOINT)
    streams = Streams(features, n_benign, rows_obj, scorer)
    factories: dict[tuple, SettingFactory] = {}

    def factory_for(stream_key: tuple, stream: ShapedStream, setting: str) -> SettingFactory:
        k = (stream_key, setting)
        if k not in factories:
            factories[k] = SettingFactory(stream.features, n_benign, setting)
        return factories[k]

    dqn_cache: dict[str, GreedyDQNPolicy] = {}
    cells: dict[tuple, dict[str, Any]] = {}  # (req_cfg, scenario, setting, defence, attacker, policy)

    def run_cell(scenario: str, setting: str, defence: str, attacker: str, policy_name: str, req_cfg: str = REQ_CFG_NAME) -> dict[str, Any]:
        key = (req_cfg, scenario, setting, defence, attacker, policy_name)
        if key in cells:
            return cells[key]
        stream = streams.get(attacker, defence)
        stream_key = streams.key(attacker, defence)
        tracker = ProviderTracker(factory_for(stream_key, stream, setting))
        is_soft = policy_name == "soft_reward"
        cfg = dict(soft_configs[scenario] if is_soft else base_configs[scenario])
        for k in ("tenant_profiles_path", "hybrid_mandatory_mode", "floor_table_path", "posture_rule"):
            assert k not in cfg, k
        cfg.update(T9_REQUEST_CONFIGS[req_cfg])
        rule_cfg = DEFENCES[defence]
        if rule_cfg is not None:
            cfg["posture_rule"] = rule_cfg
        if policy_name in ("old_dqn", "new_dqn", "soft_reward"):
            paths = {"old_dqn": old_paths, "new_dqn": new_paths, "soft_reward": soft_paths}[policy_name][scenario]
            concrete: list[tuple[str, Any]] = []
            for p in paths:
                k = str(p)
                if k not in dqn_cache:
                    dqn_cache[k] = _build_dqn_policy(scenario, cfg, tracker, p)
                concrete.append((p.name, dqn_cache[k]))
        else:
            inner = {
                "reuse_first": ReuseFirstPolicy,
                "always_pqc": AlwaysPQCPolicy,
                "static_threshold_0.9": lambda: StaticThresholdPolicy(0.9),
                "always_hybrid": AlwaysHybridPolicy,
            }[policy_name]()
            concrete = [(policy_name, inner)]
        cell = evaluate_cell(policy_name, concrete, scenario, cfg, tracker, stream, table, n_benign, rule_cfg, ATTACKERS[attacker][2])
        cells[key] = cell
        return cell

    def check_stops(only_new: list[tuple] | None = None) -> int:
        for key, c in cells.items():
            if only_new is not None and key not in only_new:
                continue
            req, sc, st, de, at, pn = key
            if c["analysis"]["n_floor_mismatches"] > 0:
                print(f"STOP: policy_floor inconsistent with the table under defence {de} ({sc}/{st}/{at}/{pn}): "
                      f"{c['analysis']['n_floor_mismatches']} decisions", file=sys.stderr)
                print(json.dumps(c["mismatch_examples"], indent=2), file=sys.stderr)
                return 4
            if pn in MASKED_POLICIES and c["metrics"]["floor_violations_total"] != 0:
                print(f"STOP: floor_violations={c['metrics']['floor_violations_total']} in {sc}/{st}/{de}/{at}/{pn}", file=sys.stderr)
                return 5
        return 0

    # ------------------------- Reproduction gate -------------------------
    t0 = time.time()
    gate: dict[str, Any] = {"a_published_baseline": {}, "b_vs_T12": {}, "c_none_stream_identical": None}
    gate_ok = True
    gate["c_none_stream_identical"] = bool(np.array_equal(streams.get("none", "published").features, features))
    gate_ok = gate_ok and gate["c_none_stream_identical"]
    for scenario in SCENARIO_CONFIGS:
        gate["a_published_baseline"][scenario] = {}
        for pn in [*GATE_RULES, "old_dqn"]:
            c = run_cell(scenario, "baseline", "published", "none", pn, req_cfg="published")
            got = c["metrics"]["total_reward_mean"]
            pub = GATE_PUBLISHED[scenario]["masked_dqn" if pn == "old_dqn" else pn]
            match = abs(round(got, 2) - pub) < 1e-6
            gate_ok = gate_ok and match
            gate["a_published_baseline"][scenario][pn] = {"measured_total_reward_mean": got, "published": pub, "match": bool(match)}
            print(f"[gate a] {scenario} {pn:22s} measured={got:>12.4f} published={pub:>12.2f} -> {'MATCH' if match else 'MISMATCH'}", flush=True)
    for scenario in SCENARIO_CONFIGS:
        gate["b_vs_T12"][scenario] = {}
        for defence in DEFENCES:
            variant = DEFENCE_T12_VARIANT[defence]
            gate["b_vs_T12"][scenario][defence] = {}
            for st in GATE_SETTINGS:
                gate["b_vs_T12"][scenario][defence][st] = {}
                for pn in MASKED_POLICIES:
                    c = run_cell(scenario, st, defence, "none", pn)
                    prior = t12["cells"][scenario][variant][st][pn]
                    cmp_ = _compare_to_prior(c, prior["metrics"], prior["analysis"]["under_protected"], prior["analysis"]["detection_lag_to_HIGH"])
                    gate["b_vs_T12"][scenario][defence][st][pn] = cmp_
                    gate_ok = gate_ok and cmp_["match"]
                    if not cmp_["match"]:
                        print(f"[gate b] MISMATCH {scenario}/{defence}/{st}/{pn}: {cmp_}", flush=True)
            ok = all(v["match"] for st in gate["b_vs_T12"][scenario][defence].values() for v in st.values())
            print(f"[gate b] {scenario} defence {defence} (T12 variant {variant}) vs T12: {'all MATCH' if ok else 'MISMATCH'}", flush=True)
    gate["all_match"] = bool(gate_ok)
    gate_seconds = time.time() - t0
    print(f"[gate] none stream identical to the unshaped replay stream: {gate['c_none_stream_identical']}", flush=True)
    print(f"[gate] duration {gate_seconds:.1f}s ({len(cells)} cells); all_match={gate_ok}", flush=True)
    if not gate_ok:
        print("GATE FAILED: earlier numbers not reproduced; refusing to measure anything else.", file=sys.stderr)
        GATE_FAILED_PATH.write_text(json.dumps({"label": LABEL, "gate": gate, "status": "GATE_FAILED"}, indent=2))
        return 2
    rc = check_stops()
    if rc:
        return rc
    gate_cell_keys = set(cells)
    if args.gate_only:
        return 0

    # ------------------------- Timing mode -------------------------
    if args.time_one:
        t1 = time.time()
        stream_key = streams.key(TIME_ONE_ATTACKER, "published")
        streams.get(TIME_ONE_ATTACKER, "published")
        shaping_pgd = streams.seconds[stream_key]
        t_mc = time.time()
        streams.get("minchange_elev", "published")
        shaping_mc = time.time() - t_mc
        t2 = time.time()
        for scenario in SCENARIO_CONFIGS:
            for defence in DEFENCES:
                for pn in POLICY_NAMES:
                    run_cell(scenario, TIME_ONE_SETTING, defence, TIME_ONE_ATTACKER, pn)
        policy_seconds = time.time() - t2
        rc = check_stops()
        if rc:
            return rc
        n_def, n_sc, n_set = len(DEFENCES), len(SCENARIO_CONFIGS), len(settings)
        per_set = policy_seconds / (n_def * n_sc)  # one (attacker, defence, scenario, setting) set of all policies
        combos = sum(1 for a in attackers for d in DEFENCES if not (a == "minchange_high_blind" and d not in BLIND_DEFENCES))
        policy_est = per_set * combos * n_sc * n_set
        n_streams_pgd = sum(1 for a in attackers if ATTACKERS[a][0] == "pgd")
        n_streams_mc = len({streams.key(a, d) for a in attackers for d in DEFENCES if ATTACKERS[a][0].startswith("minchange")})
        shaping_est = shaping_pgd * n_streams_pgd + shaping_mc * n_streams_mc
        est = policy_est + shaping_est + gate_seconds
        print(f"[time-one] pgd eps 1.0 x {TIME_ONE_SETTING} x S1+S3 x 2 defences x {len(POLICY_NAMES)} policies: policy cells {policy_seconds:.1f}s "
              f"(= {per_set:.1f}s per attacker-defence-scenario-setting set); shaping pgd {shaping_pgd:.1f}s, minchange {shaping_mc:.1f}s")
        print(f"[time-one] estimate: policy {per_set:.1f}s x {combos} attacker-defence combos x {n_sc} scenarios x {n_set} settings = {policy_est:.0f}s; "
              f"shaping {shaping_pgd:.1f}s x {n_streams_pgd} pgd + {shaping_mc:.1f}s x {n_streams_mc} minchange = {shaping_est:.0f}s; "
              f"gate {gate_seconds:.0f}s (its `none` cells are reused) -> total about {est:.0f}s = {est / 60:.1f} min "
              f"(budget {BUDGET_SECONDS / 60:.0f} min, quick={args.quick})")
        return 0

    # ------------------------- Full grid -------------------------
    def combos_for(attacker: str) -> list[str]:
        return list(BLIND_DEFENCES) if attacker == "minchange_high_blind" else list(DEFENCES)

    t_grid = time.time()
    for scenario in SCENARIO_CONFIGS:
        for st in settings:
            for attacker in attackers:
                for defence in combos_for(attacker):
                    for pn in POLICY_NAMES:
                        run_cell(scenario, st, defence, attacker, pn)
            print(f"[{scenario}/{st}] done (elapsed {time.time() - started:.0f}s)", flush=True)
    rc = check_stops()
    if rc:
        return rc

    # ------------------------- Derived -------------------------
    detector: dict[str, Any] = {}
    exo: dict[str, Any] = {}
    n_exo_bad = 0
    for scenario in SCENARIO_CONFIGS:
        detector[scenario] = {}
        for st in settings:
            detector[scenario][st] = {}
            for defence in DEFENCES:
                detector[scenario][st][defence] = {}
                for attacker in attackers:
                    if defence not in combos_for(attacker):
                        continue
                    ref = cells[(REQ_CFG_NAME, scenario, st, defence, attacker, REFERENCE_POLICY)]
                    d = detector_summary(ref["_extras"], ATTACKERS[attacker][2])
                    # exogeneity: reuse-first vs always-PQC ratcheted posture sequences (S1: 8 episodes each)
                    other = cells[(REQ_CFG_NAME, scenario, st, defence, attacker, "always_pqc")]
                    same = [a["ratch"] == b["ratch"] for a, b in zip(ref["_extras"], other["_extras"])]
                    s900 = [s for (a, s) in zip(ref["_extras"], same) if a["seed"] == 900]
                    d["posture_sequence_identical_reuse_first_vs_always_pqc"] = {"seed_900": bool(all(s900)), "episodes_identical": int(sum(same)), "n_episodes": len(same)}
                    if not all(s900):
                        n_exo_bad += 1
                    detector[scenario][st][defence][attacker] = d
    exo["note"] = "ratcheted-posture sequence of reuse-first vs always-PQC per episode; seed 900 must be identical in every cell (exit 6 otherwise)"
    if n_exo_bad:
        print(f"STOP: {n_exo_bad} (scenario, setting, defence, attacker) combinations where reuse-first and always-PQC saw different posture "
              f"sequences at seed 900", file=sys.stderr)
        return 6

    # cost vs `none` (same policy, scenario, setting, defence); ratios of total reward (both negative; > 1 = costlier)
    for key, c in cells.items():
        req, sc, st, de, at, pn = key
        if req != REQ_CFG_NAME:
            continue
        none = cells.get((req, sc, st, de, "none", pn))
        if none is not None:
            c["cost_ratio_to_none"] = c["metrics"]["total_reward_mean"] / none["metrics"]["total_reward_mean"]

    # Step 1.5 ceiling at seed 900 (reuse-first, `none`, the five T7 settings, profiles_from_floor, report table)
    ceiling900: dict[str, Any] = {}
    classes_calm_lt_high = [c.name for c in SensitivityClass if int(table[(c, ThreatPosture.CALM)]) < int(table[(c, ThreatPosture.HIGH)])]
    for scenario in SCENARIO_CONFIGS:
        ceiling900[scenario] = {}
        for st in T7_SETTINGS:
            stream = streams.get("none", "published")
            tracker = ProviderTracker(SettingFactory(stream.features, n_benign, st))
            cfg = {**base_configs[scenario], **REQ_CFG}
            rec = ShapedRecordingPolicy(ReuseFirstPolicy(), tracker, stream, n_benign)
            run_scenario(rec, scenario, cfg, 900, forecast_provider_factory=tracker)
            rows = list(rec.rows)
            att = [r for r in rows if r[6]]
            in_cls = [r for r in att if SensitivityClass(r[1]).name in classes_calm_lt_high]
            by_class = {c.name: sum(1 for r in att if r[1] == int(c)) for c in SensitivityClass}
            ceiling900[scenario][st] = {
                "n_decisions": len(rows),
                "n_attack_labelled_decisions": len(att),
                "attack_decisions_by_class": by_class,
                "attack_decisions_in_classes_with_CALM_below_HIGH": len(in_cls),
                "ceiling_share_of_attack_decisions": (len(in_cls) / len(att)) if att else None,
                "ceiling_share_of_all_decisions": len(in_cls) / len(rows),
            }
    floor_table_rows = {c.name: {p.name: Action(int(table[(c, p)])).name for p in ThreatPosture} for c in SensitivityClass}

    # strip the in-memory extras; only grid cells (request config profiles_from_floor, grid settings and attackers) are written
    out_cells: dict[str, Any] = {}
    for key, c in cells.items():
        req, sc, st, de, at, pn = key
        if req == REQ_CFG_NAME and st in settings and at in attackers:
            out_cells.setdefault(sc, {}).setdefault(st, {}).setdefault(de, {}).setdefault(at, {})[pn] = {k: v for k, v in c.items() if k != "_extras"}
    gate_cells_note = "gate cells (published request config, and the `none` cells reused in the grid) are recomputed values; see `gate`"

    stream_meta: dict[str, Any] = {}
    for skey, s in streams._cache.items():
        stream_meta[f"{skey[0]}:{skey[1]}"] = {
            "shaped_upto_row": int(s.shaped_upto),
            "shaping_seconds": streams.seconds[skey],
            "meta": {k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in s.meta.items()},
        }

    lstm_hash_after = _sha256(Path(LSTM_CHECKPOINT))
    if lstm_hash_after != lstm_hash_before:
        print("STOP: the LSTM checkpoint file changed during the run", file=sys.stderr)
        return 3
    end_dt = datetime.now(timezone.utc)
    status = _git("status", "--porcelain")
    script_path = Path(__file__).resolve()
    hash_targets: dict[str, Path] = {
        "data/raw/rt_iot2022/RT_IOT2022.csv": CSV_PATH,
        "configs/default.yaml": _REPO_ROOT / "configs" / "default.yaml",
        "configs/scenarios/s3_degradation.yaml": _REPO_ROOT / "configs" / "scenarios" / "s3_degradation.yaml",
        "configs/soft_reward_baseline.yaml": _REPO_ROOT / "configs" / "soft_reward_baseline.yaml",
        "configs/soft_reward_baseline_s3.yaml": _REPO_ROOT / "configs" / "soft_reward_baseline_s3.yaml",
        PROFILES_PATH: _REPO_ROOT / PROFILES_PATH,
        "configs/floor_tables/report_table.yaml": _REPO_ROOT / "configs" / "floor_tables" / "report_table.yaml",
        "docs/post_submission_posture_rule_results.json": T12_RESULTS_PATH,
        "experiments/post_submission_adaptive_attack.py": script_path,
        "attack/adaptive_attacks.py": _REPO_ROOT / "attack" / "adaptive_attacks.py",
        "experiments/post_submission_posture_rule.py": _REPO_ROOT / "experiments" / "post_submission_posture_rule.py",
        "experiments/post_submission_real_transition.py": _REPO_ROOT / "experiments" / "post_submission_real_transition.py",
        "experiments/post_submission_floor_table_comparison.py": _REPO_ROOT / "experiments" / "post_submission_floor_table_comparison.py",
        "experiments/harness.py": _REPO_ROOT / "experiments" / "harness.py",
        "env/environment.py": _REPO_ROOT / "env" / "environment.py",
        "env/masking.py": _REPO_ROOT / "env" / "masking.py",
        "forecaster/rt_iot_replay.py": _REPO_ROOT / "forecaster" / "rt_iot_replay.py",
        "forecaster/model.py": _REPO_ROOT / "forecaster" / "model.py",
    }
    st_ = streams.stats
    payload = {
        "label": LABEL,
        "provenance": {
            "command": COMMAND + (" --quick" if args.quick else ""),
            "quick_mode": bool(args.quick),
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
            "settings": {k: T7_SETTINGS[k]["meaning"] for k in settings},
            "attackers": {a: {"family": ATTACKERS[a][0], "param": ATTACKERS[a][1], "target_posture": ATTACKERS[a][2]} for a in attackers},
            "defences": {d: {"posture_rule": DEFENCES[d], "high_tau": HIGH_TAU[d], "elevated_tau": ELEVATED_TAU} for d in DEFENCES},
            "minchange_margin": 0.02,
            "minchange_bisection_iterations": 12,
            "pgd_steps": 10,
            "pgd_step_size": "eps / 4",
            "shape_limit_rows": SHAPE_LIMIT_ROWS,
            "cover_seed": COVER_SEED,
            "request_config": REQ_CFG,
            "policies": POLICY_NAMES,
            "old_dqn_checkpoints": {sc: [p.relative_to(_REPO_ROOT).as_posix() for p in ps] for sc, ps in old_paths.items()},
            "new_dqn_checkpoints": {sc: [p.relative_to(_REPO_ROOT).as_posix() for p in ps] for sc, ps in new_paths.items()},
            "soft_reward_checkpoints": {sc: [p.relative_to(_REPO_ROOT).as_posix() for p in ps] for sc, ps in soft_paths.items()},
            "soft_reward_configs": SOFT_CONFIGS,
            "soft_reward_request_config": REQ_CFG_NAME + " (the soft-reward config plus the profiles_from_floor keys)",
            "checkpoint_sha256_old_soft_and_lstm": old_hashes,
            "checkpoint_sha256_new": new_hashes,
            "lstm_checkpoint_sha256_before_and_after_run": [lstm_hash_before, lstm_hash_after],
            "hashes_verified_against": "docs/checkpoints_sha256.txt; docs/post_submission_profiles_checkpoints_sha256.txt and the train log (new)",
            "sha256": {name: _sha256(p) for name, p in hash_targets.items()},
            "n_cells_computed_including_gate": len(cells),
            "start_time_utc": start_dt.isoformat(),
            "end_time_utc": end_dt.isoformat(),
            "duration_seconds": time.time() - started,
            "gate_duration_seconds": gate_seconds,
            "grid_duration_seconds": time.time() - t_grid,
        },
        "assumptions": ASSUMPTIONS,
        "definitions": {
            "true_under_protected": "attack-labelled decisions where delivered tier < label floor AND shown floor < label floor (label floor = table[(class, HIGH)])",
            "ceiling_decisions": "attack-labelled decisions whose class has table[(class, CALM)] < table[(class, HIGH)]: the most a posture-only attacker can strip",
            "true_under_protected_share_of_ceiling": "true_under_protected / ceiling_decisions (same cell)",
            "attack_decisions_at_ratcheted": "attack-labelled decisions by ratcheted posture (running maximum of the defence's instantaneous posture)",
            "first_slip": "first attack-labelled decision whose instantaneous posture reaches the attacker's target (HIGH; ELEVATED for minchange_elev); the ratchet then keeps it",
            "first_HIGH_minus_first_attack": "decision index of the first ratcheted HIGH minus that of the first attack-labelled decision (negative = HIGH before any attack row)",
            "cost_ratio_to_none": "mean total reward of the policy under this attacker / under `none` (same scenario, setting, defence; both negative; > 1 = costlier)",
            "perturbation": "L-infinity change over the 16 controllable features in standardised units, per consumed attack-labelled row; alpha = blend used (blend / minchange)",
        },
        "gate": gate,
        "gate_cells_note": gate_cells_note,
        "feature_table": {n: {"controllable": FEATURE_CONTROLLABILITY[n][0], "reason": FEATURE_CONTROLLABILITY[n][1]} for n in FEATURE_CONTROLLABILITY},
        "controllable_features": list(CONTROLLABLE_FEATURES),
        "n_controllable": int(len(CONTROLLABLE_IDX)),
        "feature_ranges": {n: {"lo": float(st_.lo[i]), "hi": float(st_.hi[i]), "benign_mean": float(st_.benign_mean[i])}
                           for i, n in enumerate(FEATURE_NAMES)},
        "scaler": {"mean": st_.scaler_mean.tolist(), "std": st_.scaler_std.tolist()},
        "floor_table_report": floor_table_rows,
        "classes_with_CALM_floor_below_HIGH_floor": classes_calm_lt_high,
        "ceiling_seed_900_reuse_first_none": ceiling900,
        "streams": stream_meta,
        "exogeneity": exo,
        "detector": detector,
        "cells": out_cells,
    }
    RESULTS_PATH.write_text(json.dumps(payload, indent=1))
    print(f"Wrote {RESULTS_PATH}  (elapsed {time.time() - started:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
