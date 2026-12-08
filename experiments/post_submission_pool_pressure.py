"""
experiments/post_submission_pool_pressure.py

POST-SUBMISSION (8 Dec 2026). NOT part of the submitted report or paper; the report's numbers are
frozen and unchanged by this script. Evaluation only: nothing is trained, no checkpoint is written
(all DQN checkpoints are loaded read-only).

Question (T11, fixes 3a / 3b / 2c). T9 showed the masked DQN never beats the simple reuse-first rule, at
best tying it. But every test used one of two pool setups: S1 (capacity 1,000,000 bits, refill ~200 kbps
= ~200,000 bits per 1-second step, ~780 hybrid draws of 256 bits per step) and S3 (capacity 20,000 bits,
same refill outside a 150-tick blackout). A rule that never has to ration keys looks good when keys are
effectively free. When the QKD pool is genuinely scarce (small, slow to refill, or out for longer), does
reuse-first start to fail (regret, waiting, deferrals, starvation), and does either DQN do better there?

Grid (request config `profiles_from_floor` only; eval seeds 900-907, 250 decisions each; floor table `report`):
  S1, no blackout: pool.mean_skr_kbps in {200 (published, key absent), 1.0, 0.256, 0.128}
                   x pool.capacity_bits in {1,000,000 (published), 20,000, 2,560}            = 12 points
                   (initial_fill_frac stays 0.5; 0.256 kbps refills exactly one 256-bit draw per step)
  S3, published refill outside the blackout: pool.capacity_bits in {20,000 (published), 10,000, 5,120, 2,560}
                   x qkd_degradation.spike_duration in {150 (published: ticks 50-199), 200 (ticks 50-249)} = 8 points
  Traffic settings (imported from T7): baseline, steady_attack (steady attack raises the floor, so it raises hybrid demand).
  Policies: reuse_first, always_pqc, static_threshold_0.9, always_hybrid, old_dqn (published checkpoints, pooled:
    S1 dqn_s1_seed{1,4,7}.pt, S3 s3_masked_seed{1,4,7}.pt) and new_dqn (T9 checkpoints
    checkpoints/post_submission/profiles_*_seed{1,4,7}.pt, pooled; each seed also reported separately).
  Pooling: headline = mean of the three checkpoint means over the eval seeds, as published.
  Scarcity order (for the summary): S1 by refill first (200, 1.0, 0.256, 0.128) then capacity (1e6, 20000, 2560);
    S3 by capacity (20000, 10000, 5120, 2560) then blackout length (150, 200). Both are lexicographic and therefore
    a convention, not a measurement; the tables are also laid out as matrices.

Per cell (point x traffic x policy): mean total cost (negative reward) and its ratio to reuse-first (> 1 = costlier than
reuse-first); regret events, waiting steps, deferred requests (split by floor tier and class, as T8); starvation penalty
(= r_starve x waiting steps, derived, since env.step subtracts r_starve per DeferredCriticalStep) and pool-empty ticks
(a tick whose post-refill fill is below one 256-bit draw); minimum and mean pool fill (fraction of capacity; minimum is taken
over post-refill and post-draw levels); hybrid draws, REUSE count, fresh keys, forced-rekey ratio, action mix; ticks per episode
(decisions are not ticks: deferred requests stretch an episode); floor_violations (must be 0).

Reproduction gate (runs first): the published point (S1 capacity 1,000,000 / no refill key; S3 capacity 20,000 / duration 150),
`published` request config x `baseline` must reproduce the published S1 and S3 numbers to 2 decimals for the four rules and the old
DQN, exactly as T9's gate. On failure only docs/post_submission_pool_pressure_GATE_FAILED.json is written and the exit status is 2.

Imported (not restated) from T6-T9: recording wrapper, provider tracker, setting factory, DQN loading, checkpoint-hash checks,
git/sha helpers, gate constants, metrics, the deferral spy and summaries, and T9's per-policy entry loop `evaluate_concrete`.
Restated here: the pool spy (no importable equivalent), the grid, the summary and the decision rule for Phase B. `--quick` rebinds
T9's module-level EVAL_SEEDS after the gate (evaluate_concrete reads that global at call time).

Options: --gate-only (gate + timing, writes nothing); --time-one-point (gate + one S3 point x both settings, all policies, prints
seconds, writes nothing); --quick (eval seeds 900-903 instead of 900-907; the output says so).

Run (from the repo root):
    python -m experiments.post_submission_pool_pressure --gate-only
    python -m experiments.post_submission_pool_pressure --time-one-point
    python -m experiments.post_submission_pool_pressure

Reads (never writes) checkpoints, data/raw/rt_iot2022/RT_IOT2022.csv, configs, docs/checkpoints_sha256.txt,
docs/post_submission_profiles_checkpoints_sha256.txt and the T9 train log. Writes only
docs/post_submission_pool_pressure_results.json; refuses (exit 3) if it exists. Exit codes: 0 ok, 2 gate failed,
3 refused / missing input / checkpoint hash mismatch, 4 policy_floor inconsistent with the table, 5 floor_violations != 0,
6 deferral bookkeeping disagrees with the harness regret count.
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

import experiments.post_submission_eval_retrained_profiles as t9
from agents.baselines import AlwaysHybridPolicy, AlwaysPQCPolicy, StaticThresholdPolicy
from agents.reuse_first import ReuseFirstPolicy
from env.deferral_queue import DeferralQueue  # noqa: F401  (documented dependency of DeferralSpy)
from env.environment import SmartKeyNetEnv
from env.pool_sim import PoolSim
from env.request_generator import load_tenant_profiles
from experiments.post_submission_eval_retrained_profiles import (
    GATE_POLICY_NAMES,
    RULES,
    check_new_checkpoint_hashes,
    evaluate_concrete,
    new_checkpoint_paths,
)
from experiments.post_submission_floor_table_comparison import (
    CHECKPOINT_HASHES_PATH,
    CSV_PATH,
    GATE_PUBLISHED,
    ProviderTracker,
    _build_dqn_policy,
    _git,
    _sha256,
    _table_for,
    check_checkpoint_hashes,
    dqn_checkpoint_paths,
)
from experiments.post_submission_real_transition import SETTINGS as T7_SETTINGS
from experiments.post_submission_real_transition import SettingFactory
from experiments.post_submission_retrain_profiles import LOG_PATH as T9_TRAIN_LOG_PATH
from experiments.post_submission_tenant_profiles import PROFILES_PATH, REQUEST_CONFIGS as T8_REQUEST_CONFIGS, SCENARIO_CONFIGS, DeferralSpy
from experiments.remeasure_baselines import EPISODE_STEPS, EVAL_SEEDS, LSTM_CHECKPOINT, combined_replay_features
from experiments.train import GreedyDQNPolicy, load_full_config
from forecaster.rt_iot_replay import held_out_replay_rows

_REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_PATH = _REPO_ROOT / "docs" / "post_submission_pool_pressure_results.json"
GATE_FAILED_PATH = _REPO_ROOT / "docs" / "post_submission_pool_pressure_GATE_FAILED.json"

LABEL = "POST-SUBMISSION (2026-12-08): not part of the submitted report or paper"
COMMAND = "python -m experiments.post_submission_pool_pressure"

QUICK_SEEDS = [900, 901, 902, 903]
PUBLISHED_SKR = 200.0
PUBLISHED_CAP = {"S1": 1_000_000, "S3": 20_000}
PUBLISHED_DURATION = 150

REQUEST_CONFIG = "profiles_from_floor"
SETTINGS = {k: T7_SETTINGS[k] for k in ("baseline", "steady_attack")}
POLICY_NAMES = [*RULES, "old_dqn", "new_dqn"]
SKR_GRID = [200.0, 1.0, 0.256, 0.128]
S1_CAPS = [1_000_000, 20_000, 2_560]
S3_CAPS = [20_000, 10_000, 5_120, 2_560]
S3_DURATIONS = [150, 200]


def point_id(scenario: str, cap: int, skr: float | None, duration: int | None) -> str:
    if scenario == "S1":
        return f"S1|skr={skr:g}|cap={cap}"
    return f"S3|cap={cap}|blackout={duration}"


def build_points() -> list[dict[str, Any]]:
    """All grid points, in scarcity order within each scenario (see module docstring)."""
    pts: list[dict[str, Any]] = []
    for skr in SKR_GRID:
        for cap in S1_CAPS:
            pts.append({
                "id": point_id("S1", cap, skr, None), "scenario": "S1", "capacity_bits": cap, "mean_skr_kbps": skr,
                "spike_duration": None, "published": bool(skr == PUBLISHED_SKR and cap == PUBLISHED_CAP["S1"]),
                "refill_bits_per_tick": skr * 1000.0, "draws_refilled_per_tick": skr * 1000.0 / 256.0,
            })
    for cap in S3_CAPS:
        for dur in S3_DURATIONS:
            pts.append({
                "id": point_id("S3", cap, None, dur), "scenario": "S3", "capacity_bits": cap, "mean_skr_kbps": PUBLISHED_SKR,
                "spike_duration": dur, "published": bool(cap == PUBLISHED_CAP["S3"] and dur == PUBLISHED_DURATION),
                "refill_bits_per_tick": PUBLISHED_SKR * 1000.0, "draws_refilled_per_tick": PUBLISHED_SKR * 1000.0 / 256.0,
            })
    return pts


def make_config(base: dict[str, Any], point: dict[str, Any], req_cfg: str) -> dict[str, Any]:
    cfg = dict(base)
    for k in ("tenant_profiles_path", "hybrid_mandatory_mode", "floor_table_path"):
        assert k not in cfg, k
    cfg.update(T8_REQUEST_CONFIGS[req_cfg])
    pool = dict(cfg["pool"])
    assert "mean_skr_kbps" not in pool
    pool["capacity_bits"] = point["capacity_bits"]
    if point["mean_skr_kbps"] != PUBLISHED_SKR:  # 200 kbps == key absent (the dataclass default)
        pool["mean_skr_kbps"] = float(point["mean_skr_kbps"])
    cfg["pool"] = pool
    if point["scenario"] == "S3":
        q = dict(cfg["qkd_degradation"])
        q["spike_duration"] = int(point["spike_duration"])
        cfg["qkd_degradation"] = q
    return cfg


# ---------------------------------------------------------------------------
# Pool spy: per-episode pool statistics (no importable equivalent). Changes no behaviour.
# ---------------------------------------------------------------------------


class PoolSpy:
    """Context manager. Wraps SmartKeyNetEnv.reset (to start an episode record), PoolSim.step (post-refill fill, tick count,
    pool-empty ticks) and PoolSim.draw (hybrid draws, post-draw fill). Returns exactly what the originals return."""

    def __init__(self) -> None:
        self.episodes: list[dict[str, Any]] = []
        self._env: SmartKeyNetEnv | None = None
        self._orig: tuple[Any, Any, Any] | None = None

    def clear(self) -> None:
        self.episodes = []

    def __enter__(self) -> "PoolSpy":
        spy = self
        orig_reset, orig_step, orig_draw = SmartKeyNetEnv.reset, PoolSim.step, PoolSim.draw
        self._orig = (orig_reset, orig_step, orig_draw)

        def reset(env_self, *a, **k):  # type: ignore[no-untyped-def]
            spy._env = env_self
            spy.episodes.append({"ticks": 0, "draws": 0, "empty_ticks": 0, "sum_frac": 0.0, "min_bits": float("inf"),
                                 "capacity": float(env_self._pool_capacity), "draw_bits": float(env_self._bits_per_hybrid_draw)})
            return orig_reset(env_self, *a, **k)

        def step(sim_self):  # type: ignore[no-untyped-def]
            state = orig_step(sim_self)
            ep = spy.episodes[-1]
            ep["ticks"] += 1
            ep["sum_frac"] += state.fill / sim_self.capacity
            ep["min_bits"] = min(ep["min_bits"], state.fill)
            if state.fill < ep["draw_bits"]:
                ep["empty_ticks"] += 1
            return state

        def draw(sim_self, bits):  # type: ignore[no-untyped-def]
            out = orig_draw(sim_self, bits)
            ep = spy.episodes[-1]
            if bits > 0:
                ep["draws"] += 1
            ep["min_bits"] = min(ep["min_bits"], sim_self.fill)
            return out

        SmartKeyNetEnv.reset = reset  # type: ignore[method-assign]
        PoolSim.step = step  # type: ignore[method-assign]
        PoolSim.draw = draw  # type: ignore[method-assign]
        return self

    def __exit__(self, *exc: Any) -> None:
        assert self._orig is not None
        SmartKeyNetEnv.reset, PoolSim.step, PoolSim.draw = self._orig  # type: ignore[method-assign]

    def summary(self) -> dict[str, Any]:
        eps = self.episodes
        cap = eps[0]["capacity"]
        return {
            "n_episodes": len(eps),
            "ticks_per_episode_mean": float(np.mean([e["ticks"] for e in eps])),
            "hybrid_draws_per_episode_mean": float(np.mean([e["draws"] for e in eps])),
            "pool_empty_ticks_per_episode_mean": float(np.mean([e["empty_ticks"] for e in eps])),
            "pool_empty_tick_share_mean": float(np.mean([e["empty_ticks"] / e["ticks"] for e in eps])),
            "min_fill_bits_over_episodes": float(min(e["min_bits"] for e in eps)),
            "min_fill_frac_over_episodes": float(min(e["min_bits"] for e in eps) / cap),
            "min_fill_frac_mean_of_episodes": float(np.mean([e["min_bits"] / cap for e in eps])),
            "mean_fill_frac_mean_of_episodes": float(np.mean([e["sum_frac"] / e["ticks"] for e in eps])),
        }


# ---------------------------------------------------------------------------
# Summary and the Phase B decision rule (mechanical)
# ---------------------------------------------------------------------------


def _m(e: dict[str, Any], key: str) -> float:
    if key == "regret":
        return float(e["metrics"]["regret_events"]["mean"])
    if key == "waiting":
        return float(e["metrics"]["deferred_critical_steps"]["mean"])
    if key == "deferred":
        return float(e["deferrals"]["deferred_per_episode_mean"])
    raise KeyError(key)


def f_value(point_cells: dict[str, dict[str, dict[str, Any]]]) -> float:
    """F(point) = reuse-first's mean (regret events + waiting steps + deferred requests) per episode, summed over baseline and
    steady_attack. NOTE: deferred requests equal regret events by construction (every enqueue is a regret event), so regret is
    counted twice in F; the rule is applied exactly as specified."""
    total = 0.0
    for setting in SETTINGS:
        rf = point_cells[setting]["reuse_first"]
        total += _m(rf, "regret") + _m(rf, "waiting") + _m(rf, "deferred")
    return total


def decide_training_points(payload: dict[str, Any]) -> dict[str, Any]:
    """Step 7: for each scenario, candidates = points with F > F(published) + 1.0 whose always_hybrid has floor_violations == 0 (and whose
    episodes all completed, i.e. results exist); training point = the candidate with the median F (lower middle if the count is even)."""
    out: dict[str, Any] = {}
    for sc in ("S1", "S3"):
        pts = [p for p in payload["points"] if p["scenario"] == sc]
        cells = payload["cells"]
        f = {p["id"]: f_value(cells[p["id"]]) for p in pts}
        pub = next(p["id"] for p in pts if p["published"])
        cand = []
        for p in pts:
            if p["published"]:
                continue
            ah_ok = all(cells[p["id"]][s]["always_hybrid"]["metrics"]["floor_violations_total"] == 0 for s in SETTINGS)
            if f[p["id"]] > f[pub] + 1.0 and ah_ok:
                cand.append(p["id"])
        chosen = None
        if cand:
            ordered = sorted(cand, key=lambda i: (f[i], i))
            chosen = ordered[(len(ordered) - 1) // 2]
        out[sc] = {"F": f, "F_published": f[pub], "published_point": pub, "candidates": cand, "training_point": chosen}
    return out


def summarise(payload: dict[str, Any]) -> dict[str, Any]:
    pts = payload["points"]
    cells = payload["cells"]
    ids = [p["id"] for p in pts]
    summary: dict[str, Any] = {}

    # 1. first scarcity-ordered point where reuse-first's regret / waiting > 0, or worse than its published-point value
    first: dict[str, Any] = {}
    for sc in ("S1", "S3"):
        sc_pts = [p for p in pts if p["scenario"] == sc]
        pub = next(p["id"] for p in sc_pts if p["published"])
        for setting in SETTINGS:
            base_r = _m(cells[pub][setting]["reuse_first"], "regret")
            base_w = _m(cells[pub][setting]["reuse_first"], "waiting")
            hit_pos = hit_worse = None
            for p in sc_pts:
                rf = cells[p["id"]][setting]["reuse_first"]
                r, w = _m(rf, "regret"), _m(rf, "waiting")
                if hit_pos is None and (r > 0 or w > 0):
                    hit_pos = {"point": p["id"], "regret": r, "waiting": w}
                if hit_worse is None and (r > base_r or w > base_w):
                    hit_worse = {"point": p["id"], "regret": r, "waiting": w}
            first[f"{sc}/{setting}"] = {
                "published_point_values": {"regret": base_r, "waiting": base_w},
                "first_point_regret_or_waiting_gt_0": hit_pos,
                "first_point_worse_than_published": hit_worse,
            }
    summary["1_first_reuse_first_failure"] = first

    # 2. every cell where any policy's cost is below reuse-first's
    below: list[dict[str, Any]] = []
    for pid in ids:
        for setting in SETTINGS:
            rf = cells[pid][setting]["reuse_first"]["metrics"]["total_reward_mean"]
            for pn, e in cells[pid][setting].items():
                if pn == "reuse_first":
                    continue
                ratio = e["metrics"]["total_reward_mean"] / rf
                if ratio < 1.0:
                    below.append({"point": pid, "setting": setting, "policy": pn, "cost_over_reuse_first": ratio})
                if e.get("per_checkpoint"):
                    for ck, v in e["per_checkpoint"].items():
                        if v["total_reward_mean"] / rf < 1.0 and ratio >= 1.0:
                            below.append({"point": pid, "setting": setting, "policy": f"{pn}:{ck} (single checkpoint, pooled is not below)",
                                          "cost_over_reuse_first": v["total_reward_mean"] / rf})
    summary["2_cells_with_cost_below_reuse_first"] = below or "none"

    # 3. every cell where old_dqn or new_dqn has fewer regret / waiting events than reuse-first
    fewer: list[dict[str, Any]] = []
    for pid in ids:
        for setting in SETTINGS:
            rf = cells[pid][setting]["reuse_first"]
            for pn in ("old_dqn", "new_dqn"):
                e = cells[pid][setting][pn]
                rr, rw = _m(rf, "regret"), _m(rf, "waiting")
                er, ew = _m(e, "regret"), _m(e, "waiting")
                if er < rr or ew < rw:
                    fewer.append({"point": pid, "setting": setting, "policy": pn, "regret": er, "waiting": ew,
                                  "reuse_first_regret": rr, "reuse_first_waiting": rw,
                                  "cost_over_reuse_first": e["metrics"]["total_reward_mean"] / rf["metrics"]["total_reward_mean"]})
    summary["3_dqn_cells_with_fewer_regret_or_waiting_than_reuse_first"] = fewer or "none"

    # 4. S1 points whose fill falls below the published range (the S1 DQNs were trained with an effectively full pool)
    s1_pub = next(p["id"] for p in pts if p["scenario"] == "S1" and p["published"])

    def min_frac(pid: str) -> float:
        return min(e["pool"]["min_fill_frac_over_episodes"] for s in SETTINGS for e in cells[pid][s].values())

    pub_min = min_frac(s1_pub)
    flags = {}
    for p in pts:
        if p["scenario"] != "S1":
            continue
        mf = min_frac(p["id"])
        flags[p["id"]] = {"min_fill_frac_any_policy": mf, "published_point_min_fill_frac": pub_min, "below_published_range": bool(mf < pub_min - 1e-12),
                          "out_of_distribution_for_S1_dqns": bool(mf < pub_min - 1e-12)}
    summary["4_s1_points_below_published_fill_range"] = flags
    return summary


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gate-only", action="store_true", help="gate + timing, write nothing")
    parser.add_argument("--time-one-point", action="store_true", help="gate + one S3 point (both settings, all policies), print seconds, write nothing")
    parser.add_argument("--quick", action="store_true", help="eval seeds 900-903 instead of 900-907")
    args = parser.parse_args()

    start_dt = datetime.now(timezone.utc)
    started = time.time()

    old_paths = {sc: dqn_checkpoint_paths(sc) for sc in SCENARIO_CONFIGS}
    new_paths = {sc: new_checkpoint_paths(sc) for sc in SCENARIO_CONFIGS}
    old_all = [p for ps in old_paths.values() for p in ps]
    new_all = [p for ps in new_paths.values() for p in ps]
    for needed in [Path(LSTM_CHECKPOINT), *old_all, *new_all, CSV_PATH, CHECKPOINT_HASHES_PATH, t9.NEW_HASHES_PATH, T9_TRAIN_LOG_PATH,
                   _REPO_ROOT / PROFILES_PATH]:
        if not Path(needed).exists():
            print(f"MISSING required file: {needed}", file=sys.stderr)
            return 3
    writes = not (args.gate_only or args.time_one_point)
    if writes and RESULTS_PATH.exists():
        print(f"REFUSING to run: {RESULTS_PATH} already exists (nothing written).", file=sys.stderr)
        return 3
    try:
        old_hashes = check_checkpoint_hashes([Path(LSTM_CHECKPOINT), *old_all])
        new_hashes = check_new_checkpoint_hashes(new_all)
    except RuntimeError as exc:
        print(f"STOP: {exc}", file=sys.stderr)
        return 3

    base_configs = {s: (load_full_config(p) if p else load_full_config()) for s, p in SCENARIO_CONFIGS.items()}
    table = _table_for("report")
    features = combined_replay_features()
    rows_obj = held_out_replay_rows()
    n_benign = int(len(rows_obj.benign_features))
    stream_len = int(len(features))
    factories = {name: SettingFactory(features, n_benign, name) for name in [*SETTINGS, "baseline"]}
    points = build_points()
    by_id = {p["id"]: p for p in points}
    published = {sc: next(p for p in points if p["scenario"] == sc and p["published"]) for sc in ("S1", "S3")}

    dqn_cache: dict[str, GreedyDQNPolicy] = {}
    cells: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    gate_cells: dict[str, dict[str, Any]] = {}

    with DeferralSpy() as dspy, PoolSpy() as pspy:

        def run_cell(point: dict[str, Any], req_cfg: str, setting: str, policy_name: str) -> dict[str, Any]:
            scenario = point["scenario"]
            cfg = make_config(base_configs[scenario], point, req_cfg)
            tracker = ProviderTracker(factories[setting])
            if policy_name in ("old_dqn", "new_dqn"):
                paths = old_paths[scenario] if policy_name == "old_dqn" else new_paths[scenario]
                concrete: list[tuple[str, Any]] = []
                for p in paths:
                    key = str(p)
                    if key not in dqn_cache:
                        dqn_cache[key] = _build_dqn_policy(scenario, cfg, tracker, p)
                    concrete.append((p.name, dqn_cache[key]))
            else:
                inner = {
                    "reuse_first": ReuseFirstPolicy,
                    "always_pqc": AlwaysPQCPolicy,
                    "static_threshold_0.9": lambda: StaticThresholdPolicy(0.9),
                    "always_hybrid": AlwaysHybridPolicy,
                }[policy_name]()
                concrete = [(policy_name, inner)]
            pspy.clear()
            e = evaluate_concrete(policy_name, concrete, scenario, cfg, tracker, table, n_benign, stream_len, dspy)
            e["pool"] = pspy.summary()
            e["starvation_penalty_per_episode_mean"] = float(cfg["reward"]["r_starve"]) * e["metrics"]["deferred_critical_steps"]["mean"]
            e["pool_config"] = {"capacity_bits": point["capacity_bits"], "mean_skr_kbps_key": cfg["pool"].get("mean_skr_kbps", "absent (200.0)"),
                                "spike_duration": point["spike_duration"]}
            # the posture block is large and not needed here; keep the consistency check
            e["posture"] = {"n_floor_mismatches": e["posture"]["n_floor_mismatches"], "ratcheted_pct": e["posture"]["ratcheted_pct"]}
            return e

        def check_stops(cell_set: dict[str, Any]) -> int:
            for pid, by_s in cell_set.items():
                for st, by_p in by_s.items():
                    for pn, e in by_p.items():
                        if e["posture"]["n_floor_mismatches"] > 0:
                            print(f"STOP: policy_floor inconsistent with the table ({pid}/{st}/{pn})", file=sys.stderr)
                            return 4
                        if e["metrics"]["floor_violations_total"] != 0:
                            print(f"STOP: floor_violations={e['metrics']['floor_violations_total']} in {pid}/{st}/{pn}", file=sys.stderr)
                            return 5
            return 0

        # ---- Reproduction gate ----
        t0 = time.time()
        gate: dict[str, Any] = {}
        gate_ok = True
        try:
            for scenario in SCENARIO_CONFIGS:
                gate[scenario] = {}
                for pn in GATE_POLICY_NAMES:
                    e = run_cell(published[scenario], "published", "baseline", pn)
                    got = e["metrics"]["total_reward_mean"]
                    pub = GATE_PUBLISHED[scenario]["masked_dqn" if pn == "old_dqn" else pn]
                    match = abs(round(got, 2) - pub) < 1e-6
                    gate_ok = gate_ok and match
                    gate[scenario][pn] = {"measured_total_reward_mean": got, "published": pub, "match": bool(match)}
                    gate_cells.setdefault(scenario, {})[pn] = e
                    print(f"[gate] {scenario} {pn:22s} measured={got:>12.4f} published={pub:>12.2f} -> {'MATCH' if match else 'MISMATCH'}")
        except RuntimeError as exc:
            print(f"STOP: {exc}", file=sys.stderr)
            return 6
        regret_s3_ah = gate_cells["S3"]["always_hybrid"]["metrics"]["regret_events"]["mean"]
        gate["S3_always_hybrid_regret_events_mean"] = {"measured": regret_s3_ah, "published": 23.375, "match": abs(regret_s3_ah - 23.375) < 1e-9}
        print(f"[gate] S3 always_hybrid regret_events mean = {regret_s3_ah} (published 23.375)")
        gate_ok = gate_ok and gate["S3_always_hybrid_regret_events_mean"]["match"]
        gate["all_match"] = gate_ok
        gate_seconds = time.time() - t0
        n_gate_evals = len(SCENARIO_CONFIGS) * len(GATE_POLICY_NAMES)
        print(f"[gate] duration {gate_seconds:.1f}s for {n_gate_evals} policy entries (~{gate_seconds / n_gate_evals:.1f}s each)")
        if args.gate_only:
            print(f"[gate] all_match={gate_ok}")
            return 0 if gate_ok else 2
        if not gate_ok:
            print("GATE FAILED: published numbers not reproduced; refusing to measure anything else.", file=sys.stderr)
            GATE_FAILED_PATH.write_text(json.dumps({"label": LABEL, "gate": gate, "status": "GATE_FAILED"}, indent=2))
            return 2

        if args.quick:
            t9.EVAL_SEEDS = list(QUICK_SEEDS)  # evaluate_concrete reads this module global at call time; the gate above used the full 8 seeds

        # ---- --time-one-point ----
        if args.time_one_point:
            pt = by_id[point_id("S3", 2_560, None, 200)]
            t1 = time.time()
            for setting in SETTINGS:
                for pn in POLICY_NAMES:
                    run_cell(pt, REQUEST_CONFIG, setting, pn)
            secs = time.time() - t1
            n_seeds = len(t9.EVAL_SEEDS)
            full_est = secs * len(points) * len(SETTINGS) / len(SETTINGS)
            print(f"[time-one-point] {pt['id']} x {len(SETTINGS)} settings x {len(POLICY_NAMES)} policies ({n_seeds} eval seeds): {secs:.1f}s")
            print(f"[time-one-point] full-run estimate = {secs:.1f}s x {len(points)} points x {len(SETTINGS)} settings / {len(SETTINGS)} settings timed "
                  f"= {full_est:.0f}s = {full_est / 60:.1f} min (the timed point is the most scarce S3 point, so this is on the high side)")
            return 0

        # ---- Everything else ----
        try:
            for point in points:
                cells[point["id"]] = {s: {} for s in SETTINGS}
                for setting in SETTINGS:
                    for pn in POLICY_NAMES:
                        cells[point["id"]][setting][pn] = run_cell(point, REQUEST_CONFIG, setting, pn)
                    print(f"[{point['id']}/{setting}] done (elapsed {time.time() - started:.0f}s)", flush=True)
        except RuntimeError as exc:
            print(f"STOP: {exc}", file=sys.stderr)
            return 6
        rc = check_stops(cells)
        if rc:
            return rc

    # ---- Ratios to reuse-first (all costs negative; > 1 = costlier than reuse-first) ----
    ratios: dict[str, Any] = {}
    for pid, by_s in cells.items():
        ratios[pid] = {}
        for setting, by_p in by_s.items():
            rf = by_p["reuse_first"]["metrics"]["total_reward_mean"]
            r = {pn: e["metrics"]["total_reward_mean"] / rf for pn, e in by_p.items()}
            r["reuse_first_total_reward_mean"] = rf
            for pn in ("old_dqn", "new_dqn"):
                r[f"{pn}_per_checkpoint"] = {k: v["total_reward_mean"] / rf for k, v in by_p[pn]["per_checkpoint"].items()}
            ratios[pid][setting] = r

    payload: dict[str, Any] = {"points": points, "cells": cells}
    summary = summarise(payload)
    decision = decide_training_points(payload)

    end_dt = datetime.now(timezone.utc)
    status = _git("status", "--porcelain")
    script_path = Path(__file__).resolve()
    hash_targets: dict[str, Path] = {
        "data/raw/rt_iot2022/RT_IOT2022.csv": CSV_PATH,
        "configs/default.yaml": _REPO_ROOT / "configs" / "default.yaml",
        "configs/scenarios/s3_degradation.yaml": _REPO_ROOT / "configs" / "scenarios" / "s3_degradation.yaml",
        PROFILES_PATH: _REPO_ROOT / PROFILES_PATH,
        "experiments/post_submission_pool_pressure.py": script_path,
        "experiments/post_submission_eval_retrained_profiles.py": Path(t9.__file__).resolve(),
        "env/environment.py": _REPO_ROOT / "env" / "environment.py",
        "env/pool_sim.py": _REPO_ROOT / "env" / "pool_sim.py",
        "docs/post_submission_profiles_checkpoints_sha256.txt": t9.NEW_HASHES_PATH,
    }
    profiles_doc = [{k: (list(v) if isinstance(v, tuple) else v) for k, v in p.items()} for p in load_tenant_profiles(PROFILES_PATH)]
    sweep_name = "quick sweep (4 eval seeds 900-903)" if args.quick else "full sweep (8 eval seeds 900-907)"
    out = {
        "label": LABEL,
        "sweep": sweep_name,
        "provenance": {
            "command": " ".join([COMMAND, *sys.argv[1:]]),
            "git_branch": _git("branch", "--show-current"),
            "git_head_commit": _git("rev-parse", "HEAD"),
            "working_tree_clean": status == "",
            "git_status_porcelain": status,
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "eval_seeds": list(t9.EVAL_SEEDS),
            "gate_eval_seeds": list(EVAL_SEEDS),
            "episode_steps": EPISODE_STEPS,
            "n_benign_rows_B": n_benign,
            "stream_length": stream_len,
            "settings": {k: v["meaning"] for k, v in SETTINGS.items()},
            "request_config": {REQUEST_CONFIG: T8_REQUEST_CONFIGS[REQUEST_CONFIG]},
            "tenant_profiles_path": PROFILES_PATH,
            "floor_table": "report (no floor_table_path; built-in default)",
            "initial_fill_frac": 0.5,
            "old_dqn_checkpoints": {sc: [p.relative_to(_REPO_ROOT).as_posix() for p in ps] for sc, ps in old_paths.items()},
            "new_dqn_checkpoints": {sc: [p.relative_to(_REPO_ROOT).as_posix() for p in ps] for sc, ps in new_paths.items()},
            "checkpoint_sha256_old_and_lstm": old_hashes,
            "checkpoint_sha256_new": new_hashes,
            "sha256": {name: _sha256(p) for name, p in hash_targets.items()},
            "start_time_utc": start_dt.isoformat(),
            "end_time_utc": end_dt.isoformat(),
            "duration_seconds": time.time() - started,
            "gate_duration_seconds": gate_seconds,
        },
        "assumptions": [
            "Refill is the documented synthetic SKR trace (Gaussian, 10 % noise, clipped at 0); no real CV-QKD trace exists. One simulator step is 1 s.",
            "Pool-empty tick = a tick whose post-refill fill is below one 256-bit draw. Starvation penalty = r_starve (10) x waiting steps, derived.",
            "Decisions are not ticks: deferrals stretch an episode beyond 250 ticks, so the S3 blackout (ticks 50-199 / 50-249) covers fewer than 150 / 200 decisions; ticks per episode are recorded per cell.",
            "`deferred requests` equals regret events by construction (every deferral enqueue is a regret event); F in the Phase B rule therefore counts regret twice, as specified.",
            "The old and new DQNs were trained at S1 capacity 1,000,000 / ~200 kbps and S3 capacity 20,000 / 150-tick blackout; every other grid point is off their training distribution (pool_fill is a fraction, so the same fraction means different absolute bits).",
            "Each setting uses published replay offsets (baseline) or T7's steady_attack offsets; one floor table; one request config (profiles_from_floor).",
        ],
        "ratio_definitions": {
            "cost_over_reuse_first": "policy total_reward_mean / reuse-first total_reward_mean at the same grid point and setting (both negative; > 1 = costlier than reuse-first, < 1 = cheaper)",
            "dqn_pooling": "mean of the three checkpoint means, each over the eval seeds",
        },
        "tenant_profiles": profiles_doc,
        "gate": gate,
        "summary": summary,
        "phase_b_decision": decision,
        "ratios": ratios,
        "points": points,
        "cells": cells,
    }
    RESULTS_PATH.write_text(json.dumps(out, indent=1))
    print(f"Wrote {RESULTS_PATH}  (elapsed {time.time() - started:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
