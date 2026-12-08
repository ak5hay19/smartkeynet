"""
experiments/oracle.py

POST-SUBMISSION (8 Dec 2026). NOT part of the submitted report or paper. Evaluation only: nothing is trained.

Hindsight oracle (T13, fix 4a): for one evaluation episode, the cheapest possible SAFE sequence of actions,
computed with full knowledge of the whole episode (every request, its floor, its tick and the load).

Why it can be exact (each assumption is checked empirically by experiments/post_submission_oracle_gap.py and
by tests/test_oracle.py; the code lines are in docs/post_submission_oracle_gap.md section 2):

* A decision's reward depends only on the action, the session key's tier and age, the load and the floor
  (env/environment.py::_apply_action). Pool bits enter only as `w_qkd x bits_per_hybrid_draw` per hybrid draw.
* Key state is per (tenant, service) session; a session's age is the number of internal ticks since its last
  rekey (every session ages by one on every tick), a cold session starts at `max_key_age`.
* If the request sequence, the tick of each decision, each floor and the load do not depend on the actions
  (true as long as nothing is deferred), the episode splits into independent per-session problems. Each is solved
  exactly by a dynamic program over the state (key tier, decision index of the last rekey).
* If the pool never runs short under the plan (no deferral on replay), the plan is feasible in the real env.
  The plan is replayed as a scripted policy; its real reward must equal the DP value.

Reused from env/ (not restated): `_LATENCY_UNITS`, `_ENERGY_UNITS`, `_KEY_TYPE_TO_SERVE_ACTION`,
`SmartKeyNetEnv._resulting_key_type` (a method that never reads `self`; called unbound with a throwaway
`_SessionKeyState`) and `env.masking.compute_mask` (called with `pool_can_draw=True`: pool shortage is checked on replay).
What could not be imported: the reward formula itself (it is inline in `SmartKeyNetEnv._apply_action`); it is mirrored
once, in `decision_cost`, and tests/test_oracle.py checks it against the env decision by decision.

Public API: `CostParams`, `DecisionRecord`, `record_episode`, `solve_session`, `solve_episode`, `ScriptedPolicy`,
`decision_cost`, `episode_components`, `verify_state_model`, `exogenous_signature`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Callable

from env.contracts import Action, KeyType
from env.environment import (
    _ENERGY_UNITS,
    _KEY_TYPE_TO_SERVE_ACTION,
    _LATENCY_UNITS,
    SmartKeyNetEnv,
    _SessionKeyState,
)
from env.masking import compute_mask

ORACLE_LABEL = "POST-SUBMISSION (2026-12-08): not part of the submitted report or paper"

_NO_KEY = -1
_REUSE = int(Action.REUSE)
_REKEY_NOW = int(Action.REKEY_NOW)
_HYBRID_TIER = int(KeyType.HYBRID)
_TIE_TOL = 1e-9


# ---------------------------------------------------------------------------
# Cost model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CostParams:
    w_lat: float
    w_en: float
    w_fr: float
    w_qkd: float
    r_starve: float
    c0: float
    beta: float
    max_key_age: float
    bits_per_draw: float

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "CostParams":
        r = config["reward"]
        return cls(
            w_lat=float(r["w_lat"]),
            w_en=float(r["w_en"]),
            w_fr=float(r["w_fr"]),
            w_qkd=float(r["w_qkd"]),
            r_starve=float(r["r_starve"]),
            c0=float(r["c_rekey_base"]),
            beta=float(r["c_rekey_load_beta"]),
            max_key_age=float(config["key_lifetime"]["max_key_age_steps"]),
            bits_per_draw=float(config["pool"]["bits_per_hybrid_draw"]),
        )


@lru_cache(maxsize=None)
def resolve_key_type(action: int, key_type: int, floor: int) -> int:
    """The key tier the session holds after `action` (-1 = none). Delegates to the env's own
    `_resulting_key_type` (REKEY_NOW -> max(existing tier, floor), or the floor on a cold start)."""
    kt = None if key_type < 0 else KeyType(key_type)
    out = SmartKeyNetEnv._resulting_key_type(None, Action(action), _SessionKeyState(key_age=0.0, key_type=kt), Action(floor))  # type: ignore[arg-type]
    return _NO_KEY if out is None else int(out)


@lru_cache(maxsize=None)
def legal_actions(floor: int, key_type: int, reuse_age_masked: bool, max_key_age: float) -> tuple[int, ...]:
    """Legal actions by the env's own `compute_mask`, ignoring pool shortage (checked on replay).
    `reuse_age_masked` stands for `key_age >= max_key_age`."""
    mask = compute_mask(
        request={},  # type: ignore[arg-type]  # compute_mask never reads it
        floor=Action(floor),
        key_age=max_key_age if reuse_age_masked else 0.0,
        max_key_age=max_key_age,
        pool_can_draw=True,
        current_key_type=None if key_type < 0 else KeyType(key_type),
    )
    return tuple(int(a) for a in Action if bool(mask[int(a)]))


def decision_cost(
    action: int, key_type: int, key_age: float, floor: int, load: float, p: CostParams
) -> dict[str, Any]:
    """One decision's reward and its components, mirroring env/environment.py::_apply_action (lines ~1198-1238).

    Freshness is computed AFTER the age reset (a rekey always scores freshness 1.0; REUSE scores
    1 - age/max_key_age at the age the decision was taken). `load` is the env's `_current_load()` at the decision
    (the state's `load`). Costs are returned as positive numbers; `reward` is the env's signed sum."""
    is_rekey = action != _REUSE
    new_type = resolve_key_type(action, key_type, floor)
    age_after = 0.0 if is_rekey else key_age
    bits = p.bits_per_draw if (is_rekey and new_type == _HYBRID_TIER) else 0.0
    cost_action = _KEY_TYPE_TO_SERVE_ACTION[KeyType(new_type)] if action == _REKEY_NOW else Action(action)
    latency = _LATENCY_UNITS[cost_action]
    energy = _ENERGY_UNITS[cost_action]
    freshness = 1.0 - min(1.0, max(0.0, age_after / p.max_key_age))
    rekey_cost = p.c0 * (1.0 + p.beta * load) if is_rekey else 0.0
    reward = -p.w_lat * latency - p.w_en * energy + p.w_fr * freshness - p.w_qkd * bits - rekey_cost
    return {
        "reward": reward,
        "new_key_type": new_type,
        "is_rekey": is_rekey,
        "hybrid_draw": bool(bits > 0.0),
        "latency_cost": p.w_lat * latency,
        "energy_cost": p.w_en * energy,
        "freshness_bonus": p.w_fr * freshness,
        "qkd_cost": p.w_qkd * bits,
        "rekey_cost": rekey_cost,
    }


# ---------------------------------------------------------------------------
# Recording one episode
# ---------------------------------------------------------------------------


@dataclass
class DecisionRecord:
    """Everything the oracle needs about one decision, read from the public state plus the env's own
    request / tick / ratchet (read-only, like experiments/harness.py reads `env._current_request`)."""

    index: int
    request_id: str
    tenant: str
    service: str
    sensitivity_class: int
    hybrid_mandatory: bool
    floor: int
    ratcheted_posture: int
    threat_score: float
    tick: int
    load: float
    key_age: float
    key_type: int
    action: int = -1

    @property
    def session(self) -> tuple[str, str]:
        return (self.tenant, self.service)


class EnvCapture:
    """Context manager that remembers the live env by wrapping `SmartKeyNetEnv.reset`. Changes no behaviour."""

    def __init__(self) -> None:
        self.env: SmartKeyNetEnv | None = None
        self._orig: Any = None

    def __enter__(self) -> "EnvCapture":
        cap = self
        orig = SmartKeyNetEnv.reset
        self._orig = orig

        def reset(env_self, *a, **k):  # type: ignore[no-untyped-def]
            cap.env = env_self
            return orig(env_self, *a, **k)

        SmartKeyNetEnv.reset = reset  # type: ignore[method-assign]
        return self

    def __exit__(self, *exc: Any) -> None:
        SmartKeyNetEnv.reset = self._orig  # type: ignore[method-assign]


def _existing_key_type(onehot: Any) -> int:
    for kt in KeyType:
        if onehot[int(kt)] == 1.0:
            return int(kt)
    return _NO_KEY


class DecisionRecorder:
    """Transparent policy wrapper: returns exactly the inner policy's action, appends one `DecisionRecord`."""

    def __init__(self, inner: Any, capture: EnvCapture) -> None:
        self.inner = inner
        self.capture = capture
        self.rows: list[DecisionRecord] = []

    def start_episode(self) -> None:
        self.rows = []

    def act(self, state, mask):  # type: ignore[no-untyped-def]
        action = self.inner.act(state, mask)
        env = self.capture.env
        req = env._current_request
        self.rows.append(
            DecisionRecord(
                index=len(self.rows),
                request_id=str(req["request_id"]),
                tenant=str(req["tenant"]),
                service=str(req["service"]),
                sensitivity_class=int(state["sensitivity_class"]),
                hybrid_mandatory=bool(req["hybrid_mandatory"]),
                floor=int(state["policy_floor"]),
                ratcheted_posture=int(env._policy_table._ratcheted_posture),
                threat_score=float(state["threat_score"]),
                tick=int(env._step_count),
                load=float(state["load"]),
                key_age=float(state["key_age"]),
                key_type=_existing_key_type(state["key_type_onehot"]),
                action=int(action),
            )
        )
        return action


def record_episode(
    policy: Any,
    scenario: str,
    config: dict[str, Any],
    seed: int,
    forecast_provider_factory: Callable[[int | None], Any] | None = None,
) -> tuple[Any, list[DecisionRecord]]:
    """Run one episode through experiments.harness.run_scenario with a recording wrapper; return the harness's
    `ScenarioResult` and the per-decision records (the episode's exogenous sequence plus the policy's actions)."""
    from experiments.harness import run_scenario  # local import: keeps this module light for the DP tests

    with EnvCapture() as cap:
        rec = DecisionRecorder(policy, cap)
        res = run_scenario(rec, scenario, config, seed, forecast_provider_factory=forecast_provider_factory)
    return res, list(rec.rows)


def exogenous_signature(records: list[DecisionRecord]) -> list[tuple]:
    """The action-independent part of an episode: request, class, floor, ratcheted posture, tick, load."""
    return [
        (r.request_id, r.tenant, r.service, r.sensitivity_class, r.floor, r.ratcheted_posture, r.tick, round(r.load, 12))
        for r in records
    ]


# ---------------------------------------------------------------------------
# Exact DP for one session
# ---------------------------------------------------------------------------


def solve_session(decisions: list[DecisionRecord], p: CostParams) -> tuple[list[int], float]:
    """Exact optimum for one session's ordered decisions. State = (key tier or -1, index of the last rekey or -1
    for a cold session). A cold session has age `max_key_age` (REUSE illegal); otherwise age = tick - tick of the
    last rekey. Returns (plan as Action ints, plan value). Ties go to the lower Action integer."""
    n = len(decisions)
    if n == 0:
        return [], 0.0
    ticks = [d.tick for d in decisions]
    layers: list[set[tuple[int, int]]] = [{(_NO_KEY, -1)}]
    trans: list[dict[tuple[int, int], list[tuple[int, float, tuple[int, int]]]]] = []
    for i, d in enumerate(decisions):
        nxt: set[tuple[int, int]] = set()
        tr: dict[tuple[int, int], list[tuple[int, float, tuple[int, int]]]] = {}
        for state in layers[i]:
            k, r = state
            age = p.max_key_age if r < 0 else float(d.tick - ticks[r])
            opts = []
            for a in legal_actions(d.floor, k, age >= p.max_key_age, p.max_key_age):
                c = decision_cost(a, k, age, d.floor, d.load, p)
                ns = state if a == _REUSE else (c["new_key_type"], i)
                opts.append((a, c["reward"], ns))
                nxt.add(ns)
            tr[state] = opts
        trans.append(tr)
        layers.append(nxt)
    value: list[dict[tuple[int, int], float]] = [dict() for _ in range(n + 1)]
    value[n] = {s: 0.0 for s in layers[n]}
    for i in range(n - 1, -1, -1):
        value[i] = {s: max(rw + value[i + 1][ns] for _, rw, ns in opts) for s, opts in trans[i].items()}
    state = (_NO_KEY, -1)
    plan: list[int] = []
    total = 0.0
    for i in range(n):
        best_a, best_v, best_rw, best_ns = -1, float("-inf"), 0.0, state
        for a, rw, ns in trans[i][state]:  # ascending action order -> ties keep the lower Action integer
            v = rw + value[i + 1][ns]
            if v > best_v + _TIE_TOL:
                best_a, best_v, best_rw, best_ns = a, v, rw, ns
        plan.append(best_a)
        total += best_rw
        state = best_ns
    assert abs(total - value[0][(_NO_KEY, -1)]) < 1e-6
    return plan, total


@dataclass
class OraclePlan:
    actions: list[int]
    predicted_reward: float
    per_session: dict[tuple[str, str], dict[str, Any]] = field(default_factory=dict)


def solve_episode(decisions: list[DecisionRecord], p: CostParams) -> OraclePlan:
    """Solve every session, merge the plans back into decision order, return the per-decision action list and the
    predicted total (sum of per-decision rewards; starvation is 0 because the plan defers nothing)."""
    by_session: dict[tuple[str, str], list[DecisionRecord]] = {}
    for d in decisions:
        by_session.setdefault(d.session, []).append(d)
    actions = [-1] * len(decisions)
    per_session: dict[tuple[str, str], dict[str, Any]] = {}
    total = 0.0
    for sess, ds in by_session.items():
        plan, val = solve_session(ds, p)
        for d, a in zip(ds, plan):
            actions[d.index] = a
        per_session[sess] = {"n_decisions": len(ds), "value": val}
        total += val
    assert all(a >= 0 for a in actions)
    return OraclePlan(actions=actions, predicted_reward=total, per_session=per_session)


# ---------------------------------------------------------------------------
# Replay
# ---------------------------------------------------------------------------


class PlanDivergedError(RuntimeError):
    """The replay left the plan: an action was illegal in the env's mask, or the decision is not the planned one."""


class ScriptedPolicy:
    """Replays a plan decision by decision. Before acting it asserts that the planned action is legal in the env's
    mask and that the decision is the planned one (class and floor equal). On any problem it records the decision
    and raises `PlanDivergedError` (`on_problem="raise"`), or records it and from then on acts reuse-first
    (`on_problem="fallback"`, used only to obtain a feasible reward for a pool-coupled episode)."""

    def __init__(
        self,
        actions: list[int],
        expected: list[tuple[int, int]] | None = None,
        on_problem: str = "raise",
    ) -> None:
        if on_problem not in ("raise", "fallback"):
            raise ValueError(on_problem)
        self.actions = list(actions)
        self.expected = expected  # per decision: (sensitivity_class, floor)
        self.on_problem = on_problem
        self.i = 0
        self.problems: list[dict[str, Any]] = []
        self.diverged = False

    def act(self, state, mask):  # type: ignore[no-untyped-def]
        i = self.i
        self.i += 1
        problem = None
        if not self.diverged:
            if i >= len(self.actions):
                problem = "more decisions than planned"
            elif self.expected is not None and (int(state["sensitivity_class"]), int(state["policy_floor"])) != tuple(self.expected[i]):
                problem = f"decision differs from the planned one: got (class, floor)={(int(state['sensitivity_class']), int(state['policy_floor']))}, planned {tuple(self.expected[i])}"
            elif not bool(mask[self.actions[i]]):
                problem = f"planned action {Action(self.actions[i]).name} is illegal under mask {[bool(x) for x in mask]}"
        if problem is not None:
            self.problems.append({"decision": i, "problem": problem})
            if self.on_problem == "raise":
                raise PlanDivergedError(f"decision {i}: {problem}")
            self.diverged = True
        if self.diverged:
            if bool(mask[_REUSE]):
                return Action.REUSE
            for a in Action:
                if bool(mask[int(a)]):
                    return a
            raise ValueError("no legal action in mask")
        return Action(self.actions[i])


# ---------------------------------------------------------------------------
# Cost breakdown of any recorded episode, and a check of the state model
# ---------------------------------------------------------------------------

COMPONENTS = ("latency_cost", "energy_cost", "freshness_bonus", "qkd_cost", "rekey_cost")


def episode_components(records: list[DecisionRecord], p: CostParams) -> dict[str, Any]:
    """Recompute the episode's reward from the recorded decisions with `decision_cost`. Returns summed components
    (costs positive; freshness is a bonus), the summed reward, rekey / hybrid-draw counts and action counts.
    Starvation is not here (it is charged by env.step on deferrals); callers take it from total - reward_sum."""
    sums = {c: 0.0 for c in COMPONENTS}
    reward = 0.0
    rekeys = draws = 0
    counts = {a.name: 0 for a in Action}
    for r in records:
        c = decision_cost(r.action, r.key_type, r.key_age, r.floor, r.load, p)
        for k in COMPONENTS:
            sums[k] += c[k]
        reward += c["reward"]
        rekeys += int(c["is_rekey"])
        draws += int(c["hybrid_draw"])
        counts[Action(r.action).name] += 1
    return {**sums, "reward_sum": reward, "rekeys": rekeys, "hybrid_draws": draws, "action_counts": counts}


def verify_state_model(records: list[DecisionRecord], p: CostParams) -> list[str]:
    """Check the DP's state model against the env's own recorded state for one episode: replaying the recorded actions
    through (tier, tick of last rekey) must reproduce every decision's recorded key tier and key age. Returns the
    list of mismatches (empty = the model matches)."""
    bad: list[str] = []
    sessions: dict[tuple[str, str], tuple[int, int | None]] = {}  # session -> (key tier, tick of last rekey or None)
    for r in records:
        k, last = sessions.get(r.session, (_NO_KEY, None))
        age = p.max_key_age if last is None else float(r.tick - last)
        if k != r.key_type or age != r.key_age:
            bad.append(f"decision {r.index} {r.session}: model (tier={k}, age={age}) vs env (tier={r.key_type}, age={r.key_age})")
        if r.action != _REUSE:
            sessions[r.session] = (resolve_key_type(r.action, k, r.floor), r.tick)
        else:
            sessions[r.session] = (k, last)
    return bad
