"""Capture helpers for the T16 Item 3 tests (dashboard wiring, defaults byte-identical).

`capture()` records digests of what the dashboard code produces, using ONLY APIs that
already existed before T16. The golden values stored in `tests/golden/t16_dashboard_wiring_golden.json`
were produced by running this very file against the UNMODIFIED code of commit c305bb0
(extracted with `git archive` into a scratch directory, `PYTHONPATH=<that directory>`), so the tests
below compare "identical to before", not "identical to itself":

    PYTHONPATH=<old tree> python tests/t16_wiring_capture.py > golden.json

Not a test module (no `test_` prefix); imported by `tests/test_dashboard_wiring.py`.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

from env.contracts import Action, KeyType, SensitivityClass, ThreatPosture
from env.forecast_provider import MovingAverageForecaster

_REPO = Path(__file__).resolve().parent.parent
_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "pcap_flow_features_fixture.pcap"
_LSTM = _REPO / "checkpoints" / "lstm_threat_forecaster.pt"
_DQN = _REPO / "checkpoints" / "dqn_s1.pt"

# A scripted threat-score schedule: CALM, a short ELEVATED burst, CALM again, a short HIGH burst, CALM.
# After the first burst the ratchet is raised while the instantaneous posture is back to CALM.
SCORE_SCRIPT = [0.1] * 6 + [0.55] * 6 + [0.1] * 12 + [0.9] * 4 + [0.1] * 12


class ScriptedThreatProvider(MovingAverageForecaster):
    """EWMA provider whose threat score follows `SCORE_SCRIPT` (one entry per `update()`)."""

    def __init__(self) -> None:
        super().__init__()
        self._n = 0

    def update(self, observation) -> None:
        super().update(observation)
        self._threat_score = SCORE_SCRIPT[self._n % len(SCORE_SCRIPT)]
        self._n += 1


def scripted_factory(_seed):
    return ScriptedThreatProvider()


def digest(obj) -> str:
    return hashlib.sha256(repr(obj).encode()).hexdigest()


def trace_old_fields(trace) -> tuple:
    """Every `DecisionTrace` field that existed before T16, as plain comparable values."""
    return (
        trace.threat_score,
        trace.threat_source,
        None if trace.posture_probs is None else sorted(trace.posture_probs.items()),
        trace.resolved_posture.name,
        trace.sensitivity_class.name,
        (trace.floor_cell[0].name, trace.floor_cell[1].name),
        trace.floor.name,
        sorted((k[0].name, k[1].name, v.name) for k, v in trace.floor_table.items()),
        [(e.action.name, e.legal, e.reason) for e in trace.mask],
        [(c.action.name, c.latency, c.energy, c.chosen) for c in trace.costs],
        trace.cost_note,
        trace.chosen_action.name,
        trace.final_text,
    )


def scripted_traces(n: int = 60, seed: int = 900, extra_config: dict | None = None):
    """Real `explain_decision_from_env` traces from an S1 episode driven by the scripted provider."""
    from agents.baselines import StaticThresholdPolicy
    from dashboard.explain import explain_decision_from_env
    from env.environment import SmartKeyNetEnv
    from experiments.train import load_full_config

    config = load_full_config(_REPO / "configs" / "default.yaml")
    config["max_steps"] = n
    config.update(extra_config or {})
    env = SmartKeyNetEnv(config, forecast_provider_factory=scripted_factory)
    state, info = env.reset(seed=seed)
    policy = StaticThresholdPolicy(pool_fill_threshold=0.5)
    out, truncated = [], False
    while not truncated and len(out) < n:
        chosen = policy.act(state, info["action_mask"])
        out.append(explain_decision_from_env(env, state, chosen))
        state, _r, _t, truncated, info = env.step(chosen)
    return out


def _explain_block() -> dict:
    from dashboard.render_explain import render_trace_html

    traces = scripted_traces()
    return {
        "fields": [digest(trace_old_fields(t)) for t in traces],
        "html": [hashlib.sha256(render_trace_html(t).encode()).hexdigest() for t in traces],
    }


def _explain_real_block() -> dict | None:
    if not _LSTM.exists():
        return None
    from dashboard.render_explain import render_trace_html
    from dashboard.render_explain_demo import collect_real_traces

    traces = collect_real_traces(seed=0, max_steps=40)
    return {
        "fields": [digest(trace_old_fields(t)) for t in traces],
        "html": [hashlib.sha256(render_trace_html(t).encode()).hexdigest() for t in traces],
    }


def _living_block() -> dict:
    from dashboard.render_living_system_demo import collect_real_episode

    ep = collect_real_episode(
        seed=3, max_steps=60, scenario_config_path=_REPO / "configs" / "default.yaml", forecast_provider_factory=scripted_factory
    )
    return {
        "postures": digest([p.name for p in ep.posture_by_index]),
        "decisions": digest(
            [(d.step, d.tenant, d.service, d.sensitivity_class.name, d.action.name, d.served_tier.name) for d in ep.decisions]
        ),
        "pool_fill": digest(ep.pool_fill_by_index),
    }


def _migration_block() -> dict:
    from agents.baselines import StaticThresholdPolicy
    from dashboard.render_migration_wave_demo import _SCENARIO_CONFIG_PATH, _run_real_episode
    from experiments.train import load_full_config

    config = load_full_config(_SCENARIO_CONFIG_PATH)
    config["max_steps"] = 60
    decisions, trajectory = _run_real_episode(StaticThresholdPolicy(pool_fill_threshold=0.5), config, 5, scripted_factory)
    return {
        "decisions": digest(
            [(d.step, d.tenant, d.service, d.sensitivity_class, d.posture.name, d.floor.name, str(d.served_tier)) for d in decisions]
        ),
        "trajectory": digest([(p.step, p.pool_fill) for p in trajectory]),
    }


def _attribution_block() -> str:
    import itertools

    from dashboard.render_migration_wave import FloorObservation, attribute_floor_change

    classes = list(SensitivityClass)
    out = []
    for old, new in itertools.product(classes, classes):
        for bp, ap in itertools.product(ThreatPosture, ThreatPosture):
            for bf, af in itertools.product(Action, Action):
                if int(bf) > 2 or int(af) > 2:
                    continue
                before = FloorObservation(10, "t", "auth", old, bp, bf, KeyType(int(bf)))
                after = FloorObservation(20, "t", "auth", new, ap, af, KeyType(int(af)))
                out.append(attribute_floor_change(event_step=15, old_sensitivity_class=old, new_sensitivity_class=new, before=before, after=after))
    for old, new in itertools.product(classes, classes):
        obs = FloorObservation(10, "t", "auth", old, ThreatPosture.CALM, Action.SERVE_PQC, KeyType.PQC)
        out.append(attribute_floor_change(event_step=15, old_sensitivity_class=old, new_sensitivity_class=new, before=None, after=obs))
        out.append(attribute_floor_change(event_step=15, old_sensitivity_class=old, new_sensitivity_class=new, before=obs, after=None))
    return digest(out)


def _upload_block() -> list | None:
    if shutil.which("tshark") is None or not (_LSTM.exists() and _DQN.exists()):
        return None
    from dashboard.upload_demo import run_pcap_upload_demo

    r = run_pcap_upload_demo(_FIXTURE.read_bytes(), "fixture.pcap", max_decisions=10)
    return [
        digest(
            (
                d.decision_num, d.demo_tenant, d.demo_service, d.demo_sensitivity_class, d.pcap_flow_index,
                d.pcap_flow_proto, d.pcap_flow_service, d.threat_score, d.posture, d.floor,
                d.legal_actions, d.chosen_action, d.final_text,
            )
        )
        for d in r.decisions
    ]


def capture() -> dict:
    return {
        "explain_scripted": _explain_block(),
        "explain_real": _explain_real_block(),
        "living": _living_block(),
        "migration": _migration_block(),
        "attribution": _attribution_block(),
        "upload": _upload_block(),
    }


if __name__ == "__main__":
    import dashboard.explain as _x

    print(f"# repo tree used: {Path(_x.__file__).resolve().parent.parent}", file=sys.stderr)
    print(json.dumps(capture(), indent=1))
