"""T16 Item 3: the dashboard reads the active floor table and posture rule from the env, and shows the
ratcheted posture next to the floor. Defaults must be byte-identical to the code before this change.

"Before" = golden digests in `tests/golden/t16_dashboard_wiring_golden.json`, produced by running
`tests/t16_wiring_capture.py` on the UNMODIFIED code of commit c305bb0 (via `git archive`). The ratcheted-posture
label is the only intended addition to the HTML; the tests remove exactly that label and compare the rest.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import shutil
from pathlib import Path

import pytest

import t16_wiring_capture as cap
from dashboard.explain import explain_decision
from dashboard.render_explain import render_trace_html
from dashboard.render_migration_wave import FloorObservation, _calm_floor, _obs_stat_html, attribute_floor_change
from dashboard.render_national_backbone import _obs_stat
from dashboard.render_upload import _decision_row_html
from dashboard.upload_demo import DecisionRow
from env.contracts import Action, KeyType, SensitivityClass, ThreatPosture
from env.environment import SmartKeyNetEnv
from env.masking import _PLACEHOLDER_FLOOR_TABLE, PolicyTable, load_floor_table
from experiments.train import load_full_config

_REPO = Path(__file__).resolve().parent.parent
GOLDEN = json.loads((Path(__file__).resolve().parent / "golden" / "t16_dashboard_wiring_golden.json").read_text())

requires_real = pytest.mark.skipif(
    not (cap._LSTM.exists() and cap._DQN.exists()), reason="lstm_threat_forecaster.pt / dqn_s1.pt not present"
)
requires_tshark = pytest.mark.skipif(shutil.which("tshark") is None, reason="tshark not found on PATH")

_NOTE_RE = re.compile(r'\n          <div class="floor-posture-note"[^>]*>.*?</div>')


def _strip_note(html: str) -> str:
    return _NOTE_RE.sub("", html)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


@pytest.fixture(scope="module")
def scripted_traces():
    return cap.scripted_traces()


# ---------------------------------------------------------------------------
# defaults identical to the pre-change code
# ---------------------------------------------------------------------------


def test_explain_old_fields_identical_to_pre_change(scripted_traces):
    assert [cap.digest(cap.trace_old_fields(t)) for t in scripted_traces] == GOLDEN["explain_scripted"]["fields"]


def test_explain_html_identical_except_the_new_label(scripted_traces):
    assert [_sha(_strip_note(render_trace_html(t))) for t in scripted_traces] == GOLDEN["explain_scripted"]["html"]


def test_label_shown_exactly_when_ratcheted_posture_differs(scripted_traces):
    differing = 0
    for t in scripted_traces:
        html = render_trace_html(t)
        has_label = "floor-posture-note" in html
        assert has_label == (t.ratcheted_posture != t.resolved_posture)
        if has_label:
            differing += 1
            assert f"posture now: {t.resolved_posture.name}" in html
            assert f"floor set at: {t.ratcheted_posture.name}" in html
        else:
            assert _strip_note(html) == html
    assert differing > 0  # the scripted run does raise the ratchet while the posture is back at CALM


@requires_real
def test_explain_real_lstm_episode_identical_to_pre_change():
    from dashboard.render_explain_demo import collect_real_traces

    golden = GOLDEN["explain_real"]
    traces = collect_real_traces(seed=0, max_steps=40)
    assert [cap.digest(cap.trace_old_fields(t)) for t in traces] == golden["fields"]
    assert [_sha(_strip_note(render_trace_html(t))) for t in traces] == golden["html"]


@requires_real
def test_living_system_episode_identical_to_pre_change():
    assert cap._living_block() == GOLDEN["living"]


def test_migration_wave_episode_identical_to_pre_change():
    assert cap._migration_block() == GOLDEN["migration"]


def test_attribute_floor_change_default_identical_to_pre_change():
    assert cap._attribution_block() == GOLDEN["attribution"]


@requires_tshark
@requires_real
def test_upload_demo_rows_identical_to_pre_change():
    assert cap._upload_block() == GOLDEN["upload"]


# ---------------------------------------------------------------------------
# the env records exactly what the floor used
# ---------------------------------------------------------------------------


def test_env_floor_matches_the_ratcheted_posture_cell_every_decision():
    from agents.baselines import StaticThresholdPolicy

    config = load_full_config(_REPO / "configs" / "default.yaml")
    config["max_steps"] = 60
    env = SmartKeyNetEnv(config, forecast_provider_factory=cap.scripted_factory)
    state, info = env.reset(seed=900)
    policy = StaticThresholdPolicy(pool_fill_threshold=0.5)
    truncated, n = False, 0
    while not truncated and n < 60:
        sc = SensitivityClass(env._current_request["sensitivity_class"])
        assert int(env.last_floor_posture) == max(int(env.last_posture), int(env._policy_table.ratcheted_posture))
        assert env.floor_table[(sc, env.last_floor_posture)] == Action(state["policy_floor"])
        state, _r, _t, truncated, info = env.step(policy.act(state, info["action_mask"]))
        n += 1


def test_policy_table_ratcheted_posture_property():
    pt = PolicyTable()
    assert pt.ratcheted_posture == ThreatPosture.CALM
    pt.ratchet_up(ThreatPosture.ELEVATED)
    pt.ratchet_up(ThreatPosture.CALM)  # never lowers
    assert pt.ratcheted_posture == ThreatPosture.ELEVATED


# ---------------------------------------------------------------------------
# with a configured floor table / posture rule the dashboard reflects it
# ---------------------------------------------------------------------------


def test_explain_shows_the_configured_floor_table():
    path = "configs/floor_tables/mosca_table.yaml"
    mosca = load_floor_table(path)[0]
    assert mosca[(SensitivityClass.S2, ThreatPosture.HIGH)] != _PLACEHOLDER_FLOOR_TABLE[(SensitivityClass.S2, ThreatPosture.HIGH)]
    traces = cap.scripted_traces(n=40, extra_config={"floor_table_path": path})
    for t in traces:
        assert t.floor_table == mosca
        assert t.floor_table != _PLACEHOLDER_FLOOR_TABLE
        assert t.floor == mosca[(t.sensitivity_class, t.ratcheted_posture)]
        assert render_trace_html(t).count("floor-cell") >= 12  # the rendered grid is the configured table


def test_explain_shows_the_configured_posture_rule():
    # scripted score 0.55: argmax -> ELEVATED (nearest anchor 0.5); high_0.40 rule -> HIGH
    rule = {"elevated_threshold": 0.25, "high_threshold": 0.40}
    default = cap.scripted_traces(n=40)
    ruled = cap.scripted_traces(n=40, extra_config={"posture_rule": rule})
    seg = [i for i, t in enumerate(default) if abs(t.threat_score - 0.55) < 1e-9]
    assert seg, "the scripted run must contain the 0.55 segment"
    assert all(default[i].resolved_posture == ThreatPosture.ELEVATED for i in seg)
    assert all(ruled[i].resolved_posture == ThreatPosture.HIGH for i in seg)
    assert all(ruled[i].ratcheted_posture == ThreatPosture.HIGH for i in seg)
    # no decision-affecting change from reading the posture: same episode with and without explaining
    # (the rule has a rise trigger, whose history a second `.posture()` call would corrupt)
    rise_rule = {**rule, "rise_trigger": {"min_score": 0.25, "lookback": 3, "delta": 0.15, "escalate_to": "HIGH"}}

    def floors(explain: bool):
        from agents.baselines import StaticThresholdPolicy
        from dashboard.explain import explain_decision_from_env

        config = load_full_config(_REPO / "configs" / "default.yaml")
        config["max_steps"] = 40
        config["posture_rule"] = copy.deepcopy(rise_rule)
        env = SmartKeyNetEnv(config, forecast_provider_factory=cap.scripted_factory)
        state, info = env.reset(seed=900)
        policy, out, truncated = StaticThresholdPolicy(pool_fill_threshold=0.5), [], False
        while not truncated and len(out) < 40:
            chosen = policy.act(state, info["action_mask"])
            if explain:
                explain_decision_from_env(env, state, chosen)
            out.append((state["policy_floor"], int(env.last_posture), int(chosen)))
            state, _r, _t, truncated, info = env.step(chosen)
        return out

    assert floors(explain=True) == floors(explain=False)


def test_explain_decision_defaults_and_overrides_without_env():
    kwargs = dict(
        request={"request_id": "r", "step": 0, "tenant": "t", "service": "auth", "sensitivity_class": 1, "pqc_capable": True, "hybrid_mandatory": False},
        threat_score=0.5,
        threat_source="test",
        posture_probs=[0.1, 0.8, 0.1],
        floor=Action.SERVE_PQC,
        key_age=0.0,
        max_key_age=10.0,
        pool_can_draw=True,
        key_type_onehot=[0.0, 0.0, 0.0],
        chosen_action=Action.SERVE_PQC,
    )
    base = explain_decision(**kwargs)
    assert base.resolved_posture == ThreatPosture.ELEVATED  # argmax
    assert base.floor_table == _PLACEHOLDER_FLOOR_TABLE
    assert base.ratcheted_posture is None
    custom = dict(_PLACEHOLDER_FLOOR_TABLE)
    custom[(SensitivityClass.S1, ThreatPosture.ELEVATED)] = Action.SERVE_HYBRID
    over = explain_decision(**kwargs, floor_table=custom, resolved_posture=ThreatPosture.HIGH, ratcheted_posture=ThreatPosture.HIGH)
    assert over.floor_table[(SensitivityClass.S1, ThreatPosture.ELEVATED)] == Action.SERVE_HYBRID
    assert over.resolved_posture == ThreatPosture.HIGH and over.ratcheted_posture == ThreatPosture.HIGH


# ---------------------------------------------------------------------------
# migration wave / national backbone / upload row
# ---------------------------------------------------------------------------


def test_calm_floor_default_and_custom_table():
    for c in SensitivityClass:
        assert _calm_floor(c) == _PLACEHOLDER_FLOOR_TABLE[(c, ThreatPosture.CALM)]
    custom = dict(_PLACEHOLDER_FLOOR_TABLE)
    custom[(SensitivityClass.S1, ThreatPosture.CALM)] = Action.SERVE_HYBRID
    assert _calm_floor(SensitivityClass.S1, custom) == Action.SERVE_HYBRID
    assert _calm_floor(SensitivityClass.S1) == Action.SERVE_CLASSICAL


def test_attribution_note_follows_the_given_floor_table():
    before = FloorObservation(10, "t", "auth", SensitivityClass.S1, ThreatPosture.ELEVATED, Action.SERVE_PQC, KeyType.PQC)
    after = FloorObservation(20, "t", "auth", SensitivityClass.S2, ThreatPosture.ELEVATED, Action.SERVE_HYBRID, KeyType.HYBRID)
    kw = dict(event_step=15, old_sensitivity_class=SensitivityClass.S1, new_sensitivity_class=SensitivityClass.S2, before=before, after=after)
    default = attribute_floor_change(**kw)
    assert default == attribute_floor_change(**kw, floor_table=None)
    assert "already above" in default[1]  # S1/CALM is SERVE_CLASSICAL in the built-in table
    raised = dict(_PLACEHOLDER_FLOOR_TABLE)
    raised[(SensitivityClass.S1, ThreatPosture.CALM)] = Action.SERVE_PQC
    assert "already above" not in attribute_floor_change(**kw, floor_table=raised)[1]


def test_floor_stat_label_only_when_ratcheted_posture_differs():
    same = FloorObservation(10, "t", "auth", SensitivityClass.S1, ThreatPosture.CALM, Action.SERVE_CLASSICAL, KeyType.CLASSICAL)
    none_recorded = FloorObservation(10, "t", "auth", SensitivityClass.S1, ThreatPosture.CALM, Action.SERVE_PQC, KeyType.PQC)
    differs = FloorObservation(10, "t", "auth", SensitivityClass.S1, ThreatPosture.CALM, Action.SERVE_PQC, KeyType.PQC, floor_posture=ThreatPosture.ELEVATED)
    equal = FloorObservation(
        10, "t", "auth", SensitivityClass.S1, ThreatPosture.CALM, Action.SERVE_CLASSICAL, KeyType.CLASSICAL, floor_posture=ThreatPosture.CALM
    )
    for render in (lambda o: _obs_stat_html("x", o), lambda o: _obs_stat("x", o)):
        assert "floor set at" not in render(same)
        assert "floor set at" not in render(none_recorded)
        assert render(equal) == render(same)
        assert "floor set at ELEVATED (ratcheted)" in render(differs)
        assert "CALM" in render(differs)  # the existing posture field is still shown


def test_upload_row_label_only_when_ratcheted_posture_differs():
    base = dict(
        decision_num=1, demo_tenant="t", demo_service="auth", demo_sensitivity_class="S1", pcap_flow_index=0,
        pcap_flow_proto="tcp", pcap_flow_service="http", threat_score=0.1, posture="CALM", floor="SERVE_PQC",
        legal_actions=("SERVE_PQC",), chosen_action="SERVE_PQC", final_text="x",
    )
    plain = _decision_row_html(DecisionRow(**base))
    assert "floor set at" not in plain
    assert _decision_row_html(DecisionRow(**base, floor_posture="")) == plain
    assert _decision_row_html(DecisionRow(**base, floor_posture="CALM")) == plain
    shown = _decision_row_html(DecisionRow(**base, floor_posture="ELEVATED"))
    assert "floor set at ELEVATED (ratcheted)" in shown
    assert "<td>CALM" in shown  # the existing posture field is kept
