"""Phase 4b S6 migration-wave re-check under the real forecaster +
newly-retrained S1 checkpoint. Reuses dashboard/render_migration_wave*.py's
real attribution machinery (attribute_floor_change, _real_pre_migration_classes,
_build_event_view) rather than reimplementing it -- only the episode-running
and policy-loading steps are swapped to inject the real RTIoT2022ReplayProvider
(matching S1's own training forecaster) via forecast_provider_factory.
Does NOT regenerate any dashboard HTML (out of scope this session, per
instruction) -- prints the real per-event attribution only."""
import sys, json
sys.path.insert(0, ".")
import numpy as np
import dataclasses

from agents.dqn import DQNAgent, flatten_state, load_dqn_config
from dashboard.render_migration_wave import attribute_floor_change
from dashboard.render_migration_wave_demo import (
    _RawDecision, _real_pre_migration_classes, _to_floor_observation, _build_event_view,
)
from env.contracts import Action, ThreatPosture
from env.environment import SmartKeyNetEnv
from experiments.train import GreedyDQNPolicy, load_full_config
from scratchpad.phase4b_common import replay_provider_factory

CHECKPOINT_PATH = "checkpoints/dqn_s1.pt"
SEED = 900
MAX_STEPS = 250


def load_masked_policy(config, factory):
    has_forecast = config.get("use_foresight", "off") != "off"
    env = SmartKeyNetEnv({**config, "seed": 0}, forecast_provider_factory=factory)
    state, _info = env.reset(seed=0)
    state_dim = flatten_state(state, has_forecast).shape[0]
    agent = DQNAgent(state_dim=state_dim, has_forecast=has_forecast, config=load_dqn_config())
    agent.load(CHECKPOINT_PATH)
    return GreedyDQNPolicy(agent)


def run_real_episode(policy, config, seed, factory):
    env = SmartKeyNetEnv(config, forecast_provider_factory=factory)
    state, info = env.reset(seed=seed)
    decisions = []
    truncated = False
    while not truncated:
        mask = info["action_mask"]
        action = policy.act(state, mask)
        request = env._current_request
        tenant, service = request["tenant"], request["service"]
        floor = Action(state["policy_floor"])
        session = env._sessions[(tenant, service)]
        served_tier = env._resulting_key_type(action, session, floor)
        if env._forecaster is None:
            posture = ThreatPosture.CALM
        else:
            probs = env._forecaster.get_threat_forecast().posture_probs
            posture = ThreatPosture(int(np.argmax(probs)))
        decisions.append(_RawDecision(
            step=env._step_count, tenant=tenant, service=service,
            sensitivity_class=int(request["sensitivity_class"]), posture=posture,
            floor=floor, served_tier=served_tier,
        ))
        state, _reward, _terminated, truncated, info = env.step(action)
    return decisions


if __name__ == "__main__":
    factory = replay_provider_factory()
    config = load_full_config("configs/scenarios/s6_migration.yaml")
    config["max_steps"] = MAX_STEPS
    assert config.get("train_eligible", True) is False

    pre_migration_classes = _real_pre_migration_classes(config)
    policy = load_masked_policy(config, factory)
    decisions = run_real_episode(policy, config, SEED, factory)

    results = []
    for event in config["migration_schedule"]:
        view = _build_event_view(event, decisions, pre_migration_classes)
        print(f"step={view.step} tenant={view.tenant_id} {view.old_sensitivity_class.name}->{view.new_sensitivity_class.name} "
              f"attribution={view.attribution}")
        print(f"  note: {view.attribution_note}")
        if view.before:
            print(f"  before: step={view.before.step} floor={view.before.floor.name} posture={view.before.posture.name}")
        if view.after:
            print(f"  after:  step={view.after.step} floor={view.after.floor.name} posture={view.after.posture.name}")
        results.append({
            "step": view.step, "tenant": view.tenant_id,
            "old_class": view.old_sensitivity_class.name, "new_class": view.new_sensitivity_class.name,
            "attribution": view.attribution, "note": view.attribution_note,
            "before_floor": view.before.floor.name if view.before else None,
            "before_posture": view.before.posture.name if view.before else None,
            "after_floor": view.after.floor.name if view.after else None,
            "after_posture": view.after.posture.name if view.after else None,
        })

    # posture spread over the whole episode -- real finding, not assumed
    postures = [d.posture.name for d in decisions]
    from collections import Counter
    print(f"Posture distribution over {len(decisions)} decisions: {Counter(postures)}")

    with open("scratchpad/phase4b_s6_results.json", "w") as f:
        json.dump({"events": results, "posture_distribution": dict(Counter(postures))}, f, indent=2)
    print("Saved scratchpad/phase4b_s6_results.json")
