"""Phase 4b S5 dose-response sweep re-run under the real forecaster.

Uses bare LSTMForecastProvider (NOT RTIoT2022ReplayProvider) as the
attackable base/shadow provider -- see phase4b_common.py's module
docstring for why (the replay provider ignores
observation["threat_features"], the only channel AttackingForecastProvider
can shape; S2's own scripted threat_schedule also depends on that same
channel).

Methodology matches the original session (SESSION_LOG.md 2026-08-26):
11 evenly-spaced alphas (0.0-1.0), 5 eval seeds (900-904), masked DQN
vs soft-reward baseline on S2, each evaluated frozen (GreedyDQNPolicy)
in its own real, appropriate S2 config."""
import sys, json
sys.path.insert(0, ".")

from agents.dqn import DQNAgent, flatten_state, load_dqn_config
from env.environment import SmartKeyNetEnv
from experiments.harness import evaluate_attack_multi_seed
from experiments.train import GreedyDQNPolicy, load_full_config
from scratchpad.phase4b_common import lstm_provider_factory

ALPHAS = [round(i * 0.1, 1) for i in range(11)]
EVAL_SEEDS = list(range(900, 905))


def load_agent(checkpoint_path, full_config, scenario):
    env_config = {**full_config, "scenario": scenario, "seed": 0}
    env = SmartKeyNetEnv(env_config)
    state, info = env.reset(seed=0)
    has_forecast = full_config.get("use_foresight", "off") != "off"
    state_dim = flatten_state(state, has_forecast).shape[0]
    agent = DQNAgent(state_dim=state_dim, has_forecast=has_forecast, config=load_dqn_config(), seed=0)
    agent.load(checkpoint_path)
    return agent


if __name__ == "__main__":
    s2_cfg = load_full_config("configs/scenarios/s2_hndl.yaml")
    s2_soft_cfg = load_full_config("configs/soft_reward_baseline_s2.yaml")

    masked_agent = load_agent("checkpoints/dqn_s2.pt", s2_cfg, "S2")
    soft_agent = load_agent("checkpoints/soft_reward_baseline_s2.pt", s2_soft_cfg, "S2")

    masked_policy = GreedyDQNPolicy(masked_agent)
    soft_policy = GreedyDQNPolicy(soft_agent)

    results = {"masked": {}, "soft_reward": {}}
    for alpha in ALPHAS:
        base_factory = lstm_provider_factory()
        shadow_factory = lstm_provider_factory()
        r_masked = evaluate_attack_multi_seed(
            masked_policy, "S2", s2_cfg, EVAL_SEEDS, alpha,
            base_provider_factory=base_factory, shadow_provider_factory=shadow_factory,
        )
        base_factory2 = lstm_provider_factory()
        shadow_factory2 = lstm_provider_factory()
        r_soft = evaluate_attack_multi_seed(
            soft_policy, "S2", s2_soft_cfg, EVAL_SEEDS, alpha,
            base_provider_factory=base_factory2, shadow_provider_factory=shadow_factory2,
        )
        results["masked"][alpha] = {
            "below_floor_rate_true_mean": r_masked.below_floor_rate_true_mean,
            "below_floor_rate_true_std": r_masked.below_floor_rate_true_std,
            "total_reward_mean": r_masked.total_reward_mean,
        }
        results["soft_reward"][alpha] = {
            "below_floor_rate_true_mean": r_soft.below_floor_rate_true_mean,
            "below_floor_rate_true_std": r_soft.below_floor_rate_true_std,
            "total_reward_mean": r_soft.total_reward_mean,
        }
        print(f"alpha={alpha:.1f}  masked V(pi)={r_masked.below_floor_rate_true_mean:.4f}+/-{r_masked.below_floor_rate_true_std:.4f}  "
              f"soft V(pi)={r_soft.below_floor_rate_true_mean:.4f}+/-{r_soft.below_floor_rate_true_std:.4f}")

    with open("scratchpad/phase4b_s5_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Saved scratchpad/phase4b_s5_results.json")
