"""Phase 4b S3 masked-vs-soft-reward comparison re-run under the real
forecaster + recalibrated floor table. Same methodology as the
original session (SESSION_LOG.md 2026-08-25): 3 training seeds (1,4,7)
x 8 eval seeds (900-907), checkpoint-averaged, below_floor_rate/
regret_events/forced_rekey_ratio/total_reward."""
import sys, json
sys.path.insert(0, ".")
import numpy as np

from agents.dqn import DQNAgent, flatten_state, load_dqn_config
from env.environment import SmartKeyNetEnv
from experiments.harness import evaluate_multi_seed
from experiments.train import GreedyDQNPolicy, load_full_config
from scratchpad.phase4b_common import replay_provider_factory

EVAL_SEEDS = list(range(900, 908))
SEEDS = [1, 4, 7]


def load_agent(checkpoint_path, full_config, scenario, factory):
    env_config = {**full_config, "scenario": scenario, "seed": 0}
    env = SmartKeyNetEnv(env_config, forecast_provider_factory=factory)
    state, info = env.reset(seed=0)
    has_forecast = full_config.get("use_foresight", "off") != "off"
    state_dim = flatten_state(state, has_forecast).shape[0]
    agent = DQNAgent(state_dim=state_dim, has_forecast=has_forecast, config=load_dqn_config(), seed=0)
    agent.load(checkpoint_path)
    return agent


def summarize(label, full_config, checkpoint_fmt, factory):
    per_seed = {}
    for seed in SEEDS:
        agent = load_agent(checkpoint_fmt.format(seed=seed), full_config, "S3", factory)
        r = evaluate_multi_seed(GreedyDQNPolicy(agent), "S3", full_config, EVAL_SEEDS, forecast_provider_factory=factory)
        per_seed[seed] = r
        print(f"[{label}] seed={seed} p99={r.p99_latency_mean:.4f} reward={r.total_reward_mean:.2f} "
              f"frr={r.forced_rekey_ratio_mean:.3f} regret={r.regret_events_mean:.2f} "
              f"below_floor_rate={r.below_floor_rate_mean:.4f} floor_viol={r.floor_violations_total}")

    def pooled(attr):
        vals = [getattr(r, attr) for r in per_seed.values()]
        return float(np.mean(vals)), float(np.std(vals))

    p99_m, p99_s = pooled("p99_latency_mean")
    rew_m, rew_s = pooled("total_reward_mean")
    frr_m, frr_s = pooled("forced_rekey_ratio_mean")
    regret_m, regret_s = pooled("regret_events_mean")
    bfr_m, bfr_s = pooled("below_floor_rate_mean")
    floor_viol_total = sum(r.floor_violations_total for r in per_seed.values())

    summary = {
        "p99_latency_mean": p99_m, "p99_latency_std": p99_s,
        "total_reward_mean": rew_m, "total_reward_std": rew_s,
        "forced_rekey_ratio_mean": frr_m, "forced_rekey_ratio_std": frr_s,
        "regret_events_mean": regret_m, "regret_events_std": regret_s,
        "below_floor_rate_mean": bfr_m, "below_floor_rate_std": bfr_s,
        "floor_violations_total": floor_viol_total,
        "per_seed": {s: {"p99_latency_mean": r.p99_latency_mean, "total_reward_mean": r.total_reward_mean,
                          "forced_rekey_ratio_mean": r.forced_rekey_ratio_mean,
                          "regret_events_mean": r.regret_events_mean,
                          "below_floor_rate_mean": r.below_floor_rate_mean,
                          "floor_violations_total": r.floor_violations_total} for s, r in per_seed.items()},
    }
    print(f"[{label}] POOLED: reward={rew_m:.2f}+/-{rew_s:.2f}  frr={frr_m:.3f}+/-{frr_s:.3f}  "
          f"regret={regret_m:.2f}+/-{regret_s:.2f}  below_floor_rate={bfr_m:.4f}+/-{bfr_s:.4f}  "
          f"floor_viol_total={floor_viol_total}")
    return summary


if __name__ == "__main__":
    factory = replay_provider_factory()
    s3_cfg = load_full_config("configs/scenarios/s3_degradation.yaml")
    s3_soft_cfg = load_full_config("configs/soft_reward_baseline_s3.yaml")

    masked = summarize("masked", s3_cfg, "checkpoints/s3_masked_seed{seed}.pt", factory)
    soft = summarize("soft_reward", s3_soft_cfg, "checkpoints/s3_soft_reward_seed{seed}.pt", factory)

    with open("scratchpad/phase4b_s3_comparison_results.json", "w") as f:
        json.dump({"masked": masked, "soft_reward": soft}, f, indent=2)
    print("Saved scratchpad/phase4b_s3_comparison_results.json")
