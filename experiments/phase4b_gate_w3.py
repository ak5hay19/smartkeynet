"""Phase 4b Gate W3 re-run (S1 + S3) under the real forecaster +
recalibrated floor table. Same methodology as the original Gate W3
sessions (SESSION_LOG.md 2026-08-19/08-24): 3 training seeds (1,4,7)
pooled, 8 eval seeds (900-907), evaluate_multi_seed, StaticThresholdPolicy
tuned via grid_search on total_reward_mean (not the non-discriminating
p99_latency objective)."""
import sys, json
sys.path.insert(0, ".")
import numpy as np

from agents.dqn import DQNAgent, flatten_state, load_dqn_config
from agents.baselines import StaticThresholdPolicy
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


def gate_for_scenario(label, scenario, full_config, checkpoint_fmt):
    factory = replay_provider_factory()
    per_seed = {}
    for seed in SEEDS:
        agent = load_agent(checkpoint_fmt.format(seed=seed), full_config, scenario, factory)
        result = evaluate_multi_seed(GreedyDQNPolicy(agent), scenario, full_config, EVAL_SEEDS, forecast_provider_factory=factory)
        per_seed[seed] = result
        print(f"[{label}] seed={seed} total_reward={result.total_reward_mean:.2f} +/- {result.total_reward_std:.2f}  "
              f"p99={result.p99_latency_mean:.4f}  frr={result.forced_rekey_ratio_mean:.3f} +/- {result.forced_rekey_ratio_std:.3f}  "
              f"floor_viol_total={result.floor_violations_total}")

    pooled_reward = np.mean([r.total_reward_mean for r in per_seed.values()])
    pooled_reward_std = np.std([r.total_reward_mean for r in per_seed.values()])
    pooled_frr = np.mean([r.forced_rekey_ratio_mean for r in per_seed.values()])
    pooled_frr_std = np.std([r.forced_rekey_ratio_mean for r in per_seed.values()])
    total_floor_viol = sum(r.floor_violations_total for r in per_seed.values())
    print(f"[{label}] POOLED (3 seeds): total_reward={pooled_reward:.2f} +/- {pooled_reward_std:.2f} (training-seed std)  "
          f"frr={pooled_frr:.3f} +/- {pooled_frr_std:.3f}  floor_viol_total={total_floor_viol}")

    def threshold_eval_fn(policy):
        r = evaluate_multi_seed(policy, scenario, full_config, EVAL_SEEDS, forecast_provider_factory=factory)
        return r.total_reward_mean

    grid = full_config["baselines"]["static_threshold_grid"]
    scores = {t: threshold_eval_fn(StaticThresholdPolicy(t)) for t in grid}
    best_t = max(scores, key=scores.get)
    best_score = scores[best_t]
    print(f"[{label}] grid scores: {scores}")
    print(f"[{label}] tuned StaticThresholdPolicy t={best_t} total_reward_mean={best_score:.2f}")

    margin = pooled_reward / best_score if best_score != 0 else float("nan")
    verdict = "MET" if pooled_reward > best_score else "NOT MET"
    print(f"[{label}] GATE W3 VERDICT: {verdict}  (DQN {pooled_reward:.2f} vs tuned threshold {best_score:.2f}, "
          f"ratio {margin:.3f}x)")

    return {
        "per_seed": {s: {"total_reward_mean": r.total_reward_mean, "total_reward_std": r.total_reward_std,
                          "forced_rekey_ratio_mean": r.forced_rekey_ratio_mean,
                          "forced_rekey_ratio_std": r.forced_rekey_ratio_std,
                          "floor_violations_total": r.floor_violations_total,
                          "p99_latency_mean": r.p99_latency_mean} for s, r in per_seed.items()},
        "pooled_total_reward_mean": pooled_reward,
        "pooled_total_reward_std": pooled_reward_std,
        "pooled_forced_rekey_ratio_mean": pooled_frr,
        "pooled_forced_rekey_ratio_std": pooled_frr_std,
        "total_floor_violations": total_floor_viol,
        "grid_scores": scores,
        "tuned_threshold": best_t,
        "tuned_threshold_score": best_score,
        "verdict": verdict,
        "margin_ratio": margin,
    }


if __name__ == "__main__":
    default_cfg = load_full_config()
    s3_cfg = load_full_config("configs/scenarios/s3_degradation.yaml")

    results = {}
    results["S1"] = gate_for_scenario("S1", "S1", default_cfg, "checkpoints/dqn_s1_seed{seed}.pt")
    results["S3"] = gate_for_scenario("S3", "S3", s3_cfg, "checkpoints/s3_masked_seed{seed}.pt")

    with open("scratchpad/phase4b_gate_w3_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Saved scratchpad/phase4b_gate_w3_results.json")
