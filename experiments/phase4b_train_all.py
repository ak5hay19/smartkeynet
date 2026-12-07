"""Phase 4b retraining campaign -- NOT COMMITTED (scratchpad convention).

Retrains masked DQN + soft-reward baseline for S1, S2, S3 under the
real forecaster + recalibrated floor table (see phase4b_common.py's
docstring for the S1/S3-vs-S2 forecaster-choice reasoning).

Methodology (matching original Gate W3 / S3-comparison sessions,
per SESSION_LOG.md 2026-08-19/08-24/08-25):
  S1, S3: 3 training seeds (1, 4, 7) x 75,000 steps each, eval
          snapshots suppressed during training (eval_every=total_steps,
          only the final checkpoint matters -- same choice the S3
          comparison session made).
  S2:     1 seed (0) x 25,000 steps (config default) -- S2 never
          stressed the pool even under the old forecaster, and (per
          this session's finding) LSTMForecastProvider is the correct
          forecaster for S2 specifically (see phase4b_common.py).

Checkpoint naming: per-seed files for S1/S3 (mirrors the existing
`s3_masked_seed{N}.pt` convention this repo already established), plus
one canonical `dqn_s1.pt` (seed=1, arbitrary but documented) for
dashboard/S6 scripts that expect a single S1 checkpoint path -- same
role the pre-existing `checkpoints/dqn_s1.pt` already played.
"""
import sys, time, json
sys.path.insert(0, ".")

from experiments.train import train, train_soft_reward_baseline, load_full_config
from scratchpad.phase4b_common import replay_provider_factory, lstm_provider_factory

S1_S3_SEEDS = [1, 4, 7]
S1_S3_STEPS = 75_000
S2_STEPS = 25_000

log = {}


def run_one(label, fn, full_config, scenario, seed, total_steps, checkpoint_path, factory):
    t0 = time.time()
    overrides = {
        "total_steps": total_steps,
        "eval_every": total_steps,  # suppress mid-run snapshots, matches S3-comparison session's choice
        "seed": seed,
        "checkpoint_path": checkpoint_path,
    }
    agent, record = fn(full_config, training_overrides=overrides, scenario=scenario, forecast_provider_factory=factory)
    dt = time.time() - t0
    entry = {
        "checkpoint": checkpoint_path,
        "seconds": round(dt, 1),
        "reward_window_avgs": record.reward_window_avgs,
    }
    log[label] = entry
    print(f"[{label}] done in {dt:.1f}s -> {checkpoint_path} | reward_window_avgs={record.reward_window_avgs}")
    with open("scratchpad/phase4b_train_log.json", "w") as f:
        json.dump(log, f, indent=2)


if __name__ == "__main__":
    replay_factory = replay_provider_factory()
    lstm_factory_zeroarg = lstm_provider_factory()
    lstm_factory = lambda seed: lstm_factory_zeroarg()  # match forecast_provider_factory(episode_seed) shape

    default_cfg = load_full_config()
    s3_cfg = load_full_config("configs/scenarios/s3_degradation.yaml")
    s3_soft_cfg = load_full_config("configs/soft_reward_baseline_s3.yaml")
    s1_soft_cfg = load_full_config("configs/soft_reward_baseline.yaml")
    s2_cfg = load_full_config("configs/scenarios/s2_hndl.yaml")
    s2_soft_cfg = load_full_config("configs/soft_reward_baseline_s2.yaml")

    # --- S1, masked + soft-reward, 3 seeds x 75k, RTIoT2022ReplayProvider ---
    for seed in S1_S3_SEEDS:
        run_one(f"s1_masked_seed{seed}", train, default_cfg, "S1", seed, S1_S3_STEPS,
                f"checkpoints/dqn_s1_seed{seed}.pt", replay_factory)
        run_one(f"s1_soft_seed{seed}", train_soft_reward_baseline, s1_soft_cfg, "S1", seed, S1_S3_STEPS,
                f"checkpoints/soft_reward_s1_seed{seed}.pt", replay_factory)

    # --- S3, masked + soft-reward, 3 seeds x 75k, RTIoT2022ReplayProvider ---
    for seed in S1_S3_SEEDS:
        run_one(f"s3_masked_seed{seed}", train, s3_cfg, "S3", seed, S1_S3_STEPS,
                f"checkpoints/s3_masked_seed{seed}.pt", replay_factory)
        run_one(f"s3_soft_seed{seed}", train_soft_reward_baseline, s3_soft_cfg, "S3", seed, S1_S3_STEPS,
                f"checkpoints/s3_soft_reward_seed{seed}.pt", replay_factory)

    # --- S2, masked + soft-reward, 1 seed x 25k, bare LSTMForecastProvider ---
    run_one("s2_masked", train, s2_cfg, "S2", 0, S2_STEPS,
            "checkpoints/dqn_s2.pt", lstm_factory)
    run_one("s2_soft", train_soft_reward_baseline, s2_soft_cfg, "S2", 0, S2_STEPS,
            "checkpoints/soft_reward_baseline_s2.pt", lstm_factory)

    import shutil
    shutil.copyfile("checkpoints/dqn_s1_seed1.pt", "checkpoints/dqn_s1.pt")
    print("Canonical checkpoints/dqn_s1.pt <- seed=1 (for S6/dashboard scripts expecting a single S1 checkpoint)")

    print("ALL DONE")
