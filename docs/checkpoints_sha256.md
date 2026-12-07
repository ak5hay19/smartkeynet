# Checkpoint SHA-256 list

Hashes of the 26 files in the local, gitignored `checkpoints/` folder, computed on 2026-12-07 on the development laptop (Windows, SHA-256 over the raw bytes). Machine-checkable form: [`checkpoints_sha256.txt`](./checkpoints_sha256.txt) (`sha256sum` format; from the repo root run `sha256sum -c docs/checkpoints_sha256.txt`).

The checkpoints themselves are not in git (`.gitignore` has `*.pt`, and one line for `checkpoints/lstm_threat_forecaster.train_report.json`). Publishing them (for example as a GitHub release) is **not done** and is the user's decision.

The **Role** column is taken only from what `README.md` ("DQN checkpoints" table, "What each panel/demo needs" table), `docs/baselines_remeasured.md` and `docs/s5_attacked_floor_check.md` say about the file; the source is quoted in each row.

| File | Bytes | SHA-256 | Role |
|---|---|---|---|
| `dqn_s1.pt` | 343677 | `bd36aaa44620655eb165f80986c4b0ac4b8b309247c3f8b8cdb1c23478961c73` | canonical S1 checkpoint, "= seed 1" (README "DQN checkpoints" table); needed by Living System (trained-DQN cards), Migration Wave, National Backbone, Posture Validation, /upload, /capture (README "What each panel/demo needs" table) |
| `dqn_s1_seed1.pt` | 343677 | `bd36aaa44620655eb165f80986c4b0ac4b8b309247c3f8b8cdb1c23478961c73` | S1 masked DQN, training seed 1, RTIoT2022ReplayProvider, 75,000 steps (README "DQN checkpoints" table) |
| `dqn_s1_seed4.pt` | 343677 | `deab5ed8dc212ddf8d6ca6160b955c708f05e85a9f3fb9ff49b5a9f7106357db` | S1 masked DQN, training seed 4, RTIoT2022ReplayProvider, 75,000 steps (README "DQN checkpoints" table) |
| `dqn_s1_seed7.pt` | 343677 | `a4e1ffa77edda7bdf94a71ed73ceff58e17801828fa02d1f44d7cdc76c0ba862` | S1 masked DQN, training seed 7, RTIoT2022ReplayProvider, 75,000 steps (README "DQN checkpoints" table) |
| `dqn_s1_spike_seed1.pt` | 343893 | `9a27d84260388af6fdb48d0c8cfe4fdd9671466983830517c91b97ef9d1be692` | not referenced in README or docs |
| `dqn_s1_spike_sweep_0.pt` | 343965 | `7f12e5b37d3ab83331047a34969479f17a7659e3d624dc7d83ae296501affceb` | not referenced in README or docs |
| `dqn_s1_spike_sweep_1.pt` | 343965 | `0adf51d5628a4be3b91d0be658d691513e974f7393c984c248479b6794535a75` | not referenced in README or docs |
| `dqn_s1_spike_sweep_2.pt` | 343965 | `781c134235e35b851e448fce8591c02c6399800ada9eba50bce6e7e5fe776fd9` | not referenced in README or docs |
| `dqn_s1_spike_sweep_3.pt` | 343965 | `a61f7325c57ba635c1f85c2bf0bf8b1b23fdcab734b89a792ea95ec1fb148da3` | not referenced in README or docs |
| `dqn_s1_spike_sweep_4.pt` | 343965 | `109a57c24066491043dbd6e42db923e83257eb108f4642fd3a2222f682d8f401` | not referenced in README or docs |
| `dqn_s1_spike_sweep_5.pt` | 343965 | `8196281c0f9c71419956d0f19f42de4950b2ada325472a41fe36be1e653ee25a` | not referenced in README or docs |
| `dqn_s1_spike_sweep_6.pt` | 343965 | `34bec8d0f4a96b7460bc3a0b6b3e0fe8e1138f2bdedb260670ae3769fc684bc6` | not referenced in README or docs |
| `dqn_s2.pt` | 342181 | `71bca7d22d7d06c7ba0e96a53c32be047de69812546b58928a0bd13df5c6811c` | S2 masked DQN, training seed 0, LSTMForecastProvider, 25,000 steps (README "DQN checkpoints" table); S5 sweep checkpoint (README "What each panel/demo needs", docs/s5_attacked_floor_check.md Setup) |
| `lstm_threat_forecaster.pt` | 112073 | `d462a01d88142baa281be3223e4bfe90c794089d79553e1eb215626f3775c938` | trained LSTM threat forecaster (README "LSTM threat forecaster" section; needed by every panel/demo in README "What each panel/demo needs" table; also docs/baselines_remeasured.md and docs/s5_attacked_floor_check.md) |
| `lstm_threat_forecaster.train_report.json` | 36974 | `8a899c666dfbe96bd6ffa52a268673dcf86f8adcaa3971086c477a1d29043deb` | not referenced in README or docs |
| `s3_masked_seed1.pt` | 343785 | `c3bca6acd34ea101f50caff57ceaabb05c75ccfac16ee19a8bfaf5dc1daf837c` | S3 masked DQN, training seed 1, RTIoT2022ReplayProvider, 75,000 steps (README "DQN checkpoints" table); needed by Dose-Response + S3 Comparison; Budgeting Brain uses seed 1 (README "What each panel/demo needs" table) |
| `s3_masked_seed4.pt` | 343785 | `2cb8ba3c0c3ba0002537b40cfd4188be93483d53b88c4461afb8fb734f8b0061` | S3 masked DQN, training seed 4, RTIoT2022ReplayProvider, 75,000 steps (README "DQN checkpoints" table); needed by Dose-Response + S3 Comparison (README "What each panel/demo needs" table) |
| `s3_masked_seed7.pt` | 343785 | `1c4737d306a79ccdaf440027631e6c42482f7c2f0d779c43868fff6630274b22` | S3 masked DQN, training seed 7, RTIoT2022ReplayProvider, 75,000 steps (README "DQN checkpoints" table); needed by Dose-Response + S3 Comparison (README "What each panel/demo needs" table) |
| `s3_soft_reward_seed1.pt` | 343965 | `fd8a8347b2721782d60520ca2adf6ff3456ff0105e7459c18195ff577e93d5f5` | S3 soft-reward baseline, training seed 1, RTIoT2022ReplayProvider, 75,000 steps (README "DQN checkpoints" table); needed by Dose-Response + S3 Comparison (README "What each panel/demo needs" table) |
| `s3_soft_reward_seed4.pt` | 343965 | `f65b0c59f767b5d4fa2bf60d50a204e4dd64b38683e813eef39883eaad9a0b0c` | S3 soft-reward baseline, training seed 4, RTIoT2022ReplayProvider, 75,000 steps (README "DQN checkpoints" table); needed by Dose-Response + S3 Comparison (README "What each panel/demo needs" table) |
| `s3_soft_reward_seed7.pt` | 343965 | `e5eeaad4fdcc1b8416bf6ad3401f669dffd530b56f0f691c3a93de2289b4b5c3` | S3 soft-reward baseline, training seed 7, RTIoT2022ReplayProvider, 75,000 steps (README "DQN checkpoints" table); needed by Dose-Response + S3 Comparison (README "What each panel/demo needs" table) |
| `soft_reward_baseline_s1.pt` | 344137 | `68edb3129f06028126b3ecb22329e0519b02b48b14b12c95335725fe5a5e63ba` | not referenced in README or docs |
| `soft_reward_baseline_s2.pt` | 344137 | `d9f68739fb972743c9a6fc8709e5fa981c9397e5024cdc148f64bc85c0a3e010` | S2 soft-reward baseline, training seed 0, LSTMForecastProvider, 25,000 steps (README "DQN checkpoints" table); S5 sweep comparison (docs/s5_attacked_floor_check.md Setup) |
| `soft_reward_s1_seed1.pt` | 343965 | `de175965463880fe2eda9858e2e121c7f4f1b7d57d2f3806fefcaca5b7a4f9e7` | S1 soft-reward baseline, training seed 1, RTIoT2022ReplayProvider, 75,000 steps (README "DQN checkpoints" table) |
| `soft_reward_s1_seed4.pt` | 343965 | `9b7f96dba05b60498fe6e967788e7e7f883b69029923289b91868cab9f29c677` | S1 soft-reward baseline, training seed 4, RTIoT2022ReplayProvider, 75,000 steps (README "DQN checkpoints" table) |
| `soft_reward_s1_seed7.pt` | 343965 | `9c7d8060b1f3dfeba0331481cd7ae1ad0c41bc77683e0ac544fdb0d4aabf414e` | S1 soft-reward baseline, training seed 7, RTIoT2022ReplayProvider, 75,000 steps (README "DQN checkpoints" table) |

Total: 26 files, 8401003 bytes.

`dqn_s1.pt` and `dqn_s1_seed1.pt` have the **same** SHA-256 (the README says `dqn_s1.pt` = seed 1; the hashes agree).
