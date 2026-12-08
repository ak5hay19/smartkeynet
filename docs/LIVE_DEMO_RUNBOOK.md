# Live demo runbook (viva) — post-submission, branch `dev`

> POST-SUBMISSION WORK (T15). Measured results and their limits: `docs/post_submission_live_lab.md`. Everything generated goes to **127.0.0.1 only**.

## Prerequisites

- Windows with **Npcap installed including the loopback adapter** ("Adapter for loopback traffic capture", `\Device\NPF_Loopback`) and **tshark** on `PATH` (tested: TShark 4.6.8).
- Repo on branch **`dev`** (`git branch --show-current`), run from the repo root `C:\Placements\smartkeynet`.
- Do not run it while another heavy local app is chatting on loopback; the capture is unfiltered (a background SYN/RST retry loop to port 1042 was present on the test machine, harmless but visible).

## Commands

```
python -m experiments.live_lab_test --check          # tshark, interface list, loopback found, 5 s test capture (~10 s)
python -m experiments.live_lab_test --demo benign    # ~25 s: 20 s capture of normal HTTP, then the 30-decision table
python -m experiments.live_lab_test --demo scan      # ~25 s: same, plus a loopback port scan from second 5
```

Dashboard route (same pipeline, browser):

```
python -m dashboard.app          # then open http://127.0.0.1:8000/capture  (live capture of a chosen interface)
                                 # or http://127.0.0.1:8000/upload       (upload a pcap, e.g. scratchpad\sample.pcap)
```

(The live page is `/capture`; on it choose the loopback adapter. Generate traffic yourself in another terminal during the 20 s, or use the `--demo` commands, which generate it for you.)

## What to expect on screen

- `--check`: tshark version, the 10 interfaces, `loopback interface: 9 (Adapter for loopback traffic capture)`, `test capture OK: <bytes> bytes`.
- `--demo benign`: about 450-520 packets, about 40-50 flows (mostly `http`). Threat score about 0.06-0.12, posture almost all **CALM** (in 4 of 6 test runs 100 %; 2 runs had ELEVATED for the first 4 decisions from ambient flows). Floors and actions vary by decision (tenant/class come from the synthetic stream).
- `--demo scan`: about 900 packets, about 250 flows, most with service `-`. The threat score **climbs** over the scan flows (about 0.09 to 0.30-0.35), **ELEVATED** appears (10-33 % of decisions in the test runs). **HIGH did not occur in any of the 6 test runs**, so do not promise it; say the score and posture move in the right direction.
- `key served` column (and the counts line under the table): the key tier the session actually holds after the action, read from the env's state. `REKEY_NOW` = fresh key at max(current tier, floor); `REUSE` = keep the session's existing key (only allowed if its tier >= floor). So on a `SERVE_HYBRID` floor, a `REKEY_NOW` or `REUSE` row still serves a HYBRID key.
- Last line of each demo: posture shares, first HIGH decision (usually `None`), `below-floor decisions 0`, analysis time (about 1-3 s).

## Fallback if live capture fails on the day

Use the saved pcaps of the test run (kept locally, not in git): `scratchpad\live_lab\benign_1.pcap` and `scratchpad\live_lab\scan_1.pcap`. Open `http://127.0.0.1:8000/upload` after `python -m dashboard.app` and upload one of them (or `scratchpad\sample.pcap`, the original reference capture). Same pipeline, same code path (`run_pcap_upload_demo`); only the trigger differs. If `scratchpad\live_lab` is missing, `--demo` re-creates a pcap (`scratchpad\live_lab\{benign,scan}_demo.pcap`) whenever capture works.

## Three sentences to say while it runs

1. "This is the real pipeline, unchanged: packets are captured live from the loopback adapter, turned into flows and features, scored by the LSTM, mapped to a posture and a floor, and the masked DQN picks an action it is not allowed to take below that floor."
2. "I am sending normal web requests to a server on this same laptop, and in the second run also scanning this laptop's own ports 1 to 1024; nothing leaves 127.0.0.1."
3. "Watch the threat score and the posture column: the zero below-floor count is guaranteed by the mask, while the reaction to the scan is directional only, since loopback traffic is not the IoT data the model was trained on."
