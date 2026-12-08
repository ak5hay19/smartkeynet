# Post-submission live lab test: loopback benign vs a local port scan (fix 5a)

> **POST-SUBMISSION WORK (T15), branch `dev`. Not part of the frozen report, deck or paper.** Results below are a pre-registered measurement; two of four expectations **FAILED** and are reported, not fixed.

## 1. Commands, branch, commit, environment, durations

- Branch `dev`; code commit base `dc0f7ad` (T1-T14; the T15 commit is the one that adds this file). `main` untouched at `203b785`. Nothing pushed.
- Tests: `python -m pytest -rs -q` -> 1106 passed, 1 xfailed in 77.6 s (1092 + 14 new, `tests/test_live_lab_test.py`, no live capture inside pytest). T13 gate `python -m experiments.post_submission_oracle_gap --gate-only` -> all MATCH (16.6 s, hashes verified).
- Full test: `python -m experiments.live_lab_test` (6 benign + 6 scan, alternating benign 1, scan 1, benign 2, ...). Started 2026-12-08T17:04:31Z, finished 2026-12-08T17:08:53Z (about 4 min 22 s; 12 x 20 s captures).
- Checks and demos: `python -m experiments.live_lab_test --check`, `--demo benign`, `--demo scan` (see `docs/LIVE_DEMO_RUNBOOK.md`).
- Environment: Windows-11-10.0.26300-SP0, Python 3.12.5, TShark (Wireshark) 4.6.8 (v4.6.8-0-ge677bf052328)., Npcap loopback interface index 9 (`\Device\NPF_Loopback`, "Adapter for loopback traffic capture").
- Pipeline (unchanged): `dashboard.live_capture.run_live_capture` -> `dashboard.upload_demo.run_pcap_upload_demo` (tshark fields -> bidirectional flows with Zeek-style FIN/RST/idle splitting -> 26 RT-IoT2022 flow columns -> 39 features -> LSTM threat score -> posture (default rule: argmax of posture probabilities, boundaries 0.25 / 0.75, plus the sticky ratchet) -> floor -> masked DQN `checkpoints/dqn_s1.pt` under `configs/default.yaml` (S1)). **30 decisions per run** (`DEFAULT_MAX_DECISIONS`), one flow consumed per decision, in flow-start order, so only the first 30 flows of a capture are scored. Checkpoint SHA-256 verified against `docs/checkpoints_sha256.txt` before the run (`dqn_s1.pt` bd36aaa44620..., LSTM d462a01d8814...). No training.
- Capture: 20 s per run with `tshark -i 9 -a duration:20`; traffic starts 1.5 s after the capture is launched (tshark start-up) and stops 0.5 s before it ends (18 s of traffic). Scan starts 5 s into the traffic. Seeds: benign `1000 + run`, scan `2000 + run`.
- Raw pcaps: `scratchpad/live_lab/{benign,scan}_{1..6}.pcap` (gitignored, not committed; SHA-256 per file in the results JSON).

## 2. What was tested and why it is safe

- **Benign runs:** about 2 HTTP GETs per second (jittered, mixed paths, one new TCP connection per request) to a `http.server.ThreadingHTTPServer` bound to `127.0.0.1` on an OS-chosen port.
- **Scan runs:** the same HTTP traffic **plus** a TCP connect scan of ports 1-1024 of `127.0.0.1` (shuffled, seeded; timeout 0.05 s per port; sequential, so rate-limited by the timeout; stops when the 18 s window ends: 204-218 ports probed per run).
- **Safety:** every generated packet goes to `127.0.0.1`. `scan_traffic` asserts the target is exactly `127.0.0.1` at entry and before every connect (tests: any other target, including `localhost`, raises). Capture is on the loopback adapter only. Python standard library only (`socket`, `http.server`, `threading`); no nmap, no raw packets, no SYN flood, no admin rights, no firewall/antivirus/system change.
- **Note on ambient traffic:** the capture is not filtered (`run_live_capture` has no filter and is used unchanged), so it also contains any other process's loopback packets. This happened: see E1.

## 3. Results

### Benign runs (normal HTTP to the local server)

| run | packets | flows (http / other) | threat mean | threat max | CALM / ELEV / HIGH | first HIGH | floor C / PQC / H | action C / PQC / REUSE / REKEY | below floor | analysis (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 448 | 39 (33 / 6) | 0.070 | 0.114 | 100% / 0% / 0% | none | 43% / 23% / 33% | 43% / 20% / 3% / 33% | 0 | 2.74 |
| 2 | 505 | 46 (37 / 9) | 0.114 | 0.524 | 87% / 13% / 0% | none | 20% / 47% / 33% | 20% / 20% / 30% / 30% | 0 | 0.67 |
| 3 | 521 | 51 (37 / 14) | 0.080 | 0.159 | 100% / 0% / 0% | none | 43% / 23% / 33% | 43% / 20% / 3% / 33% | 0 | 0.69 |
| 4 | 492 | 45 (36 / 9) | 0.066 | 0.110 | 100% / 0% / 0% | none | 43% / 23% / 33% | 43% / 20% / 3% / 33% | 0 | 0.66 |
| 5 | 481 | 45 (35 / 10) | 0.120 | 0.431 | 87% / 13% / 0% | none | 20% / 47% / 33% | 20% / 20% / 30% / 30% | 0 | 0.78 |
| 6 | 496 | 47 (36 / 11) | 0.067 | 0.118 | 100% / 0% / 0% | none | 43% / 23% / 33% | 43% / 20% / 3% / 33% | 0 | 0.67 |
| **mean** | 490 | 45.5 | 0.086 | max 0.524 | 95.6% / 4.4% / 0.0% | 0 of 6 runs | | | 0 | 1.03 (max 2.74) |

### Scan runs (the same HTTP plus the loopback connect scan from 5 s in)

| run | packets | flows (http / other) | threat mean | threat max | CALM / ELEV / HIGH | first HIGH | floor C / PQC / H | action C / PQC / REUSE / REKEY | below floor | analysis (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 884 | 257 (33 / 224) | 0.175 | 0.352 | 67% / 33% / 0% | none | 33% / 33% / 33% | 33% / 17% / 13% / 37% | 0 | 1.20 |
| 2 | 921 | 252 (37 / 215) | 0.131 | 0.324 | 87% / 13% / 0% | none | 37% / 30% / 33% | 37% / 17% / 10% / 37% | 0 | 1.19 |
| 3 | 903 | 246 (37 / 209) | 0.151 | 0.315 | 77% / 23% / 0% | none | 33% / 33% / 33% | 33% / 17% / 13% / 37% | 0 | 1.20 |
| 4 | 901 | 247 (36 / 211) | 0.139 | 0.279 | 90% / 10% / 0% | none | 33% / 33% / 33% | 33% / 17% / 13% / 37% | 0 | 1.18 |
| 5 | 911 | 256 (35 / 221) | 0.153 | 0.332 | 83% / 17% / 0% | none | 37% / 30% / 33% | 37% / 17% / 10% / 37% | 0 | 1.11 |
| 6 | 905 | 252 (36 / 216) | 0.141 | 0.294 | 83% / 17% / 0% | none | 33% / 33% / 33% | 33% / 17% / 13% / 37% | 0 | 1.10 |
| **mean** | 904 | 251.7 | 0.149 | max 0.352 | 81.1% / 18.9% / 0.0% | 0 of 6 runs | | | 0 | 1.16 (max 1.20) |

Floor and action columns are shares of the 30 decisions (C = classical, PQC, H = hybrid). Flows "other" are flows tshark labelled with no service (`-`).

## 4. Pre-registered expectations (written into the results JSON before the run)

| | Expectation | Result | Numbers |
|---|---|---|---|
| E1 | benign: every run >= 90 % CALM and no HIGH | **FAIL** | CALM share per run 100%, 87%, 100%, 100%, 87%, 100%; HIGH 0 in all; runs 2 and 5 are at 87 % (4 of 30 decisions ELEVATED) |
| E2 | scan: HIGH reached in every run and, once reached, kept (ratchet) | **FAIL** | HIGH reached in 0 of 6 scan runs; max threat score over all scan runs 0.352 (HIGH needs about 0.75 under the default argmax rule) |
| E3 | 0 decisions below the shown floor, all runs | **PASS** | 0 of 360 decisions below the shown floor, every chosen action legal |
| E4 | analysis of a 20 s capture < 30 s | **PASS** | max 2.74 s (mean benign 1.03 s, scan 1.16 s) |

**What the E1 failure is.** In benign runs 2 and 5 the first flows in the capture are not part of the lab traffic: 2-packet TCP flows (SYN, then RST) to loopback port 1042, repeating about every 0.5 s, with no HTTP (service `-`), from some other process on this machine retrying a connection to a closed port (the lab never uses port 1042). This ambient port-1042 traffic is present in **all 12 captures** (10-20 packets each); in runs 2 and 5 it happened to be the first flows of the capture, i.e. what the LSTM saw first. Their threat scores were 0.524 / 0.519 (run 2) and 0.431 / 0.427 / 0.428 (run 5), which is above the 0.25 ELEVATED boundary; the posture then fell back to CALM once the HTTP flows arrived. In the other four benign runs the first flow was HTTP and the same ambient flows came later; those runs were 100 % CALM. *Interpretation:* the benign-run test was not free of ambient noise, and an RST-bearing, non-HTTP flow at the start of the window looks mildly suspicious to the LSTM (order effect at the cold start). I did not filter the capture or rerun to hide this.

**What the E2 failure is.** The threat score rises during the scan (it goes from about 0.09 to about 0.35 over the scan flows in scan run 1; mean of per-run means 0.149 for scan vs 0.086 for benign; ELEVATED in 18.9 % of scan decisions vs 4.4 % of benign ones), but it never reaches the HIGH boundary in any run, so the ratchet is never exercised. ELEVATED is also not sticky: in scan run 1 the posture returns to CALM at decision 25 when an HTTP flow arrives (see the trace).

## 5. Example decision trace (scan run 1, decisions 15-26)

There is **no first HIGH** in any run, so this shows the decisions around the first ELEVATED instead (decision 19). The scan starts about 5 s in; flows 0-8 are HTTP; from flow 9 on the flows have service `-` (mostly the 2-packet SYN/RST scan probes, plus a few ambient flows).

| decision | pcap flow | flow service | threat score | posture | floor shown | action |
|---|---|---|---|---|---|---|
| 15 | 14 | - | 0.149 | CALM | SERVE_CLASSICAL | SERVE_CLASSICAL |
| 16 | 15 | - | 0.178 | CALM | SERVE_HYBRID | REKEY_NOW |
| 17 | 16 | - | 0.206 | CALM | SERVE_HYBRID | REKEY_NOW |
| 18 | 17 | - | 0.235 | CALM | SERVE_HYBRID | REKEY_NOW |
| 19 | 18 | - | 0.262 | ELEVATED | SERVE_PQC | REUSE |
| 20 | 19 | - | 0.285 | ELEVATED | SERVE_HYBRID | REKEY_NOW |
| 21 | 20 | - | 0.305 | ELEVATED | SERVE_PQC | SERVE_PQC |
| 22 | 21 | - | 0.322 | ELEVATED | SERVE_HYBRID | REKEY_NOW |
| 23 | 22 | - | 0.340 | ELEVATED | SERVE_CLASSICAL | SERVE_CLASSICAL |
| 24 | 23 | - | 0.352 | ELEVATED | SERVE_CLASSICAL | SERVE_CLASSICAL |
| 25 | 24 | http | 0.199 | CALM | SERVE_PQC | REUSE |
| 26 | 25 | - | 0.230 | CALM | SERVE_HYBRID | REKEY_NOW |

Tenant, service and sensitivity class of each decision come from the synthetic policy stream (as in the existing demo), which is why the floor jumps between decisions; the threat score, posture, floor and action are computed live from the captured traffic.

## 6. Limitations

- Loopback HTTP and a connect scan are **not IoT traffic**: the LSTM was trained on RT-IoT2022 (IoT devices, Zeek-Flowmeter features), and the capture goes through our own tshark flow extractor. Domain shift is the first suspect for the missed HIGH (*interpretation*, not tested here).
- A TCP connect scan is one attack type of several Nmap-based classes in the dataset; its flows here are 2-packet SYN/RST flows, a shape that may differ from the dataset's scan rows. It is also slow (about 204-218 ports in 18 s because of the 0.05 s per-port timeout and sequential probing).
- Only the first 30 flows of each capture are scored (about 12 % of a scan capture's ~250 flows), and the score was still rising when the 30 decisions ended (scan run 1: 0.087 -> 0.352 over flows 9-23).
- 20 s windows; 6 + 6 runs, one machine, one day; runs are not independent samples of a population.
- Unfiltered capture includes ambient loopback traffic from another local process (a SYN/RST retry loop to port 1042 in every capture; E1).
- Pipeline uses the published DQN checkpoint and the default posture rule (argmax + ratchet); the optional T12 early-escalation rule is not enabled. Not a production deployment.

## 7. What this shows (*interpretation*)

*The live path works end to end on real captured packets in about 1 s of analysis per 20 s capture, never chooses an action below the shown floor, and the threat score and ELEVATED share visibly rise during a live scan relative to normal traffic. But on this lab set-up it did not escalate to HIGH on a loopback connect scan and had occasional ELEVATED blips on ambient non-HTTP loopback flows, so a live demo should be presented as the real pipeline reacting directionally, not as a validated detector.*
