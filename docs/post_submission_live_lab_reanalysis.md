# T15 live lab: exploratory re-analysis of the saved captures (T16 Item 0)

**EXPLORATORY FOLLOW-UP. The pre-registered T15 results are unchanged** (E1 FAIL, E2 FAIL, E3 PASS, E4 PASS; `docs/post_submission_live_lab_results.json` and `docs/post_submission_live_lab.md` are not edited). Post-submission work on branch `dev`; the report, deck and paper are frozen. No new traffic was captured and nothing was trained. Script: `experiments/post_submission_live_lab_reanalysis.py`; numbers: `docs/post_submission_live_lab_reanalysis_results.json` (per-decision rows included).

## Why this follow-up

T15 had two design limits:

1. `run_pcap_upload_demo` scores only `DEFAULT_MAX_DECISIONS = 30` flows (`dashboard/upload_demo.py:89`), but a scan capture has about 250 flows, so most of each scan was never scored.
2. The posture T15 showed per decision is the **instantaneous** argmax (`dashboard/explain.py:299`). The env's floor uses the **ratcheted** posture (`PolicyTable`, `env/masking.py:381`; `ratchet_up` is called every decision at `env/environment.py:1041`). T15's remark that "ELEVATED does not stick, the ratchet was never exercised" could therefore be a display effect.

## Method

- All 12 saved pcaps in `scratchpad/live_lab/` were checked against the SHA-256 values in `docs/post_submission_live_lab_results.json` first; all 12 match.
- `run_pcap_upload_demo(pcap_bytes, filename, max_decisions=N)` is called **unchanged**, with N = the number of extracted flows. The function has no internal cap other than `max_decisions` (`config["max_steps"]` is set from it). The loop ran N decisions in every run.
- The demo result does not expose the ratcheted posture, so a recording wrapper replaces `explain_decision_from_env` in the `dashboard.upload_demo` namespace only. It calls the original and additionally reads, from the live env at decision time: `env._policy_table._ratcheted_posture` (the ratchet), `trace.floor` (the floor actually applied, which is `state["policy_floor"]`) and `env.floor_table`. Nothing is recomputed: for every one of the 12 captures and every decision, the applied floor equals `floor_table[(class, max(instant, ratcheted))]` (asserted in the script).
- "Instantaneous" = the posture T15 displayed. "Ratcheted" = `max(instantaneous, ratchet)`, the posture the floor was actually resolved against.
- Check against T15: the first 30 decisions of each all-flow run reproduce T15's stored `decision_trace` (score to 1e-4, posture, floor, action) in all 12 runs, so this is the same pipeline, only longer.
- **Filtered views** (clearly *not* the pre-registered analysis). The ambient traffic T15 found is the SYN/RST retry loop to loopback port 1042 (every capture, 5-10 flows). Two ways to exclude it:
  - **A (decision filter)**: drop the decisions whose own flow touches port 1042. The env still saw those flows, so the ratchet history still contains them.
  - **B (pcap filter)**: remove every packet to/from port 1042 from the pcap with `tshark -Y "!(tcp.port == 1042 || udp.port == 1042)"`, then run the demo on the result. The LSTM and the ratchet never see those flows. This is the view that answers "what if the ambient traffic had not been there".

Limitation: with N = n_flows the replay wraps. The first decision already consumes one flow row (reset), so the **last two decisions of every run read the first two flows of the capture again** (`flow_index` 0 and 1; max replay position = n_flows + 2 in all 12 runs). I left them in; they are 2 of 39-257 decisions per run.

## All flows, ratcheted posture, per run

Posture shares are over all decisions. C/E/H = CALM / ELEVATED / HIGH.

| run | flows (touch 1042) | decisions | score mean / max | instant C/E/H | ratcheted C/E/H | first HIGH (inst / ratch) |
|---|---|---|---|---|---|---|
| benign 1 | 39 (5) | 39 | 0.068 / 0.114 | 100%/0%/0% | 100%/0%/0% | none / none |
| benign 2 | 46 (8) | 46 | 0.099 / 0.524 | 91%/9%/0% | 0%/100%/0% | none / none |
| benign 3 | 51 (10) | 51 | 0.078 / 0.159 | 100%/0%/0% | 100%/0%/0% | none / none |
| benign 4 | 45 (8) | 45 | 0.067 / 0.119 | 100%/0%/0% | 100%/0%/0% | none / none |
| benign 5 | 45 (9) | 45 | 0.103 / 0.431 | 91%/9%/0% | 0%/100%/0% | none / none |
| benign 6 | 47 (10) | 47 | 0.069 / 0.118 | 100%/0%/0% | 100%/0%/0% | none / none |
| scan 1 | 257 (5) | 257 | 0.284 / 0.398 | 30%/70%/0% | 7%/93%/0% | none / none |
| scan 2 | 252 (10) | 252 | 0.262 / 0.399 | 38%/62%/0% | 10%/90%/0% | none / none |
| scan 3 | 246 (5) | 246 | 0.262 / 0.374 | 37%/63%/0% | 8%/92%/0% | none / none |
| scan 4 | 247 (5) | 247 | 0.260 / 0.383 | 40%/60%/0% | 9%/91%/0% | none / none |
| scan 5 | 256 (10) | 256 | 0.260 / 0.398 | 41%/59%/0% | 10%/90%/0% | none / none |
| scan 6 | 252 (7) | 252 | 0.265 / 0.412 | 36%/64%/0% | 8%/92%/0% | none / none |

Scan runs, all flows: score max **0.412** (run 6); the other five maxima are 0.374-0.399.

## Did the floor stay raised after ELEVATED?

For each run: from the first decision whose instantaneous posture was not CALM, how many later decisions showed instantaneous CALM while the ratchet was raised, and how many later decisions had a floor above the CALM-cell floor for the same class.

| run | first non-CALM (instant) | later decisions | later: instant CALM but ratcheted raised | later: floor above the CALM-cell floor | decisions where the ratchet changed the floor (all) |
|---|---|---|---|---|---|
| benign 1, 3, 4, 6 | none | 0 | 0 | 0 | 0 |
| benign 2 | 1 | 45 | 42 | 10 | 9 |
| benign 5 | 1 | 44 | 41 | 10 | 10 |
| scan 1 | 19 | 238 | 59 | 64 | 21 |
| scan 2 | 27 | 225 | 70 | 61 | 11 |
| scan 3 | 21 | 225 | 72 | 61 | 17 |
| scan 4 | 24 | 223 | 77 | 61 | 15 |
| scan 5 | 26 | 230 | 80 | 63 | 21 |
| scan 6 | 20 | 232 | 71 | 62 | 20 |

## Filtered views (labelled; not the pre-registered analysis)

Each cell: decisions, share CALM instantaneous, share CALM ratcheted, score max. The B column also shows the flow count after removal.

| run | A: decisions touching 1042 dropped | B: port-1042 packets removed from the pcap |
|---|---|---|
| benign 1 | 34, 100%, 100%, 0.102 | 34 flows, 100%, 100%, 0.070 |
| benign 2 | 37, 97%, 0%, 0.287 | 38 flows, 100%, 100%, 0.066 |
| benign 3 | 41, 100%, 100%, 0.141 | 41 flows, 100%, 100%, 0.108 |
| benign 4 | 37, 100%, 100%, 0.082 | 37 flows, 100%, 100%, 0.068 |
| benign 5 | 35, 100%, 0%, 0.235 | 36 flows, 100%, 100%, 0.069 |
| benign 6 | 37, 100%, 100%, 0.082 | 37 flows, 100%, 100%, 0.069 |
| scan 1 | 252, 31%, 7%, 0.398 | 252 flows, 31%, 7%, 0.397 |
| scan 2 | 242, 37%, 9%, 0.399 | 242 flows, 38%, 9%, 0.389 |
| scan 3 | 241, 37%, 8%, 0.374 | 241 flows, 39%, 8%, 0.373 |
| scan 4 | 242, 40%, 10%, 0.383 | 242 flows, 42%, 10%, 0.383 |
| scan 5 | 246, 40%, 8%, 0.398 | 246 flows, 42%, 8%, 0.389 |
| scan 6 | 245, 37%, 8%, 0.385 | 245 flows, 37%, 8%, 0.382 |

## Answers

**(a) Did the floor stay raised after ELEVATED (ratchet working, display misleading)? Yes.** The ratchet works as designed and the displayed posture is the misleading part. In every run that ever showed ELEVATED, the ratcheted posture stayed ELEVATED to the end. Later decisions that *display* CALM but were resolved against an ELEVATED ratchet: 59-80 per scan run, and 42 / 41 in benign runs 2 / 5. The floor was actually higher than the CALM-cell floor in 61-64 later decisions per scan run and in 10 later decisions in each of benign runs 2 and 5 (S1 requests: SERVE_CLASSICAL raised to SERVE_PQC). T15's remark that the ratchet "was never exercised" is wrong; it was exercised in 8 of 12 runs and was simply not shown. This is a *fact from the recorded env state*; T15's stored JSON and `.md` are left as they were, and this file is the correction.

**(b) With all flows scored, is HIGH ever reached in a scan run? No.** Not instantaneously and not ratcheted, in any of the 6 scan runs (score max 0.412). So E2 as pre-registered ("HIGH is reached in every scan run") still fails with the full capture. Under the default rule HIGH needs a nearest-anchor score of at least 0.75 (`docs/post_submission_posture_rule.md`), far above 0.412. *Arithmetic from the stored maxima, not a rerun:* the T12 `high_0.40` rule would have reached HIGH in scan run 6 only (0.412); runs 1, 2 and 5 peak at 0.398-0.399, just under it.

**(c) Does excluding port 1042 change E1? Yes, but only in the pcap-filter view B, and only for the ratcheted reading.** E1 is "at least 90 % CALM and no HIGH in every benign run". Observations:
- *Instantaneous posture, all flows:* every benign run is at least 91 % CALM with no HIGH, so with this longer denominator E1 would pass even unfiltered. The 91 % is 4 non-CALM of 46 (run 2) and 4 of 45 (run 5); T15's 87 % came from 4 of 30. The difference is the denominator, not a change in the model, so I do not claim this rescues E1.
- *Ratcheted posture, all flows:* benign runs 2 and 5 are **0 % CALM** (100 % ELEVATED), because the ambient flows at the very start of the capture (decision 1 scores 0.524 and 0.431) raised the ratchet and nothing lowers it. E1 fails on the ratcheted reading for these two runs.
- *View A (drop the decisions that touch 1042):* instantaneous E1 passes, but the ratcheted share stays 0 % CALM for runs 2 and 5, because the ratchet still carries the ambient flows' effect.
- *View B (port 1042 removed from the pcap):* all six benign runs are 100 % CALM, instantaneous and ratcheted, score max 0.066-0.108. E1 passes on both readings. So the T15 E1 failure was caused entirely by the ambient 1042 flows at the capture start, and on the ratcheted reading the damage is much larger than T15 showed (the whole run's floor raised, not 4 of 30 rows). This confirms T15's interpretation (ambient traffic plus a cold-start order effect) and adds the ratchet consequence.
- The scan runs are unchanged by removing 1042 (CALM shares and maxima differ by at most a few points; view B changes the first non-CALM decision by at most 5).

## What this does and does not show

- It does **not** change any pre-registered verdict: E1 FAIL and E2 FAIL stand as recorded; this is exploratory and it uses an end-of-capture N and filtered variants chosen after seeing T15's results.
- *Interpretation* (not a measured fact): on live loopback traffic the ratchet is behaving as designed, the displayed posture hides it, and the model's score on a local TCP-connect scan peaks around 0.4, well under the default HIGH boundary. The ambient 1042 retry loop is enough on its own to raise the ratchet for a whole benign run if it appears first in the capture.
- Everything here is one machine, one scan type, 6 + 6 captures, and the LSTM is out of its RT-IoT2022 training domain (as `UPLOAD_CAVEAT_TEXT` says).
