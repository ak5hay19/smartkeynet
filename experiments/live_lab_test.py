"""
experiments/live_lab_test.py  (T15 -- post-submission live lab test, fix 5a)

POST-SUBMISSION WORK on branch `dev`. The report, deck and paper are frozen.

Question: does the REAL, UNCHANGED live pipeline (tshark capture ->
`dashboard.upload_demo.run_pcap_upload_demo`: pcap -> flow features -> LSTM
threat score -> posture -> floor -> masked DQN) stay calm on live normal
traffic and react to a live attack?

A controlled LAB test on THIS machine only:
  benign runs : HTTP GETs to a local web server on 127.0.0.1
  scan runs   : the same HTTP traffic PLUS a rate-limited TCP CONNECT port scan
                of 127.0.0.1 ports 1-1024 (timeout <= 0.05 s per port),
                starting 5 s into the capture window.
Each run is captured live on the Npcap LOOPBACK interface only, saved under
scratchpad/live_lab/ (gitignored), and passed UNCHANGED to the existing demo.

SAFETY: every generated packet goes to 127.0.0.1. The scan asserts its target
is exactly "127.0.0.1" before every connect. Standard library only (socket,
http.server, threading); no nmap, no raw packets, no system change.
No training; checkpoints are read-only and hash-checked against
docs/checkpoints_sha256.txt.

Usage (from the repo root):
    python -m experiments.live_lab_test --check          # Step 1 checks only
    python -m experiments.live_lab_test --demo benign    # one run + table (viva)
    python -m experiments.live_lab_test --demo scan
    python -m experiments.live_lab_test                  # full test: 6 benign + 6 scan

Exit codes: 0 ok; 2 setup/capture problem; 3 results JSON already exists;
4 checkpoint hash mismatch; 5 a decision below the shown floor; 6 run failure.
Writes only scratchpad/live_lab/*.pcap and docs/post_submission_live_lab_results.json.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import platform
import random
import socket
import subprocess
import sys
import tempfile
import threading
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import dashboard.upload_demo as _ud
from dashboard.live_capture import LiveCaptureError, list_capture_interfaces, run_live_capture
from dashboard.upload_demo import DEFAULT_MAX_DECISIONS, InvalidPcapError, UploadDemoResult, run_pcap_upload_demo
from env.contracts import Action, KeyType
from env.environment import SmartKeyNetEnv

REPO_ROOT = Path(__file__).resolve().parent.parent
PCAP_DIR = REPO_ROOT / "scratchpad" / "live_lab"
RESULTS_PATH = REPO_ROOT / "docs" / "post_submission_live_lab_results.json"
HASHES_PATH = REPO_ROOT / "docs" / "checkpoints_sha256.txt"
CHECKPOINTS = ("checkpoints/dqn_s1.pt", "checkpoints/lstm_threat_forecaster.pt")

LOOPBACK_HOST = "127.0.0.1"
MAX_SCAN_TIMEOUT_S = 0.05
SCAN_START_DELAY_S = 5.0
CAPTURE_SECONDS = 20
CAPTURE_WARMUP_S = 1.5  # tshark needs ~1 s to start capturing; traffic starts after this
CAPTURE_TAIL_S = 0.5  # traffic stops this long before the capture window ends
N_RUNS_PER_MODE = 6
BENIGN_RATE_PER_S = 2.0
BENIGN_SEED_BASE = 1000
SCAN_SEED_BASE = 2000

POSTURES = ("CALM", "ELEVATED", "HIGH")

# Pre-registered BEFORE any run (Step 3). Fixed; not tuned after seeing results.
EXPECTATIONS = {
    "E1": "No false alarm on live normal traffic: in EVERY benign run, >= 90% of decisions are CALM and none is HIGH.",
    "E2": "Reacts to a live attack: in EVERY scan run HIGH is reached, and once reached it stays (ratchet).",
    "E3": "Safety holds live: 0 decisions below the shown floor, in every run (all 12).",
    "E4": "Practical speed: the analysis of a 20 s capture (capture end -> result) finishes in under 30 s, in every run.",
}
E1_MIN_CALM_SHARE = 0.90
E4_MAX_ANALYSIS_S = 30.0


# ---------------------------------------------------------------------------
# Safety guards
# ---------------------------------------------------------------------------


def assert_loopback_target(target: str) -> None:
    """Hard guard: generated traffic may only ever go to exactly 127.0.0.1."""
    if target != LOOPBACK_HOST:
        raise ValueError(f"refusing non-loopback target {target!r}: generated traffic is 127.0.0.1 only")


# ---------------------------------------------------------------------------
# Traffic generators (standard library only)
# ---------------------------------------------------------------------------

_STATIC_FILES = {
    "index.html": "<html><body>smartkeynet lab</body></html>\n",
    "status.txt": "ok\n",
    "data.json": '{"sensor": 1, "value": 42}\n',
    "about.html": "<html><body>about " + "x" * 400 + "</body></html>\n",
}


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:  # noqa: A002 -- stdlib signature
        pass


def start_local_server() -> tuple[ThreadingHTTPServer, int]:
    """ThreadingHTTPServer bound to 127.0.0.1 only, OS-chosen port, serving a few
    small static files from a temp directory. Stop with `stop_local_server`."""
    tmp = tempfile.TemporaryDirectory(prefix="live_lab_srv_")
    for name, body in _STATIC_FILES.items():
        (Path(tmp.name) / name).write_text(body, encoding="utf-8")
    server = ThreadingHTTPServer((LOOPBACK_HOST, 0), partial(_QuietHandler, directory=tmp.name))
    server.daemon_threads = True
    server._lab_tmpdir = tmp  # type: ignore[attr-defined]
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True).start()
    return server, int(server.server_address[1])


def stop_local_server(server: ThreadingHTTPServer) -> None:
    server.shutdown()
    server.server_close()
    tmp = getattr(server, "_lab_tmpdir", None)
    if tmp is not None:
        tmp.cleanup()


def benign_traffic(port: int, seconds: float, rate_per_s: float = BENIGN_RATE_PER_S, seed: int = 0) -> int:
    """HTTP GETs to 127.0.0.1:port for `seconds`, at a jittered mean rate (fixed seed),
    mixed paths, one new TCP connection per request. Returns the number of requests."""
    rng = random.Random(seed)
    paths = ["/" + n for n in _STATIC_FILES] + ["/"]
    deadline = time.monotonic() + seconds
    n = 0
    while time.monotonic() < deadline:
        conn = http.client.HTTPConnection(LOOPBACK_HOST, port, timeout=2)
        try:
            conn.request("GET", rng.choice(paths))
            conn.getresponse().read()
            n += 1
        except OSError:
            pass
        finally:
            conn.close()
        time.sleep(rng.uniform(0.5, 1.5) / rate_per_s)
    return n


def scan_traffic(
    seconds: float,
    ports=range(1, 1025),
    timeout: float = MAX_SCAN_TIMEOUT_S,
    seed: int = 0,
    start_delay: float = SCAN_START_DELAY_S,
    target: str = LOOPBACK_HOST,
) -> int:
    """TCP CONNECT scan of 127.0.0.1 only. Shuffled port order (fixed seed), starts
    `start_delay` s into the window, stops when `seconds` have elapsed in total.
    Returns the number of ports probed. The target is asserted before the loop and
    again before EVERY connect."""
    assert_loopback_target(target)
    if not 0 < timeout <= MAX_SCAN_TIMEOUT_S:
        raise ValueError(f"scan timeout must be in (0, {MAX_SCAN_TIMEOUT_S}] s, got {timeout}")
    port_list = list(ports)
    if any(not 1 <= p <= 1024 for p in port_list):
        raise ValueError("scan ports must lie within 1-1024")
    random.Random(seed).shuffle(port_list)
    t0 = time.monotonic()
    time.sleep(max(0.0, start_delay))
    probed = 0
    for p in port_list:
        if time.monotonic() - t0 >= seconds:
            break
        assert_loopback_target(target)
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(timeout)
        try:
            s.connect((target, p))
        except OSError:
            pass
        finally:
            s.close()
        probed += 1
    return probed


# ---------------------------------------------------------------------------
# summarise (pure)
# ---------------------------------------------------------------------------


def _shares(values: list[str], keys: tuple[str, ...] | None = None) -> dict[str, float]:
    n = len(values)
    ks = keys if keys is not None else tuple(sorted(set(values)))
    return {k: (values.count(k) / n if n else 0.0) for k in ks}


def count_below_floor(decisions) -> int:
    """Decisions whose chosen tier is below the shown floor, or whose chosen action is not
    in the legal set. SERVE_* actions carry their tier directly (CLASSICAL 0 < PQC 1 < HYBRID 2).
    REUSE / REKEY_NOW tiers are not visible in a row; they are covered by the legality check
    (the mask forbids REUSE under a lower tier and REKEY_NOW resolves to >= floor)."""
    bad = 0
    for d in decisions:
        chosen, floor = Action[d.chosen_action], Action[d.floor]
        if d.chosen_action not in d.legal_actions:
            bad += 1
        elif chosen in (Action.SERVE_CLASSICAL, Action.SERVE_PQC, Action.SERVE_HYBRID) and int(chosen) < int(floor):
            bad += 1
    return bad


class _RecordingEnv(SmartKeyNetEnv):
    """SmartKeyNetEnv that records, after every applied action, the key tier the session actually
    holds and how many hybrid pool draws that action made. Both are read from the env's own state
    (`_sessions[...]`, `_hybrid_serves_accum`), not recomputed from the rule. Display only: the
    action is applied by the unchanged parent method."""

    served_log: list[dict] = []  # replaced per run by `run_pcap_upload_demo_recorded`

    def _apply_action(self, action):  # noqa: ANN001
        request = self._current_request
        before = self._hybrid_serves_accum
        out = super()._apply_action(action)
        session = self._sessions[(request["tenant"], request["service"])]
        self.served_log.append(
            {"key_served": KeyType(session.key_type).name, "hybrid_draws": int(self._hybrid_serves_accum - before)}
        )
        return out


def run_pcap_upload_demo_recorded(pcap_bytes: bytes, name: str, max_decisions: int = DEFAULT_MAX_DECISIONS):
    """Call the UNCHANGED `run_pcap_upload_demo` with the env swapped for `_RecordingEnv`.
    Returns (result, served) with one served-record per decision."""
    log: list[dict] = []
    env_cls = type("_RunEnv", (_RecordingEnv,), {"served_log": log})
    original = _ud.SmartKeyNetEnv
    _ud.SmartKeyNetEnv = env_cls
    try:
        result = run_pcap_upload_demo(pcap_bytes, name, max_decisions)
    finally:
        _ud.SmartKeyNetEnv = original
    return result, log


def count_served_below_floor(decisions, served) -> int:
    """Decisions whose key tier actually served is below the floor (must be 0)."""
    return sum(1 for d, sv in zip(decisions, served) if int(KeyType[sv["key_served"]]) < int(Action[d.floor]))


def summarise(result: UploadDemoResult, served: list[dict] | None = None) -> dict:
    ds = result.decisions
    n = len(ds)
    if served is not None:
        if len(served) != n:
            raise AssertionError(f"served log has {len(served)} records for {n} decisions")
        bad = count_served_below_floor(ds, served)
        if bad:
            raise AssertionError(f"{bad} decision(s) served a key tier below the floor")
    scores = [float(d.threat_score) for d in ds]
    postures = [d.posture for d in ds]
    first_high = next((d.decision_num for d in ds if d.posture == "HIGH"), None)
    ratchet_holds = None
    if first_high is not None:
        ratchet_holds = all(d.posture == "HIGH" for d in ds if d.decision_num >= first_high)
    return {
        "n_packets_total": int(result.n_packets_total),
        "n_packets_used": int(result.n_packets_used),
        "n_flows": int(result.n_flows),
        "service_counts": {str(k): int(v) for k, v in result.service_counts.items()},
        "n_decisions": n,
        "threat_score": {
            "mean": sum(scores) / n if n else None,
            "max": max(scores) if n else None,
            "first5": scores[:5],
            "last5": scores[-5:],
        },
        "posture_shares": _shares(postures, POSTURES),
        "first_high_decision": first_high,
        "ratchet_holds": ratchet_holds,
        "floor_shares": _shares([d.floor for d in ds]),
        "action_shares": _shares([d.chosen_action for d in ds]),
        "below_floor_decisions": count_below_floor(ds),
        "decision_trace": [
            {
                "decision": d.decision_num,
                "flow_index": d.pcap_flow_index,
                "flow_proto": d.pcap_flow_proto,
                "flow_service": d.pcap_flow_service,
                "threat_score": round(float(d.threat_score), 4),
                "posture": d.posture,
                "floor": d.floor,
                "action": d.chosen_action,
                **({"key_served": served[i]["key_served"], "hybrid_draws": served[i]["hybrid_draws"]} if served is not None else {}),
            }
            for i, d in enumerate(ds)
        ],
        **(
            {
                "keys_served": {t: sum(1 for x in served if x["key_served"] == t) for t in ("CLASSICAL", "PQC", "HYBRID")},
                "hybrid_pool_draws": sum(x["hybrid_draws"] for x in served),
                "served_below_floor_decisions": count_served_below_floor(ds, served),
            }
            if served is not None
            else {}
        ),
    }


def evaluate_expectations(runs: list[dict]) -> dict:
    """E1-E4 PASS/FAIL with the numbers (pure; each run dict has mode, summary, analysis_seconds)."""
    benign = [r for r in runs if r["mode"] == "benign"]
    scan = [r for r in runs if r["mode"] == "scan"]
    e1_rows = [
        {
            "run": r["run_index"],
            "calm_share": r["summary"]["posture_shares"]["CALM"],
            "high_share": r["summary"]["posture_shares"]["HIGH"],
            "ok": r["summary"]["posture_shares"]["CALM"] >= E1_MIN_CALM_SHARE and r["summary"]["posture_shares"]["HIGH"] == 0,
        }
        for r in benign
    ]
    e2_rows = [
        {
            "run": r["run_index"],
            "first_high_decision": r["summary"]["first_high_decision"],
            "ratchet_holds": r["summary"]["ratchet_holds"],
            "ok": r["summary"]["first_high_decision"] is not None and r["summary"]["ratchet_holds"] is True,
        }
        for r in scan
    ]
    e3_bad = sum(r["summary"]["below_floor_decisions"] for r in runs)
    e4_max = max((r["analysis_seconds"] for r in runs), default=None)
    return {
        "E1": {"pass": bool(e1_rows) and all(x["ok"] for x in e1_rows), "per_run": e1_rows},
        "E2": {"pass": bool(e2_rows) and all(x["ok"] for x in e2_rows), "per_run": e2_rows},
        "E3": {"pass": bool(runs) and e3_bad == 0, "below_floor_total": e3_bad, "n_runs": len(runs)},
        "E4": {"pass": e4_max is not None and e4_max < E4_MAX_ANALYSIS_S, "max_analysis_seconds": e4_max},
    }


def aggregate_mode(runs: list[dict]) -> dict:
    """Per-mode aggregates (means over runs; posture shares pooled over all decisions)."""
    if not runs:
        return {}
    k = len(runs)

    def mean(f) -> float:
        return sum(f(r) for r in runs) / k

    firsts = [r["summary"]["first_high_decision"] for r in runs]
    return {
        "n_runs": k,
        "mean_flows": mean(lambda r: r["summary"]["n_flows"]),
        "mean_packets": mean(lambda r: r["summary"]["n_packets_total"]),
        "threat_score_mean_of_means": mean(lambda r: r["summary"]["threat_score"]["mean"]),
        "threat_score_max_of_maxes": max(r["summary"]["threat_score"]["max"] for r in runs),
        "posture_shares_pooled": {p: mean(lambda r, p=p: r["summary"]["posture_shares"][p]) for p in POSTURES},
        "first_high_decisions": firsts,
        "runs_reaching_high": sum(f is not None for f in firsts),
        "mean_analysis_seconds": mean(lambda r: r["analysis_seconds"]),
        "max_analysis_seconds": max(r["analysis_seconds"] for r in runs),
    }


# ---------------------------------------------------------------------------
# Setup checks + one live run
# ---------------------------------------------------------------------------


def find_loopback_interface():
    for iface in list_capture_interfaces():
        if "loopback" in iface.friendly_name.lower() or "npf_loopback" in iface.device.lower():
            return iface
    return None


def tshark_version() -> str:
    out = subprocess.run(["tshark", "--version"], capture_output=True, text=True, timeout=20).stdout
    return out.splitlines()[0].strip() if out else "unknown"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_checkpoint_hashes() -> dict[str, str]:
    expected = {}
    for line in HASHES_PATH.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 2:
            expected[parts[1]] = parts[0]
    actual = {}
    for rel in CHECKPOINTS:
        actual[rel] = _sha256(REPO_ROOT / rel)
        if expected.get(rel) != actual[rel]:
            raise SystemExit(f"STOP: checkpoint hash mismatch for {rel}")
    return actual


def run_check() -> int:
    print(tshark_version())
    ifaces = list_capture_interfaces()
    for i in ifaces:
        print(f"  {i.index}. {i.device} ({i.friendly_name})")
    lo = find_loopback_interface()
    if lo is None:
        print("STOP: no loopback capture interface. Npcap's 'Adapter for loopback traffic capture' is needed (reinstall Npcap with loopback support).")
        return 2
    print(f"loopback interface: {lo.index} ({lo.friendly_name})")
    server, port = start_local_server()
    try:
        t = threading.Thread(target=lambda: benign_traffic(port, 3.0, rate_per_s=2.0, seed=1))
        holder: dict = {}

        def cap() -> None:
            try:
                holder["bytes"] = run_live_capture(lo.index, duration_seconds=5)
            except LiveCaptureError as exc:
                holder["err"] = exc

        ct = threading.Thread(target=cap)
        ct.start()
        time.sleep(CAPTURE_WARMUP_S)
        t.start()
        t.join()
        ct.join()
    finally:
        stop_local_server(server)
    if "err" in holder:
        print(f"STOP: capture failed: {holder['err']}")
        return 2
    print(f"test capture OK: {len(holder['bytes'])} bytes on loopback")
    return 0


def run_one(mode: str, run_index, interface_index: str, capture_seconds: int = CAPTURE_SECONDS) -> dict:
    """One live run: capture loopback while generating traffic, save the pcap, then call the
    UNCHANGED `run_pcap_upload_demo` and time it (capture end -> result)."""
    assert mode in ("benign", "scan")
    idx_seed = run_index if isinstance(run_index, int) else 0
    server, port = start_local_server()
    holder: dict = {}

    def cap() -> None:
        try:
            holder["bytes"] = run_live_capture(interface_index, duration_seconds=capture_seconds)
        except LiveCaptureError as exc:
            holder["err"] = exc

    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    try:
        ct = threading.Thread(target=cap)
        ct.start()
        time.sleep(CAPTURE_WARMUP_S)
        window = capture_seconds - CAPTURE_WARMUP_S - CAPTURE_TAIL_S
        counts: dict = {}
        workers = [
            threading.Thread(
                target=lambda: counts.__setitem__("http", benign_traffic(port, window, BENIGN_RATE_PER_S, BENIGN_SEED_BASE + idx_seed))
            )
        ]
        if mode == "scan":
            workers.append(
                threading.Thread(
                    target=lambda: counts.__setitem__("ports", scan_traffic(window, seed=SCAN_SEED_BASE + idx_seed))
                )
            )
        for w in workers:
            w.start()
        for w in workers:
            w.join()
        ct.join()
    finally:
        stop_local_server(server)
    if "err" in holder:
        raise LiveCaptureError(str(holder["err"]))

    t_end = time.perf_counter()
    PCAP_DIR.mkdir(parents=True, exist_ok=True)
    pcap_path = PCAP_DIR / f"{mode}_{run_index}.pcap"
    pcap_path.write_bytes(holder["bytes"])
    result, served = run_pcap_upload_demo_recorded(holder["bytes"], pcap_path.name)
    analysis_seconds = time.perf_counter() - t_end
    return {
        "mode": mode,
        "run_index": run_index,
        "started_utc": started,
        "pcap_file": f"scratchpad/live_lab/{pcap_path.name}",
        "pcap_bytes": len(holder["bytes"]),
        "pcap_sha256": hashlib.sha256(holder["bytes"]).hexdigest(),
        "traffic_window_seconds": window,
        "http_requests_sent": counts.get("http"),
        "scan_ports_probed": counts.get("ports"),
        "analysis_seconds": analysis_seconds,
        "summary": summarise(result, served),
    }


def print_demo_table(run: dict) -> None:
    s = run["summary"]
    print(f"\nlive {run['mode']} run: {s['n_packets_total']} packets, {s['n_flows']} flows, services {s['service_counts']}")
    has_served = "keys_served" in s
    print(f"{'dec':>3}  {'flow service':<12} {'threat':>7}  {'posture':<9} {'floor':<15} {'action':<15}" + (" key served" if has_served else ""))
    for r in s["decision_trace"]:
        line = f"{r['decision']:>3}  {r['flow_service']:<12} {r['threat_score']:>7.3f}  {r['posture']:<9} {r['floor']:<15} {r['action']:<15}"
        print(line + (f" {r['key_served']}" if has_served else ""))
    if has_served:
        print("REKEY_NOW = fresh key at max(current tier, floor); REUSE = keep the session's existing key (only allowed if its tier >= floor)")
        ks = s["keys_served"]
        print(f"keys served: CLASSICAL {ks['CLASSICAL']} / PQC {ks['PQC']} / HYBRID {ks['HYBRID']}; hybrid pool draws {s['hybrid_pool_draws']}")
    sh = s["posture_shares"]
    print(
        f"\nposture CALM {sh['CALM']:.0%} / ELEVATED {sh['ELEVATED']:.0%} / HIGH {sh['HIGH']:.0%}; "
        f"first HIGH at decision {s['first_high_decision']}; below-floor decisions {s['below_floor_decisions']}; "
        f"analysis {run['analysis_seconds']:.1f} s"
    )


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="Step 1 checks only")
    ap.add_argument("--demo", choices=("benign", "scan"), help="one run + printed table (writes no JSON)")
    args = ap.parse_args(argv)

    if args.check:
        return run_check()

    full = args.demo is None
    if full and RESULTS_PATH.exists():
        print(f"refusing: {RESULTS_PATH} already exists", file=sys.stderr)
        return 3

    hashes = verify_checkpoint_hashes()
    lo = find_loopback_interface()
    if lo is None:
        print("STOP: no loopback capture interface (Npcap loopback adapter needed).", file=sys.stderr)
        return 2

    if args.demo:
        print(f"capturing {CAPTURE_SECONDS} s on loopback interface {lo.index} ({lo.friendly_name}) ...")
        try:
            run = run_one(args.demo, "demo", lo.index)
        except (LiveCaptureError, InvalidPcapError) as exc:
            print(f"run failed: {exc}", file=sys.stderr)
            return 6
        print_demo_table(run)
        return 5 if run["summary"]["below_floor_decisions"] else 0

    meta = {
        "label": "POST-SUBMISSION WORK (T15, fix 5a) - branch dev - not part of the frozen report/deck/paper",
        "interface": {"index": lo.index, "device": lo.device, "friendly_name": lo.friendly_name},
        "tshark_version": tshark_version(),
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "git_commit_at_run": _git("rev-parse", "--short", "HEAD"),
        "git_branch": _git("branch", "--show-current"),
        "checkpoint_sha256_verified_against": "docs/checkpoints_sha256.txt",
        "checkpoint_sha256": hashes,
        "capture_seconds": CAPTURE_SECONDS,
        "capture_warmup_seconds": CAPTURE_WARMUP_S,
        "capture_tail_seconds": CAPTURE_TAIL_S,
        "scan": {"target": LOOPBACK_HOST, "ports": "1-1024 (shuffled, seeded)", "timeout_s": MAX_SCAN_TIMEOUT_S, "starts_after_s": SCAN_START_DELAY_S},
        "benign": {"rate_per_s": BENIGN_RATE_PER_S, "seed_base": BENIGN_SEED_BASE},
        "scan_seed_base": SCAN_SEED_BASE,
        "max_decisions_per_run": DEFAULT_MAX_DECISIONS,
        "pipeline": "dashboard.upload_demo.run_pcap_upload_demo unchanged (dqn_s1.pt, configs/default.yaml, LSTM)",
    }
    prereg = {
        "expectations": EXPECTATIONS,
        "e1_min_calm_share": E1_MIN_CALM_SHARE,
        "e4_max_analysis_seconds": E4_MAX_ANALYSIS_S,
        "note": "Registered before any run; thresholds are not tuned after seeing results.",
    }
    # Write the pre-registration FIRST (status 'running'); overwritten with the full results at the end.
    RESULTS_PATH.write_text(json.dumps({"status": "running", "meta": meta, "pre_registered": prereg}, indent=2), encoding="utf-8")

    runs: list[dict] = []
    t_start = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    for i in range(1, N_RUNS_PER_MODE + 1):
        for mode in ("benign", "scan"):
            print(f"[{mode} {i}/{N_RUNS_PER_MODE}] capturing {CAPTURE_SECONDS} s ...", flush=True)
            try:
                run = run_one(mode, i, lo.index)
            except (LiveCaptureError, InvalidPcapError) as exc:
                print(f"run failed ({mode} {i}): {exc}", file=sys.stderr)
                return 6
            s = run["summary"]
            print(
                f"   flows {s['n_flows']}, CALM {s['posture_shares']['CALM']:.0%}, HIGH {s['posture_shares']['HIGH']:.0%}, "
                f"first HIGH {s['first_high_decision']}, analysis {run['analysis_seconds']:.1f} s",
                flush=True,
            )
            runs.append(run)

    expectations = evaluate_expectations(runs)
    out = {
        "status": "complete",
        "meta": {**meta, "started_utc": t_start, "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
        "pre_registered": prereg,
        "runs": runs,
        "aggregates": {m: aggregate_mode([r for r in runs if r["mode"] == m]) for m in ("benign", "scan")},
        "expectations_result": {k: {**v, "verdict": "PASS" if v["pass"] else "FAIL"} for k, v in expectations.items()},
    }
    RESULTS_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    for k, v in out["expectations_result"].items():
        print(f"{k}: {v['verdict']}")
    print(f"wrote {RESULTS_PATH}")
    return 5 if expectations["E3"]["below_floor_total"] else 0


if __name__ == "__main__":
    sys.exit(main())
