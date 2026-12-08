"""
experiments/post_submission_live_lab_reanalysis.py  (T16, Item 0)

POST-SUBMISSION WORK on branch `dev`. EXPLORATORY FOLLOW-UP; the pre-registered T15
results (docs/post_submission_live_lab_results.json) are unchanged and are only READ here.

Re-analyses the 12 saved T15 pcaps (scratchpad/live_lab/*.pcap). No new capture, no training.

Two design limits of T15 are addressed:
  1. T15 scored only the first DEFAULT_MAX_DECISIONS = 30 flows. Here `run_pcap_upload_demo`
     is called UNCHANGED with max_decisions = the number of extracted flows.
  2. T15 showed the INSTANTANEOUS argmax posture (dashboard/explain.py). The env's floor uses the
     RATCHETED posture (PolicyTable). The ratcheted posture and the floor actually applied are read
     from the live env through a recording wrapper around `explain_decision_from_env` (patched in the
     `dashboard.upload_demo` namespace only; the demo and the env are not modified).

Filtered views (clearly labelled; NOT the pre-registered analysis):
  A. decision filter : drop decisions whose own pcap flow touches loopback port 1042.
  B. pcap filter     : remove all port-1042 packets from the pcap with tshark, then rerun the demo.

Usage (repo root):  python -m experiments.post_submission_live_lab_reanalysis
Writes docs/post_submission_live_lab_reanalysis_results.json (the .md is written by hand from it).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

import dashboard.upload_demo as ud
from env.contracts import SensitivityClass, ThreatPosture
from forecaster import pcap_flow_features as pff

REPO = Path(__file__).resolve().parent.parent
PCAP_DIR = REPO / "scratchpad" / "live_lab"
T15_JSON = REPO / "docs" / "post_submission_live_lab_results.json"
OUT_JSON = REPO / "docs" / "post_submission_live_lab_reanalysis_results.json"
TSHARK = r"C:\Program Files\Wireshark\tshark.exe"
AMBIENT_PORT = 1042
E1_MIN_CALM_SHARE = 0.9  # T15's pre-registered value, reused as-is
POSTURES = ("CALM", "ELEVATED", "HIGH")
LABEL = "EXPLORATORY FOLLOW-UP (T16 Item 0); the pre-registered T15 results are unchanged"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def flow_ports(pcap_path: Path) -> list[dict]:
    """Per-flow endpoint ports, in the SAME order extract_pcap_flow_features emits flows.
    Mirrors its grouping loop (using its own helpers) and is checked against its packet counts."""
    raw_df = pff._run_tshark_fields(pcap_path)
    pkt_df = pff._normalize_packets(raw_df)
    pkt_df["flow_key"] = pkt_df.apply(pff._flow_key, axis=1)
    pkt_df = pkt_df.sort_values(["flow_key", "time"], kind="stable").reset_index(drop=True)
    flow_instance = np.zeros(len(pkt_df), dtype=int)
    for _k, group in pkt_df.groupby("flow_key", sort=False):
        idx = group.index.to_numpy()
        times = group["time"].to_numpy(dtype=float)
        proto = group["proto_name"].iloc[0]
        if proto == "tcp":
            inst = pff._split_tcp_flow_instances(times, group["syn"].to_numpy(), group["fin"].to_numpy(), group["rst"].to_numpy())
        else:
            tmo = pff.INACTIVITY_TIMEOUT_UDP_SEC if proto == "udp" else pff.INACTIVITY_TIMEOUT_ICMP_SEC
            inst = pff._split_by_inactivity(times, tmo)
        flow_instance[idx] = inst
    pkt_df["flow_instance"] = flow_instance
    grouped = list(pkt_df.groupby(["flow_key", "flow_instance"], sort=False))
    grouped.sort(key=lambda kv: kv[1]["time"].min())
    out = []
    for _k, g in grouped:
        ports = set(int(p) for p in g["src_port"]) | set(int(p) for p in g["dst_port"])
        out.append({"n_packets": int(len(g)), "ports": sorted(ports), "proto": str(g["proto_name"].iloc[0])})
    return out


def run_recorded(pcap_bytes: bytes, name: str, n_decisions: int) -> tuple[ud.UploadDemoResult, list[dict]]:
    """Call run_pcap_upload_demo UNCHANGED; record ratchet state per decision via a wrapper."""
    records: list[dict] = []
    original = ud.explain_decision_from_env

    def recording(env, state, chosen):
        trace = original(env, state, chosen)
        instant = trace.resolved_posture
        ratcheted = env._policy_table._ratcheted_posture  # noqa: SLF001
        effective = ThreatPosture(max(int(instant), int(ratcheted)))
        sc = SensitivityClass(env._current_request["sensitivity_class"])  # noqa: SLF001
        table = env.floor_table
        records.append(
            {
                "instant": instant.name,
                "ratcheted": ratcheted.name,
                "effective": effective.name,
                "sensitivity_class": sc.name,
                "floor_applied": trace.floor.name,
                "floor_if_instant_only": table[(sc, instant)].name,
                "floor_if_calm": table[(sc, ThreatPosture.CALM)].name,
                "floor_matches_effective_cell": table[(sc, effective)] == trace.floor,
                "replay_pos": int(env._forecaster._replay_pos),  # noqa: SLF001
            }
        )
        return trace

    ud.explain_decision_from_env = recording
    try:
        result = ud.run_pcap_upload_demo(pcap_bytes, name, max_decisions=n_decisions)
    finally:
        ud.explain_decision_from_env = original
    return result, records


def shares(values: list[str], keys=POSTURES) -> dict:
    n = len(values)
    return {k: (values.count(k) / n if n else None) for k in keys}


def first_idx(values: list[str], target: str):
    return next((i + 1 for i, v in enumerate(values) if v == target), None)


def summarise(rows: list[dict]) -> dict:
    n = len(rows)
    if n == 0:
        return {"n_decisions": 0}
    scores = [r["threat_score"] for r in rows]
    inst = [r["instant"] for r in rows]
    eff = [r["effective"] for r in rows]
    first_elev = next((i for i, v in enumerate(inst) if v != "CALM"), None)
    after = rows[first_elev + 1 :] if first_elev is not None else []
    return {
        "n_decisions": n,
        "threat_score": {"mean": float(np.mean(scores)), "max": float(np.max(scores))},
        "posture_shares_instantaneous": shares(inst),
        "posture_shares_ratcheted_effective": shares(eff),
        "first_high_instantaneous": first_idx(inst, "HIGH"),
        "first_high_ratcheted": first_idx(eff, "HIGH"),
        "first_elevated_or_higher_instantaneous": (first_elev + 1) if first_elev is not None else None,
        "after_first_nonCALM": {
            "n_later_decisions": len(after),
            "later_instant_CALM_but_ratcheted_raised": sum(1 for r in after if r["instant"] == "CALM" and r["effective"] != "CALM"),
            "later_floor_above_calm_cell": sum(1 for r in after if r["floor_applied"] != r["floor_if_calm"]),
            "later_floor_above_instant_only_cell": sum(1 for r in after if r["floor_applied"] != r["floor_if_instant_only"]),
        },
        "decisions_where_ratchet_changed_floor": sum(1 for r in rows if r["floor_applied"] != r["floor_if_instant_only"]),
    }


def e_checks(mode: str, s: dict) -> dict:
    if s.get("n_decisions", 0) == 0:
        return {}
    if mode == "benign":
        return {
            "E1_instantaneous_ok": s["posture_shares_instantaneous"]["CALM"] >= E1_MIN_CALM_SHARE and s["posture_shares_instantaneous"]["HIGH"] == 0,
            "E1_ratcheted_ok": s["posture_shares_ratcheted_effective"]["CALM"] >= E1_MIN_CALM_SHARE and s["posture_shares_ratcheted_effective"]["HIGH"] == 0,
        }
    return {"HIGH_reached_instantaneous": s["first_high_instantaneous"] is not None, "HIGH_reached_ratcheted": s["first_high_ratcheted"] is not None}


def tshark_filter_port(src: Path, dst: Path, port: int) -> None:
    subprocess.run(
        [TSHARK, "-r", str(src), "-Y", f"!(tcp.port == {port} || udp.port == {port})", "-F", "pcap", "-w", str(dst)],
        check=True,
        capture_output=True,
    )


def analyse_pcap(pcap: Path, mode: str, run_index: int, t15_trace: list[dict], filtered_dir: Path) -> dict:
    data = pcap.read_bytes()
    ports = flow_ports(pcap)
    n_flows_by_ports = len(ports)
    result, rec = run_recorded(data, pcap.name, n_decisions=n_flows_by_ports)
    if result.n_flows != n_flows_by_ports:
        raise RuntimeError(f"{pcap.name}: flow count mismatch {result.n_flows} vs {n_flows_by_ports}")
    rows = []
    for d, r in zip(result.decisions, rec):
        fi = d.pcap_flow_index
        rows.append(
            {
                "decision": d.decision_num,
                "flow_index": fi,
                "flow_ports": ports[fi]["ports"],
                "touches_1042": AMBIENT_PORT in ports[fi]["ports"],
                "flow_service": d.pcap_flow_service,
                "threat_score": float(d.threat_score),
                "instant": d.posture,
                "ratcheted": r["ratcheted"],
                "effective": r["effective"],
                "sensitivity_class": r["sensitivity_class"],
                "floor_applied": d.floor,
                "floor_if_instant_only": r["floor_if_instant_only"],
                "floor_if_calm": r["floor_if_calm"],
                "floor_matches_effective_cell": r["floor_matches_effective_cell"],
                "action": d.chosen_action,
                "replay_pos": r["replay_pos"],
            }
        )
    assert all(r["floor_matches_effective_cell"] for r in rows), "floor != table[(class, ratcheted-effective posture)]"

    # consistency with the T15 first-30 trace (same unchanged function, seed 0)
    first30_match = all(
        abs(rows[i]["threat_score"] - t["threat_score"]) < 1e-4
        and rows[i]["instant"] == t["posture"]
        and rows[i]["floor_applied"] == t["floor"]
        and rows[i]["action"] == t["action"]
        for i, t in enumerate(t15_trace)
    )

    s_all = summarise(rows)
    s_dec_filter = summarise([r for r in rows if not r["touches_1042"]])

    fpath = filtered_dir / pcap.name
    tshark_filter_port(pcap, fpath, AMBIENT_PORT)
    fports = flow_ports(fpath)
    fres, frec = run_recorded(fpath.read_bytes(), pcap.name + " [port-1042 removed]", n_decisions=len(fports))
    frows = [
        {"decision": d.decision_num, "threat_score": float(d.threat_score), "instant": d.posture, "effective": r["effective"],
         "floor_applied": d.floor, "floor_if_calm": r["floor_if_calm"], "floor_if_instant_only": r["floor_if_instant_only"]}
        for d, r in zip(fres.decisions, frec)
    ]
    s_pcap_filter = summarise(frows)

    return {
        "mode": mode,
        "run_index": run_index,
        "pcap_file": f"scratchpad/live_lab/{pcap.name}",
        "n_flows": n_flows_by_ports,
        "n_flows_touching_1042": sum(1 for p in ports if AMBIENT_PORT in p["ports"]),
        "n_decisions_all_flows": len(rows),
        "max_replay_pos": max(r["replay_pos"] for r in rows),
        "replay_wrapped": max(r["replay_pos"] for r in rows) > n_flows_by_ports,
        "first30_matches_T15_trace": first30_match,
        "all_flows": s_all,
        "all_flows_checks": e_checks(mode, s_all),
        "filtered_view_A_decisions_touching_1042_dropped": s_dec_filter,
        "filtered_view_A_checks": e_checks(mode, s_dec_filter),
        "filtered_view_B_pcap_with_1042_removed": {"n_flows": len(fports), **s_pcap_filter},
        "filtered_view_B_checks": e_checks(mode, s_pcap_filter),
        "decisions": rows,
        "decisions_view_B": frows,
    }


def main() -> int:
    t15 = json.loads(T15_JSON.read_text())
    runs = t15["runs"]
    # Verify every saved pcap against T15's recorded SHA-256 before anything else.
    for r in runs:
        p = REPO / r["pcap_file"]
        if not p.exists():
            print(f"STOP: missing {p}")
            return 2
        if sha256(p) != r["pcap_sha256"]:
            print(f"STOP: sha256 mismatch for {p}")
            return 2
    print("all 12 pcap SHA-256 match docs/post_submission_live_lab_results.json")

    out_runs = []
    with tempfile.TemporaryDirectory() as td:
        for r in runs:
            p = REPO / r["pcap_file"]
            print(f"analysing {p.name} ...", flush=True)
            out_runs.append(analyse_pcap(p, r["mode"], r["run_index"], r["summary"]["decision_trace"], Path(td)))

    payload = {
        "label": LABEL,
        "source": "docs/post_submission_live_lab_results.json (read only); pcaps verified by SHA-256",
        "ambient_port": AMBIENT_PORT,
        "e1_min_calm_share_from_T15": E1_MIN_CALM_SHARE,
        "runs": out_runs,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=1))
    print(f"wrote {OUT_JSON}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
