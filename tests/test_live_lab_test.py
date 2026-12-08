"""Tests for experiments/live_lab_test.py. NO live capture in pytest: only pure functions,
the safety guards, and a loopback-only server bind."""

from __future__ import annotations

import pytest

from dashboard.upload_demo import DecisionRow, UploadDemoResult
from experiments import live_lab_test as lab


def _row(num, score, posture, floor, action, legal=None, service="http"):
    return DecisionRow(
        decision_num=num, demo_tenant="t", demo_service="s", demo_sensitivity_class="S1",
        pcap_flow_index=num - 1, pcap_flow_proto="tcp", pcap_flow_service=service,
        threat_score=score, posture=posture, floor=floor,
        legal_actions=tuple(legal if legal is not None else (action,)), chosen_action=action, final_text="",
    )


def _result(rows):
    return UploadDemoResult(
        pcap_filename="x.pcap", n_packets_total=100, n_packets_used=90, n_packets_skipped_non_ipv4=10,
        n_flows=12, service_counts={"http": 8, "-": 4}, checkpoint_name="c", config_name="cfg", decisions=tuple(rows),
    )


def test_summarise_hand_built():
    rows = [
        _row(1, 0.1, "CALM", "SERVE_CLASSICAL", "SERVE_PQC"),
        _row(2, 0.2, "CALM", "SERVE_PQC", "SERVE_PQC"),
        _row(3, 0.9, "HIGH", "SERVE_HYBRID", "SERVE_HYBRID"),
        _row(4, 0.8, "HIGH", "SERVE_HYBRID", "REKEY_NOW", legal=("SERVE_HYBRID", "REKEY_NOW")),
    ]
    s = lab.summarise(_result(rows))
    assert (s["n_packets_total"], s["n_flows"], s["n_decisions"]) == (100, 12, 4)
    assert s["service_counts"] == {"http": 8, "-": 4}
    assert s["threat_score"]["mean"] == pytest.approx(0.5)
    assert s["threat_score"]["max"] == 0.9
    assert s["threat_score"]["first5"] == [0.1, 0.2, 0.9, 0.8]
    assert s["posture_shares"] == {"CALM": 0.5, "ELEVATED": 0.0, "HIGH": 0.5}
    assert s["first_high_decision"] == 3
    assert s["ratchet_holds"] is True
    assert s["floor_shares"]["SERVE_HYBRID"] == 0.5
    assert s["action_shares"] == {"REKEY_NOW": 0.25, "SERVE_HYBRID": 0.25, "SERVE_PQC": 0.5}
    assert s["below_floor_decisions"] == 0


def test_summarise_ratchet_break_and_no_high():
    rows = [_row(1, 0.9, "HIGH", "SERVE_HYBRID", "SERVE_HYBRID"), _row(2, 0.1, "CALM", "SERVE_PQC", "SERVE_PQC")]
    assert lab.summarise(_result(rows))["ratchet_holds"] is False
    calm = lab.summarise(_result([_row(1, 0.1, "CALM", "SERVE_PQC", "SERVE_PQC")]))
    assert calm["first_high_decision"] is None and calm["ratchet_holds"] is None


def test_below_floor_detected():
    below = _row(1, 0.9, "HIGH", "SERVE_HYBRID", "SERVE_PQC")  # tier 1 < floor tier 2
    illegal = _row(2, 0.1, "CALM", "SERVE_PQC", "REUSE", legal=("SERVE_PQC",))
    ok = _row(3, 0.1, "CALM", "SERVE_PQC", "SERVE_HYBRID")  # above floor is fine
    assert lab.count_below_floor([below, illegal, ok]) == 2


def test_evaluate_expectations_pass_and_fail():
    def run(mode, i, calm, high, first, ratchet, below=0, t=5.0):
        return {"mode": mode, "run_index": i, "analysis_seconds": t,
                "summary": {"posture_shares": {"CALM": calm, "ELEVATED": 0.0, "HIGH": high},
                            "first_high_decision": first, "ratchet_holds": ratchet, "below_floor_decisions": below}}
    good = [run("benign", 1, 1.0, 0.0, None, None), run("scan", 1, 0.3, 0.7, 10, True)]
    ev = lab.evaluate_expectations(good)
    assert all(ev[k]["pass"] for k in ("E1", "E2", "E3", "E4"))
    bad = [run("benign", 1, 0.8, 0.1, 5, True, t=31.0), run("scan", 1, 1.0, 0.0, None, None, below=1)]
    ev = lab.evaluate_expectations(bad)
    assert not any(ev[k]["pass"] for k in ("E1", "E2", "E3", "E4"))


@pytest.mark.parametrize("target", ["192.168.1.1", "8.8.8.8", "localhost", "127.0.0.2", "0.0.0.0", ""])
def test_scan_refuses_non_loopback_target(target):
    with pytest.raises(ValueError):
        lab.scan_traffic(1.0, target=target)
    with pytest.raises(ValueError):
        lab.assert_loopback_target(target)


def test_scan_guard_accepts_loopback_and_validates_args():
    lab.assert_loopback_target("127.0.0.1")
    with pytest.raises(ValueError):
        lab.scan_traffic(1.0, timeout=0.5)
    with pytest.raises(ValueError):
        lab.scan_traffic(1.0, ports=[0, 80])
    with pytest.raises(ValueError):
        lab.scan_traffic(1.0, ports=[1025])


def test_scan_probes_only_requested_ports_on_loopback(monkeypatch):
    seen = []

    class FakeSock:
        def __init__(self, *a, **k): pass
        def settimeout(self, t): assert t <= lab.MAX_SCAN_TIMEOUT_S
        def connect(self, addr): seen.append(addr); raise OSError
        def close(self): pass

    monkeypatch.setattr(lab.socket, "socket", FakeSock)
    n = lab.scan_traffic(5.0, ports=range(1, 21), start_delay=0.0, seed=3)
    assert n == 20 and sorted(p for _, p in seen) == list(range(1, 21))
    assert {h for h, _ in seen} == {"127.0.0.1"}
    assert [p for _, p in seen] != list(range(1, 21))  # shuffled


def test_server_binds_loopback_only():
    server, port = lab.start_local_server()
    try:
        assert server.server_address[0] == "127.0.0.1"
        assert port > 0
    finally:
        lab.stop_local_server(server)


def test_benign_traffic_gets_responses_from_local_server():
    server, port = lab.start_local_server()
    try:
        assert lab.benign_traffic(port, 1.0, rate_per_s=20.0, seed=1) >= 3
    finally:
        lab.stop_local_server(server)


# --- T17 Step 0.5: `key served` column (display only; no live capture) ---


def _served(tier, draws=0):
    return {"key_served": tier, "hybrid_draws": draws}


def test_key_served_hybrid_for_rekey_now_and_reuse_on_hybrid_floor(capsys):
    rows = [
        _row(1, 0.9, "HIGH", "SERVE_HYBRID", "REKEY_NOW", legal=("SERVE_HYBRID", "REKEY_NOW")),
        _row(2, 0.9, "HIGH", "SERVE_HYBRID", "REUSE", legal=("REUSE", "SERVE_HYBRID")),
        _row(3, 0.1, "CALM", "SERVE_CLASSICAL", "SERVE_PQC"),
    ]
    s = lab.summarise(_result(rows), [_served("HYBRID", 1), _served("HYBRID", 0), _served("PQC")])
    assert [r["key_served"] for r in s["decision_trace"]] == ["HYBRID", "HYBRID", "PQC"]
    assert s["keys_served"] == {"CLASSICAL": 0, "PQC": 1, "HYBRID": 2}
    assert s["hybrid_pool_draws"] == 1 and s["served_below_floor_decisions"] == 0
    lab.print_demo_table({"mode": "scan", "summary": s, "analysis_seconds": 1.0})
    out = capsys.readouterr().out
    assert "key served" in out
    assert "REKEY_NOW = fresh key at max(current tier, floor); REUSE = keep the session's existing key (only allowed if its tier >= floor)" in out
    assert "keys served: CLASSICAL 0 / PQC 1 / HYBRID 2; hybrid pool draws 1" in out
    lines = [ln for ln in out.splitlines() if ln.strip().startswith(("1 ", "2 "))]
    assert all(ln.rstrip().endswith("HYBRID") for ln in lines)


def test_served_below_floor_is_asserted():
    rows = [_row(1, 0.9, "HIGH", "SERVE_HYBRID", "REKEY_NOW", legal=("REKEY_NOW",))]
    with pytest.raises(AssertionError):
        lab.summarise(_result(rows), [_served("PQC")])
    with pytest.raises(AssertionError):
        lab.summarise(_result(rows), [])  # length mismatch


def test_summarise_without_served_is_unchanged():
    s = lab.summarise(_result([_row(1, 0.1, "CALM", "SERVE_PQC", "SERVE_PQC")]))
    assert "keys_served" not in s and "key_served" not in s["decision_trace"][0]
