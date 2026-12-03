"""Q22/Q23: each rule just below, at and above its threshold, plus the edge cases."""

from itertools import count
from types import SimpleNamespace

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from sentinel.rules import (
    HIT_EVENT_IDS_MAX,
    RULE_FAMILY,
    RULE_IDS,
    BeaconRule,
    BruteForceRule,
    DosFloodRule,
    ExfilRule,
    LateralRule,
    PortScanRule,
    RateZscoreRule,
    RuleEngine,
    RuleThresholds,
    ramp,
)

T = RuleThresholds()
ATTACKER = "205.174.165.73"
VICTIM = "192.168.10.25"
_ids = count()


def ev(ts, src=ATTACKER, dst=VICTIM, port=80, fwd_bytes=100.0, eid=None):
    """A minimal flow with the fields the rules read."""
    return SimpleNamespace(
        id=next(_ids) if eid is None else eid,
        ts=float(ts),
        src_ip=src,
        dst_ip=dst,
        dst_port=port,
        features={"fwd_bytes": fwd_bytes},
    )


def feed(rule, events):
    """Feed events; return the hit for the last one (or None)."""
    hit = None
    for e in events:
        hit = rule.update(e)
    return hit


def test_rule_ids_and_families_are_the_frozen_ones():
    assert RULE_IDS == (
        "port_scan_ports", "brute_force_rate", "dos_flood", "beacon_regular",
        "exfil_volume", "lateral_admin_ports", "rate_zscore",
    )  # fmt: skip
    assert [r.rule_id for r in RuleEngine().rules] == list(RULE_IDS)
    assert RULE_FAMILY["rate_zscore"] == "UNKNOWN"


def test_ramp():
    assert ramp(20, 20, 60) == 0.0
    assert ramp(40, 20, 60) == 0.5
    assert ramp(90, 20, 60) == 1.0


# ---------------------------------------------------------------- port scan


@pytest.mark.parametrize("n_ports, fires", [(19, False), (20, True), (21, True)])
def test_port_scan_threshold(n_ports, fires):
    hit = feed(PortScanRule(T), [ev(i * 0.5, port=1000 + i) for i in range(n_ports)])
    assert (hit is not None) == fires
    if fires:
        assert hit.family == "PORT_SCAN" and hit.value == n_ports
        assert hit.score == pytest.approx(ramp(n_ports, 20, 60))


def test_port_scan_repeated_ports_count_once_and_old_ports_expire():
    rule = PortScanRule(T)
    assert feed(rule, [ev(i, port=1000 + (i % 10)) for i in range(50)]) is None  # only 10 distinct
    rule.reset()
    feed(rule, [ev(i, port=2000 + i) for i in range(19)])  # 19 ports at t = 0..18
    assert rule.update(ev(60.5, port=9999)) is None  # t=0 has left the window


def test_port_scan_counts_per_source():
    rule = PortScanRule(T)
    events = [ev(i * 0.1, src=f"10.0.0.{i % 2}", port=i) for i in range(38)]  # 19 ports each
    assert feed(rule, events) is None


@settings(max_examples=100)
@given(st.lists(st.tuples(st.floats(0, 5), st.integers(0, 40)), min_size=1, max_size=150))
def test_port_scan_equals_brute_force(steps):
    rule, seen, t = PortScanRule(T), [], 0.0
    for gap, port in steps:
        t += gap
        hit = rule.update(ev(t, port=port))
        seen.append((t, port))
        distinct = len({p for ts, p in seen if t - 60 < ts <= t})
        assert (hit is not None) == (distinct >= 20)


# ---------------------------------------------------------------- brute force


@pytest.mark.parametrize("n, fires", [(29, False), (30, True), (31, True)])
def test_brute_force_threshold(n, fires):
    hit = feed(BruteForceRule(T), [ev(i * 1.5, port=22) for i in range(n)])
    assert (hit is not None) == fires
    if fires:
        assert hit.family == "BRUTE_FORCE"


def test_brute_force_needs_a_login_port_and_one_port():
    assert feed(BruteForceRule(T), [ev(i, port=80) for i in range(100)]) is None
    split = [ev(i, port=21 if i % 2 else 22) for i in range(40)]  # 20 per port
    assert feed(BruteForceRule(T), split) is None


def test_brute_force_spread_over_more_than_a_minute():
    assert feed(BruteForceRule(T), [ev(i * 2.1, port=22) for i in range(30)]) is None


# ---------------------------------------------------------------- DoS


@pytest.mark.parametrize("n, fires", [(199, False), (200, True), (201, True)])
def test_dos_threshold(n, fires):
    hit = feed(DosFloodRule(T), [ev(i * 0.04, src=f"1.2.{i % 250}.9") for i in range(n)])
    assert (hit is not None) == fires
    if fires:
        assert hit.family == "DOS" and len(hit.event_ids) == HIT_EVENT_IDS_MAX


def test_dos_needs_ten_seconds():
    assert feed(DosFloodRule(T), [ev(i * 0.06) for i in range(250)]) is None  # 200 flows take 12 s


# ---------------------------------------------------------------- beacon


def _alternating(n_flows, period, cv):
    """Gaps alternate period*(1+cv), period*(1-cv): with an even number of gaps the CV is exactly cv."""
    t, out = 0.0, [ev(0.0, src="192.168.10.17", dst="205.174.165.69")]
    for i in range(n_flows - 1):
        t += period * (1 + cv if i % 2 == 0 else 1 - cv)
        out.append(ev(t, src="192.168.10.17", dst="205.174.165.69"))
    return out


def test_beacon_needs_min_flows():
    assert feed(BeaconRule(T), _alternating(5, 10.0, 0.0)) is None
    hit = feed(BeaconRule(T), _alternating(6, 10.0, 0.0))
    assert hit is not None and hit.family == "BOTNET" and hit.score == 1.0


@pytest.mark.parametrize("cv, fires", [(0.14, True), (0.16, False)])
def test_beacon_cv_threshold(cv, fires):
    hit = feed(BeaconRule(T), _alternating(7, 10.0, cv))
    assert (hit is not None) == fires
    if fires:
        assert hit.value == pytest.approx(cv)


def test_beacon_flows_must_fit_in_the_span():
    # 6 perfectly regular flows, but 400 s apart: only 5 fit inside 1800 s.
    assert feed(BeaconRule(T), [ev(i * 400.0, src="192.168.10.17") for i in range(6)]) is None


def test_beacon_ignores_flows_at_one_instant():
    assert feed(BeaconRule(T), [ev(5.0) for _ in range(10)]) is None


# ---------------------------------------------------------------- exfiltration

INSIDE, OUTSIDE = "192.168.10.30", "8.8.4.4"


@pytest.mark.parametrize("total, fires", [(49_999_999, False), (50_000_000, True)])
def test_exfil_threshold(total, fires):
    flows = [ev(i * 5.0, src=INSIDE, dst=OUTSIDE, fwd_bytes=total / 10) for i in range(10)]
    hit = feed(ExfilRule(T), flows)
    assert (hit is not None) == fires
    if fires:
        assert hit.family == "EXFILTRATION"


def test_exfil_only_internal_to_external():
    big = 60_000_000
    assert ExfilRule(T).update(ev(0, src=INSIDE, dst="192.168.10.99", fwd_bytes=big)) is None
    assert ExfilRule(T).update(ev(0, src=OUTSIDE, dst=INSIDE, fwd_bytes=big)) is None
    assert ExfilRule(T).update(ev(0, src=INSIDE, dst=OUTSIDE, fwd_bytes=big)) is not None


def test_exfil_known_destination_does_not_count():
    rule = ExfilRule(T)
    rule.update(ev(0.0, src=INSIDE, dst=OUTSIDE, fwd_bytes=10))  # first contact
    assert rule.update(ev(300.0, src=INSIDE, dst=OUTSIDE, fwd_bytes=60_000_000)) is None
    assert rule.update(ev(300.0, src=INSIDE, dst="1.1.1.1", fwd_bytes=60_000_000)) is not None


def test_exfil_uses_config_cidrs():
    rule = ExfilRule(RuleThresholds(internal_cidrs=("10.0.0.0/8",)))
    assert rule.update(ev(0, src=INSIDE, dst=OUTSIDE, fwd_bytes=60_000_000)) is None  # 192.168 is external now


# ---------------------------------------------------------------- lateral movement


@pytest.mark.parametrize("hosts, fires", [(4, False), (5, True)])
def test_lateral_threshold(hosts, fires):
    flows = [ev(i * 30.0, src=INSIDE, dst=f"192.168.10.{100 + i}", port=445) for i in range(hosts)]
    hit = feed(LateralRule(T), flows)
    assert (hit is not None) == fires
    if fires:
        assert hit.family == "LATERAL_MOVEMENT"


def test_lateral_needs_admin_ports_internal_hosts_and_600s():
    rule = LateralRule(T)
    assert feed(rule, [ev(i, src=INSIDE, dst=f"192.168.10.{100 + i}", port=80) for i in range(10)]) is None
    assert feed(rule, [ev(20 + i, src=INSIDE, dst=f"8.8.8.{i}", port=22) for i in range(10)]) is None
    spaced = [ev(100 + i * 160.0, src=INSIDE, dst=f"192.168.10.{150 + i}", port=3389) for i in range(5)]
    assert feed(LateralRule(T), spaced) is None  # 5 hosts over 640 s


# ---------------------------------------------------------------- per-host z-score


def _baseline(rule, minutes, per_minute=1, src="192.168.10.40"):
    for m in range(minutes):
        for k in range(per_minute):
            rule.update(ev(m * 60.0 + k, src=src))


@pytest.mark.parametrize("flows_now, fires", [(5, False), (6, True)])
def test_zscore_threshold(flows_now, fires):
    rule = RateZscoreRule(T)
    _baseline(rule, 31)  # minutes 0..30 with one flow each; 30 finished minutes
    hit = None
    for k in range(flows_now - 1):  # minute 30 already has one flow
        hit = rule.update(ev(30 * 60.0 + 1 + k, src="192.168.10.40"))
    # mean 1, std floored at 1: z = flows_now - 1, must be > 4
    assert (hit is not None) == fires
    if fires:
        assert hit.family == "UNKNOWN"


def test_zscore_waits_for_min_history():
    rule = RateZscoreRule(T)
    _baseline(rule, 20)
    assert feed(rule, [ev(20 * 60.0 + i * 0.1, src="192.168.10.40") for i in range(100)]) is None


def test_zscore_counts_empty_minutes_as_zero():
    rule = RateZscoreRule(T)
    rule.update(ev(0.0, src="10.1.1.1"))
    rule.update(ev(60.0 * 40, src="10.1.1.1"))  # 39 empty minutes in between
    stats = rule._hosts["10.1.1.1"].stats
    assert stats.n == 40 and stats.mean == pytest.approx(1 / 40)


# ---------------------------------------------------------------- engine and config


def test_engine_runs_all_rules_and_resets():
    engine = RuleEngine()
    hits = []
    t = 0.0
    for i in range(25):
        t += 0.05 if i % 3 else 0.9  # irregular, so beacon_regular stays quiet
        hits = engine.update(ev(t, port=3000 + i))
    assert [h.rule_id for h in hits] == ["port_scan_ports"]
    engine.reset()
    assert engine.update(ev(0.0, port=1)) == []  # state cleared, time may restart


ALL_RULES = [PortScanRule, BruteForceRule, DosFloodRule, BeaconRule, ExfilRule, LateralRule, RateZscoreRule]


@pytest.mark.parametrize("make", ALL_RULES)
def test_time_going_backwards_raises(make):
    rule = make(T)
    rule.update(ev(10.0, src=INSIDE, dst=OUTSIDE, port=22))
    with pytest.raises(ValueError):
        rule.update(ev(9.0, src=INSIDE, dst=OUTSIDE, port=22))


def test_thresholds_from_config_object_and_dict():
    det = SimpleNamespace(port_scan_ports=15, brute_force_ports=[22], internal_cidrs=["10.0.0.0/8"])
    t = RuleThresholds.from_config(SimpleNamespace(detection=det))
    assert t.port_scan_ports == 15 and t.brute_force_ports == frozenset({22})
    assert t.dos_flows_10s == 200  # missing keys keep the frozen default
    assert RuleThresholds.from_config({"detection": {"zscore": 3.0}}).zscore == 3.0
    with pytest.raises(ValueError):
        T.with_overrides(no_such_key=1)
    assert T.with_overrides(port_scan_ports=10).port_scan_ports == 10
