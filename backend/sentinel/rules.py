"""Q22 + Q23: the seven detection rules.

Each rule sees one event at a time, in event-time order, and answers
update(event) -> RuleHit | None. State is kept per key (source, destination,
pair...) in the hand-built windows of windows.py, so the cost per event is
constant on average and memory is bounded by the window.

Rule ids, families and thresholds are the frozen ones (Supporting Document 3.2
and 3.4). Threshold names in RuleThresholds are spelled exactly like the
config keys under `detection.`, so RuleThresholds.from_config(cfg) reads
Person 1's AppConfig without any mapping.

    port_scan_ports      PORT_SCAN         distinct dst ports from one src in window_s
    brute_force_rate     BRUTE_FORCE       flows from one src to one login port in window_s
    dos_flood            DOS               flows towards one dst in 10 s
    beacon_regular       BOTNET            >= beacon_min_flows on one (src, dst) pair within
                                           beacon_span_s with gap CV <= beacon_cv
    exfil_volume         EXFILTRATION      outbound bytes from an internal src to a newly
                                           contacted external dst in 300 s
    lateral_admin_ports  LATERAL_MOVEMENT  distinct internal dsts on admin ports from one
                                           internal src in 600 s
    rate_zscore          UNKNOWN           a src's flows this minute vs its own Welford baseline

A rule fires when its measurement is at or above the threshold (at or below
for beacon_regular's CV, strictly above for rate_zscore's z). The hit's score
is a ramp from the threshold (0.0) to three times the threshold (1.0).

WEB_ATTACK has no rule: flow data has no payloads, so only the classifier sees it.

Events are read by attribute only (id, ts, src_ip, dst_ip, dst_port, and
features["fwd_bytes"] for exfiltration), so contracts.Event works as is and
tests can use any small object with those fields.
"""

from __future__ import annotations

import ipaddress
import math
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields
from typing import Any, Protocol

from .windows import GroupedWindow, RunningStats

RULE_IDS: tuple[str, ...] = (
    "port_scan_ports",
    "brute_force_rate",
    "dos_flood",
    "beacon_regular",
    "exfil_volume",
    "lateral_admin_ports",
    "rate_zscore",
)

# Family per rule, as AttackFamily member names (each enum member is also its value).
RULE_FAMILY: dict[str, str] = {
    "port_scan_ports": "PORT_SCAN",
    "brute_force_rate": "BRUTE_FORCE",
    "dos_flood": "DOS",
    "beacon_regular": "BOTNET",
    "exfil_volume": "EXFILTRATION",
    "lateral_admin_ports": "LATERAL_MOVEMENT",
    "rate_zscore": "UNKNOWN",
}

# Fixed windows that are part of the frozen key names (dos_flows_10s and so on).
DOS_WINDOW_S = 10.0
EXFIL_WINDOW_S = 300.0
LATERAL_WINDOW_S = 600.0
BASELINE_BUCKET_S = 60.0  # rate_zscore counts flows per minute
# Smallest standard deviation used by rate_zscore, in flows per minute. Without it a
# perfectly steady host (std 0) would fire on its very next extra flow.
ZSCORE_MIN_STD = 1.0
# A hit carries at most this many event ids: the most recent events of the measurement.
HIT_EVENT_IDS_MAX = 50


class FlowEvent(Protocol):
    """The Event fields the rules read (contracts.Event has all of them)."""

    id: int
    ts: float
    src_ip: str
    dst_ip: str
    dst_port: int
    features: Mapping[str, float]


@dataclass(frozen=True)
class RuleHit:
    """One rule firing on one event.

    score is in [0, 1]; event_ids are the latest events that make up the
    measurement (at most HIT_EVENT_IDS_MAX); value and threshold are the
    measured number and the limit it was compared with.
    """

    rule_id: str
    family: str
    score: float
    event_ids: tuple[int, ...]
    value: float = 0.0
    threshold: float = 0.0


@dataclass(frozen=True)
class RuleThresholds:
    """Rule thresholds. Field names equal the config keys under `detection.`."""

    window_s: float = 60.0
    port_scan_ports: int = 20
    brute_force_attempts: int = 30
    brute_force_ports: frozenset[int] = frozenset({21, 22, 23, 3389, 5900})
    dos_flows_10s: int = 200
    beacon_min_flows: int = 6
    beacon_cv: float = 0.15
    beacon_span_s: float = 1800.0
    exfil_bytes_300s: float = 50_000_000.0
    lateral_hosts_600s: int = 5
    lateral_ports: frozenset[int] = frozenset({22, 135, 445, 3389, 5985})
    zscore: float = 4.0
    min_history: int = 30
    internal_cidrs: tuple[str, ...] = ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")

    def __post_init__(self) -> None:
        # Accept lists from YAML or JSON and store hashable, immutable values.
        object.__setattr__(self, "brute_force_ports", frozenset(int(p) for p in self.brute_force_ports))
        object.__setattr__(self, "lateral_ports", frozenset(int(p) for p in self.lateral_ports))
        object.__setattr__(self, "internal_cidrs", tuple(str(c) for c in self.internal_cidrs))

    @classmethod
    def from_config(cls, cfg: Any) -> RuleThresholds:
        """Read every threshold from cfg.detection (AppConfig, Q3) or a plain dict."""
        det = cfg.detection if hasattr(cfg, "detection") else cfg["detection"]
        get = det.get if isinstance(det, Mapping) else lambda k, d: getattr(det, k, d)
        return cls(**{f.name: get(f.name, f.default) for f in fields(cls)})

    def with_overrides(self, **changes: Any) -> RuleThresholds:
        """A copy with some values changed (Drill's gap finder tries candidates)."""
        values = {f.name: getattr(self, f.name) for f in fields(self)}
        unknown = set(changes) - set(values)
        if unknown:
            raise ValueError(f"unknown threshold(s): {sorted(unknown)}")
        values.update(changes)
        return RuleThresholds(**values)


def ramp(x: float, lo: float, hi: float) -> float:
    """0 at or below lo, 1 at or above hi, linear in between."""
    if x <= lo:
        return 0.0
    if x >= hi or hi <= lo:
        return 1.0
    return (x - lo) / (hi - lo)


class InternalNetworks:
    """Is an address inside internal_cidrs? Results are cached per address."""

    def __init__(self, cidrs: Iterable[str]) -> None:
        self._nets = tuple(ipaddress.ip_network(c, strict=False) for c in cidrs)
        self._cache: dict[str, bool] = {}

    def __call__(self, ip: str) -> bool:
        hit = self._cache.get(ip)
        if hit is None:
            try:
                addr = ipaddress.ip_address(ip)
                hit = any(addr in net for net in self._nets)
            except ValueError:
                hit = False  # not an address we understand: treat as external
            self._cache[ip] = hit
        return hit


class Rule:
    """Base class: one rule, its own state, event time only."""

    rule_id: str = ""

    def __init__(self, thresholds: RuleThresholds) -> None:
        self.thresholds = thresholds
        self.family = RULE_FAMILY[self.rule_id]
        self.reset()

    def reset(self) -> None:
        """Forget all state (a new stream starts)."""
        self._last_ts = -math.inf

    def update(self, event: FlowEvent) -> RuleHit | None:
        """Feed one event; return a RuleHit when the rule fires on it."""
        raise NotImplementedError

    def _check_time(self, ts: float) -> None:
        if ts < self._last_ts:
            raise ValueError(f"{self.rule_id}: event time went backwards: {ts} < {self._last_ts}")
        self._last_ts = ts

    def _hit(self, value: float, threshold: float, score: float, event_ids: Iterable[int]) -> RuleHit:
        ids = tuple(event_ids)[-HIT_EVENT_IDS_MAX:]
        return RuleHit(self.rule_id, self.family, score, ids, float(value), float(threshold))


# ---------------------------------------------------------------- Q22: rules A


class PortScanRule(Rule):
    """port_scan_ports: distinct dst ports from one source in window_s."""

    rule_id = "port_scan_ports"

    def reset(self) -> None:
        super().reset()
        self._w = GroupedWindow(self.thresholds.window_s)

    def update(self, event: FlowEvent) -> RuleHit | None:
        self._check_time(event.ts)
        self._w.add(event.ts, event.src_ip, event.dst_port, event.id)
        n, thr = self._w.distinct(event.src_ip), self.thresholds.port_scan_ports
        if n >= thr:
            return self._hit(n, thr, ramp(n, thr, 3 * thr), self._w.event_ids(event.src_ip, HIT_EVENT_IDS_MAX))
        return None


class BruteForceRule(Rule):
    """brute_force_rate: flows from one source to one login port in window_s.

    The key is (src_ip, dst_port), so a source spraying port 22 across several
    hosts is counted together.
    """

    rule_id = "brute_force_rate"

    def reset(self) -> None:
        super().reset()
        self._w = GroupedWindow(self.thresholds.window_s)

    def update(self, event: FlowEvent) -> RuleHit | None:
        self._check_time(event.ts)
        if event.dst_port not in self.thresholds.brute_force_ports:
            self._w.evict(event.ts)
            return None
        key = (event.src_ip, event.dst_port)
        self._w.add(event.ts, key, event.dst_ip, event.id)
        n, thr = self._w.count(key), self.thresholds.brute_force_attempts
        if n >= thr:
            return self._hit(n, thr, ramp(n, thr, 3 * thr), self._w.event_ids(key, HIT_EVENT_IDS_MAX))
        return None


class DosFloodRule(Rule):
    """dos_flood: flows towards one destination address in 10 s."""

    rule_id = "dos_flood"

    def reset(self) -> None:
        super().reset()
        self._w = GroupedWindow(DOS_WINDOW_S)

    def update(self, event: FlowEvent) -> RuleHit | None:
        self._check_time(event.ts)
        self._w.add(event.ts, event.dst_ip, event.src_ip, event.id)
        n, thr = self._w.count(event.dst_ip), self.thresholds.dos_flows_10s
        if n >= thr:
            return self._hit(n, thr, ramp(n, thr, 3 * thr), self._w.event_ids(event.dst_ip, HIT_EVENT_IDS_MAX))
        return None


# ---------------------------------------------------------------- Q23: rules B


class _PairTimes:
    """Flow start times of one (src, dst) pair inside the beacon span."""

    __slots__ = ("times", "ids", "sumsq")

    def __init__(self) -> None:
        self.times: deque[float] = deque()
        self.ids: deque[int] = deque()
        self.sumsq = 0.0  # sum of squared gaps between consecutive times


class BeaconRule(Rule):
    """beacon_regular: regular flows from one source to one destination.

    For each (src, dst) pair keep the flow start times of the last
    beacon_span_s. Fire when there are at least beacon_min_flows of them and
    the coefficient of variation of the gaps (population std / mean) is at or
    below beacon_cv. The mean gap is (last - first) / (n - 1), exact; the sum
    of squared gaps is kept incrementally. Score: 1 for perfectly regular
    gaps, 0 at the CV threshold.
    """

    rule_id = "beacon_regular"

    def reset(self) -> None:
        super().reset()
        self._order: deque[tuple[float, tuple[str, str]]] = deque()
        self._pairs: dict[tuple[str, str], _PairTimes] = {}

    def _evict(self, now: float) -> None:
        cutoff = now - self.thresholds.beacon_span_s
        order, pairs = self._order, self._pairs
        while order and order[0][0] <= cutoff:
            _, pair = order.popleft()
            state = pairs[pair]
            oldest = state.times.popleft()
            state.ids.popleft()
            if state.times:
                gap = state.times[0] - oldest
                state.sumsq -= gap * gap
            else:
                del pairs[pair]

    def update(self, event: FlowEvent) -> RuleHit | None:
        self._check_time(event.ts)
        self._evict(event.ts)
        pair = (event.src_ip, event.dst_ip)
        state = self._pairs.get(pair)
        if state is None:
            state = self._pairs[pair] = _PairTimes()
        if state.times:
            gap = event.ts - state.times[-1]
            state.sumsq += gap * gap
        state.times.append(event.ts)
        state.ids.append(event.id)
        self._order.append((event.ts, pair))

        thr = self.thresholds
        n = len(state.times)
        if n < thr.beacon_min_flows:
            return None
        gaps = n - 1
        mean = (state.times[-1] - state.times[0]) / gaps
        if mean <= 0:
            return None  # all flows at the same instant: not a beacon
        var = max(state.sumsq / gaps - mean * mean, 0.0)
        cv = math.sqrt(var) / mean
        if cv <= thr.beacon_cv:
            score = 1.0 - cv / thr.beacon_cv if thr.beacon_cv > 0 else 1.0
            return self._hit(cv, thr.beacon_cv, score, state.ids)
        return None


class _NewPair:
    """Bytes sent on a newly contacted (src, dst) pair while it is still new."""

    __slots__ = ("total", "ids")

    def __init__(self) -> None:
        self.total = 0.0
        self.ids: deque[int] = deque(maxlen=HIT_EVENT_IDS_MAX)


class ExfilRule(Rule):
    """exfil_volume: outbound bytes from an internal source to a new external address.

    Outbound bytes are the flow's fwd_bytes, for flows whose source is internal
    and whose destination is external (internal_cidrs). A destination is "new"
    for a source during the 300 s after their first flow in this stream. The
    rule fires when the bytes sent on a new pair reach exfil_bytes_300s.

    Remembered pairs are kept for the whole stream (bounded by how many
    internal-to-external pairs exist). Known limit: at the start of a stream
    every destination is new for 300 s.
    """

    rule_id = "exfil_volume"

    def reset(self) -> None:
        super().reset()
        self._internal = InternalNetworks(self.thresholds.internal_cidrs)
        self._seen: set[tuple[str, str]] = set()
        self._new: dict[tuple[str, str], _NewPair] = {}
        self._expiry: deque[tuple[float, tuple[str, str]]] = deque()

    def update(self, event: FlowEvent) -> RuleHit | None:
        self._check_time(event.ts)
        cutoff = event.ts - EXFIL_WINDOW_S
        while self._expiry and self._expiry[0][0] <= cutoff:
            self._new.pop(self._expiry.popleft()[1], None)

        if not self._internal(event.src_ip) or self._internal(event.dst_ip):
            return None
        pair = (event.src_ip, event.dst_ip)
        if pair not in self._seen:
            self._seen.add(pair)
            self._new[pair] = _NewPair()
            self._expiry.append((event.ts, pair))
        state = self._new.get(pair)
        if state is None:
            return None  # first contact was more than 300 s ago: a known destination
        state.total += float(event.features.get("fwd_bytes", 0.0))
        state.ids.append(event.id)
        thr = self.thresholds.exfil_bytes_300s
        if state.total >= thr:
            return self._hit(state.total, thr, ramp(state.total, thr, 3 * thr), state.ids)
        return None


class LateralRule(Rule):
    """lateral_admin_ports: distinct internal hosts on admin ports from one internal source in 600 s."""

    rule_id = "lateral_admin_ports"

    def reset(self) -> None:
        super().reset()
        self._internal = InternalNetworks(self.thresholds.internal_cidrs)
        self._w = GroupedWindow(LATERAL_WINDOW_S)

    def update(self, event: FlowEvent) -> RuleHit | None:
        self._check_time(event.ts)
        if not (
            event.dst_port in self.thresholds.lateral_ports
            and self._internal(event.src_ip)
            and self._internal(event.dst_ip)
        ):
            self._w.evict(event.ts)
            return None
        self._w.add(event.ts, event.src_ip, event.dst_ip, event.id)
        n, thr = self._w.distinct(event.src_ip), self.thresholds.lateral_hosts_600s
        if n >= thr:
            return self._hit(n, thr, ramp(n, thr, 3 * thr), self._w.event_ids(event.src_ip, HIT_EVENT_IDS_MAX))
        return None


class _HostBaseline:
    """One source's flows-per-minute baseline."""

    __slots__ = ("minute", "count", "stats", "ids")

    def __init__(self, minute: int) -> None:
        self.minute = minute
        self.count = 0
        self.stats = RunningStats()
        self.ids: deque[int] = deque(maxlen=HIT_EVENT_IDS_MAX)


class RateZscoreRule(Rule):
    """rate_zscore: a source whose flows this minute are far above its own baseline.

    Minutes are fixed 60 s buckets of event time (floor(ts / 60)). When a
    minute ends its count goes into the host's Welford statistics; minutes
    with no flows in between count as zeros. After min_history finished
    minutes, the rule fires when (count this minute - mean) / std > zscore,
    with std at least ZSCORE_MIN_STD. Family UNKNOWN: a hint for the anomaly path.
    """

    rule_id = "rate_zscore"

    def reset(self) -> None:
        super().reset()
        self._hosts: dict[str, _HostBaseline] = {}

    def update(self, event: FlowEvent) -> RuleHit | None:
        self._check_time(event.ts)
        minute = math.floor(event.ts / BASELINE_BUCKET_S)
        host = self._hosts.get(event.src_ip)
        if host is None:
            host = self._hosts[event.src_ip] = _HostBaseline(minute)
        elif minute > host.minute:
            host.stats.push(host.count)
            host.stats.push_repeated(0.0, minute - host.minute - 1)
            host.minute, host.count = minute, 0
            host.ids.clear()
        host.count += 1
        host.ids.append(event.id)

        thr = self.thresholds
        if host.stats.n < thr.min_history:
            return None
        std = max(host.stats.std, ZSCORE_MIN_STD)
        z = (host.count - host.stats.mean) / std
        if z > thr.zscore:
            return self._hit(z, thr.zscore, ramp(z, thr.zscore, 3 * thr.zscore), host.ids)
        return None


RULE_CLASSES: tuple[type[Rule], ...] = (
    PortScanRule,
    BruteForceRule,
    DosFloodRule,
    BeaconRule,
    ExfilRule,
    LateralRule,
    RateZscoreRule,
)


class RuleEngine:
    """Runs all seven rules over one stream, in RULE_IDS order."""

    def __init__(self, thresholds: RuleThresholds | None = None) -> None:
        self.thresholds = thresholds or RuleThresholds()
        self.rules: tuple[Rule, ...] = tuple(cls(self.thresholds) for cls in RULE_CLASSES)

    @classmethod
    def from_config(cls, cfg: Any) -> RuleEngine:
        """Build with the thresholds in cfg.detection."""
        return cls(RuleThresholds.from_config(cfg))

    def update(self, event: FlowEvent) -> list[RuleHit]:
        """Every rule that fires on this event (empty list if none)."""
        hits = []
        for rule in self.rules:
            hit = rule.update(event)
            if hit is not None:
                hits.append(hit)
        return hits

    def reset(self) -> None:
        """Forget all state in every rule."""
        for rule in self.rules:
            rule.reset()
