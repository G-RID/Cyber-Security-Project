"""Q28: the union-find incident builder.

Flagged detections become incidents:

* Two flagged detections join the same incident when they share a source
  address within gap_s of each other, or share a destination address AND a
  label hint within gap_s of each other (single linkage, so chains join).
* An incident never spans max_span_s or more: a detection that would stretch
  it that far starts a new incident instead (the split).
* close_ready(now_ts) closes incidents whose last flagged flow is more than
  gap_s old, and incidents that have reached max_span_s; flush() closes the rest.

Every flagged detection ends up in exactly one incident: none lost, none
duplicated (property-tested).

Two layers:
    IncidentGrouper        the algorithm on plain values (event_id, ts, src_ip,
                           dst_ip, label); needs no other module
    StreamIncidentBuilder  implements the IncidentBuilder Protocol:
                           add(detection, event), close_ready(now_ts), flush(),
                           returning contracts.Incident objects
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Any

from .unionfind import UnionFind


@dataclass(frozen=True)
class IncidentDraft:
    """An incident before it becomes a contracts.Incident."""

    id: str
    hosts: tuple[str, ...]
    start: float
    end: float
    event_ids: tuple[int, ...]
    label_hint: str


class _OpenIncident:
    """Bookkeeping for one open component of the union-find."""

    __slots__ = ("start", "end", "members", "hosts", "labels")

    def __init__(self, event_id: int, ts: float, src_ip: str, dst_ip: str, label: str) -> None:
        self.start = ts
        self.end = ts
        self.members = [event_id]
        self.hosts = {src_ip, dst_ip}
        self.labels = Counter({label: 1})

    def absorb(self, other: _OpenIncident) -> None:
        self.start = min(self.start, other.start)
        self.end = max(self.end, other.end)
        self.members.extend(other.members)
        self.hosts |= other.hosts
        self.labels.update(other.labels)


def _label_name(label: Any) -> str:
    """AttackFamily member or plain string -> its name."""
    return str(getattr(label, "value", label))


def most_common_label(labels: Counter) -> str:
    """Most frequent label; ties go to the alphabetically first name (deterministic)."""
    return min(labels.items(), key=lambda kv: (-kv[1], kv[0]))[0]


class IncidentGrouper:
    """Groups flagged detections into incidents with a hand-written union-find."""

    def __init__(self, gap_s: float = 120.0, max_span_s: float = 1800.0) -> None:
        if gap_s <= 0 or max_span_s <= 0:
            raise ValueError("gap_s and max_span_s must be positive")
        self.gap_s = float(gap_s)
        self.max_span_s = float(max_span_s)
        self._uf = UnionFind()
        self._open: dict[int, _OpenIncident] = {}  # root event id -> incident
        self._last: dict[tuple, tuple[int, float]] = {}  # merge key -> (event id, ts)
        self._now = -math.inf
        self._counter = 0

    @property
    def open_count(self) -> int:
        """Number of incidents still open."""
        return len(self._open)

    def add(self, event_id: int, ts: float, src_ip: str, dst_ip: str, label: str) -> None:
        """Add one flagged detection. Times must not go backwards; ids must be new."""
        if math.isnan(ts) or ts < self._now:
            raise ValueError(f"detection time went backwards or is NaN: {ts} < {self._now}")
        if event_id in self._uf:
            raise ValueError(f"event {event_id} was already added")
        self._now = ts
        label = _label_name(label)
        self._uf.add(event_id)
        self._open[event_id] = _OpenIncident(event_id, ts, src_ip, dst_ip, label)

        for key in (("src", src_ip), ("dst", dst_ip, label)):
            previous = self._last.get(key)
            if previous is not None:
                prev_id, prev_ts = previous
                # prev_id is gone from the union-find once its incident closed.
                if ts - prev_ts <= self.gap_s and prev_id in self._uf:
                    self._try_union(event_id, prev_id)
            self._last[key] = (event_id, ts)

    def _try_union(self, a: int, b: int) -> None:
        ra, rb = self._uf.find(a), self._uf.find(b)
        if ra == rb:
            return
        ia, ib = self._open[ra], self._open[rb]
        if max(ia.end, ib.end) - min(ia.start, ib.start) >= self.max_span_s:
            return  # merging would reach max_span_s: keep them apart (the split)
        root = self._uf.union(ra, rb)
        keep, drop = (ia, rb) if root == ra else (ib, ra)
        keep.absorb(self._open.pop(drop))

    def close_ready(self, now_ts: float) -> list[IncidentDraft]:
        """Close incidents idle for more than gap_s, or that reached max_span_s, at now_ts."""
        ready = [
            root
            for root, inc in self._open.items()
            if now_ts - inc.end > self.gap_s or now_ts - inc.start >= self.max_span_s
        ]
        drafts = self._close(ready)
        # Merge keys older than gap_s can never link again: drop them to bound memory.
        stale = [k for k, (_, t) in self._last.items() if now_ts - t > self.gap_s]
        for k in stale:
            del self._last[k]
        return drafts

    def flush(self) -> list[IncidentDraft]:
        """Close every open incident (end of a stream)."""
        drafts = self._close(list(self._open))
        self._last.clear()
        return drafts

    def _close(self, roots: list[int]) -> list[IncidentDraft]:
        # Deterministic order: by start time, then by first event id.
        roots.sort(key=lambda r: (self._open[r].start, min(self._open[r].members)))
        drafts = []
        for root in roots:
            inc = self._open.pop(root)
            self._uf.forget(inc.members)
            self._counter += 1
            drafts.append(
                IncidentDraft(
                    id=f"INC-{int(inc.start)}-{self._counter}",
                    hosts=tuple(sorted(inc.hosts)),
                    start=inc.start,
                    end=inc.end,
                    event_ids=tuple(sorted(inc.members)),
                    label_hint=most_common_label(inc.labels),
                )
            )
        return drafts


def draft_to_incident(draft: IncidentDraft) -> Any:
    """Build the contract Incident (status OPEN, severity empty: Inquest decides it)."""
    from contracts import Incident, IncidentStatus  # Person 1's contract (Q1)

    return Incident(
        id=draft.id,
        hosts=list(draft.hosts),
        start=draft.start,
        end=draft.end,
        status=IncidentStatus.OPEN,
        severity=None,
        event_ids=list(draft.event_ids),
        label_hint=draft.label_hint,
    )


class StreamIncidentBuilder:
    """Implements the IncidentBuilder Protocol: add, close_ready, flush."""

    def __init__(self, gap_s: float = 120.0, max_span_s: float = 1800.0) -> None:
        self._grouper = IncidentGrouper(gap_s, max_span_s)

    @classmethod
    def from_config(cls, cfg: Any) -> StreamIncidentBuilder:
        """Use cfg.incident.gap_s and cfg.incident.max_span_s."""
        return cls(cfg.incident.gap_s, cfg.incident.max_span_s)

    def add(self, detection: Any, event: Any) -> None:
        """Add a flagged detection with its event. Unflagged detections are ignored."""
        if not detection.flagged:
            return
        if detection.event_id != event.id:
            raise ValueError(f"detection is for event {detection.event_id}, got event {event.id}")
        self._grouper.add(event.id, detection.ts, event.src_ip, event.dst_ip, detection.predicted_label)

    def close_ready(self, now_ts: float) -> list[Any]:
        """Incidents ready to close at now_ts, as contracts.Incident."""
        return [draft_to_incident(d) for d in self._grouper.close_ready(now_ts)]

    def flush(self) -> list[Any]:
        """Close everything still open, as contracts.Incident."""
        return [draft_to_incident(d) for d in self._grouper.flush()]
