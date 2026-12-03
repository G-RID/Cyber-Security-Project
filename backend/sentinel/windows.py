"""Q21: sliding-window primitives, written by hand.

Every window runs on event time (seconds since epoch, a float), never the wall
clock. An item added at time ts counts for exactly window_s seconds: it is in
the window at every time `now` in the half-open interval [ts, ts + window_s).
So evict(now) removes every item with ts <= now - window_s.

Each item is appended once and popped once, so the cost per event is constant
on average, and memory is bounded by the number of items inside the window.

Time must not go backwards. A timestamp lower than the latest one seen raises
ValueError (the replay and the Drill mixer both guarantee order).

Classes:
    SlidingCounter  how many items per key are in the window
    SlidingDistinct how many different keys are in the window
    SlidingSum      the sum of values in the window (bytes, for example)
    GroupedWindow   per group: item count, distinct items and event ids
                    ("how many different ports did this source hit?")
    RunningStats    Welford running mean and variance (per-host baseline)
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Hashable


class _EventClock:
    """Holds window_s and the latest event time; refuses to go backwards."""

    __slots__ = ("window_s", "_now")

    def __init__(self, window_s: float) -> None:
        window_s = float(window_s)
        if not (window_s > 0 and math.isfinite(window_s)):
            raise ValueError(f"window_s must be a positive finite number, got {window_s}")
        self.window_s = window_s
        self._now = -math.inf

    @property
    def now(self) -> float:
        """The latest event time seen (minus infinity before the first)."""
        return self._now

    def _advance(self, ts: float) -> float:
        """Move the clock to ts and return the eviction cutoff (ts - window_s)."""
        if math.isnan(ts):
            raise ValueError("event time is NaN")
        if ts < self._now:
            raise ValueError(f"event time went backwards: {ts} < {self._now}")
        self._now = ts
        return ts - self.window_s


class SlidingCounter(_EventClock):
    """Counts items per key over the last window_s seconds of event time.

    A deque of (ts, key) in arrival order plus a dict of counts. A key leaves
    the dict only when its count reaches zero.
    """

    __slots__ = ("_items", "_counts")

    def __init__(self, window_s: float) -> None:
        super().__init__(window_s)
        self._items: deque[tuple[float, Hashable]] = deque()
        self._counts: dict[Hashable, int] = {}

    def add(self, ts: float, key: Hashable) -> None:
        """Evict what has left the window at ts, then add one item for key."""
        self.evict(ts)
        self._items.append((ts, key))
        self._counts[key] = self._counts.get(key, 0) + 1

    def evict(self, now: float) -> None:
        """Remove every item with ts <= now - window_s."""
        cutoff = self._advance(now)
        items, counts = self._items, self._counts
        while items and items[0][0] <= cutoff:
            _, key = items.popleft()
            left = counts[key] - 1
            if left:
                counts[key] = left
            else:
                del counts[key]

    def count(self, key: Hashable) -> int:
        """Number of items for key currently in the window."""
        return self._counts.get(key, 0)

    def total(self) -> int:
        """Number of items currently in the window."""
        return len(self._items)

    def __len__(self) -> int:
        return len(self._items)


class SlidingDistinct(SlidingCounter):
    """How many different keys (ports, hosts) are in the window."""

    __slots__ = ()

    def distinct(self) -> int:
        """Number of different keys currently in the window."""
        return len(self._counts)

    def __contains__(self, key: object) -> bool:
        return key in self._counts


class SlidingSum(_EventClock):
    """Sum of values (for example bytes) over the last window_s seconds."""

    __slots__ = ("_items", "_total")

    def __init__(self, window_s: float) -> None:
        super().__init__(window_s)
        self._items: deque[tuple[float, float]] = deque()
        self._total = 0.0

    def add(self, ts: float, value: float) -> None:
        """Evict what has left the window at ts, then add value."""
        self.evict(ts)
        value = float(value)
        self._items.append((ts, value))
        self._total += value

    def evict(self, now: float) -> None:
        """Remove every value with ts <= now - window_s."""
        cutoff = self._advance(now)
        items = self._items
        while items and items[0][0] <= cutoff:
            self._total -= items.popleft()[1]
        if not items:
            self._total = 0.0  # drop any floating-point residue

    def total(self) -> float:
        """Sum of the values currently in the window."""
        return self._total

    def __len__(self) -> int:
        return len(self._items)


class _Group:
    """State of one group inside a GroupedWindow."""

    __slots__ = ("items", "event_ids")

    def __init__(self) -> None:
        self.items: dict[Hashable, int] = {}
        self.event_ids: deque[int | None] = deque()


class GroupedWindow(_EventClock):
    """Per-group counts over one shared window.

    One global deque of (ts, group, item) drives eviction, so a group that
    goes quiet is still cleaned up and memory stays bounded by the window.
    Per group it keeps how many entries it has, how many different items,
    and the event ids in arrival order.

    Example: group = source address, item = destination port gives "distinct
    ports from one source in the last 60 s".
    """

    __slots__ = ("_items", "_groups")

    def __init__(self, window_s: float) -> None:
        super().__init__(window_s)
        self._items: deque[tuple[float, Hashable, Hashable]] = deque()
        self._groups: dict[Hashable, _Group] = {}

    def add(self, ts: float, group: Hashable, item: Hashable = None, event_id: int | None = None) -> None:
        """Evict what has left the window at ts, then add item to group."""
        self.evict(ts)
        state = self._groups.get(group)
        if state is None:
            state = self._groups[group] = _Group()
        self._items.append((ts, group, item))
        state.items[item] = state.items.get(item, 0) + 1
        state.event_ids.append(event_id)

    def evict(self, now: float) -> None:
        """Remove every entry with ts <= now - window_s."""
        cutoff = self._advance(now)
        items, groups = self._items, self._groups
        while items and items[0][0] <= cutoff:
            _, group, item = items.popleft()
            state = groups[group]
            # Global order is time order, so this entry is its group's oldest.
            state.event_ids.popleft()
            left = state.items[item] - 1
            if left:
                state.items[item] = left
            else:
                del state.items[item]
                if not state.items:
                    del groups[group]

    def count(self, group: Hashable) -> int:
        """Number of entries for group in the window."""
        state = self._groups.get(group)
        return len(state.event_ids) if state else 0

    def distinct(self, group: Hashable) -> int:
        """Number of different items for group in the window."""
        state = self._groups.get(group)
        return len(state.items) if state else 0

    def event_ids(self, group: Hashable, limit: int | None = None) -> tuple[int, ...]:
        """Event ids of group in arrival order; with limit, only the latest `limit`."""
        state = self._groups.get(group)
        if not state:
            return ()
        ids = [i for i in state.event_ids if i is not None]
        if limit is not None:
            ids = ids[-limit:] if limit > 0 else []
        return tuple(ids)

    def groups(self) -> int:
        """Number of groups with at least one entry in the window."""
        return len(self._groups)

    def __len__(self) -> int:
        return len(self._items)


class RunningStats:
    """Welford running mean and variance, one value at a time.

    Update for a new value x:
        n += 1; delta = x - mean; mean += delta / n; m2 += delta * (x - mean)
    variance (sample, ddof=1) = m2 / (n - 1).
    push_repeated adds the same value k times in O(1) with Chan's merge formula,
    which the per-host baseline uses for runs of empty minutes.
    """

    __slots__ = ("n", "mean", "_m2")

    def __init__(self) -> None:
        self.n = 0
        self.mean = 0.0
        self._m2 = 0.0

    def push(self, x: float) -> None:
        """Add one value."""
        x = float(x)
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        self._m2 += delta * (x - self.mean)

    def push_repeated(self, x: float, k: int) -> None:
        """Add the value x, k times (same result as k calls to push)."""
        if k < 0:
            raise ValueError(f"k must be >= 0, got {k}")
        if k == 0:
            return
        x = float(x)
        n_a = self.n
        n = n_a + k
        delta = x - self.mean
        self.mean += delta * k / n
        self._m2 += delta * delta * n_a * k / n
        self.n = n

    @property
    def variance(self) -> float:
        """Sample variance (ddof=1); 0.0 with fewer than two values."""
        return self._m2 / (self.n - 1) if self.n > 1 else 0.0

    @property
    def std(self) -> float:
        """Sample standard deviation."""
        return math.sqrt(max(self.variance, 0.0))
