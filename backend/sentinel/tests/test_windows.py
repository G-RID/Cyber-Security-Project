"""Q21: every sliding-window primitive equals a brute-force recomputation."""

import math
import statistics

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from sentinel.windows import GroupedWindow, RunningStats, SlidingCounter, SlidingDistinct, SlidingSum

WINDOW = 10.0

# Sorted event times built from non-negative gaps (duplicates allowed), plus small keys.
gaps = st.lists(st.floats(min_value=0, max_value=8, allow_nan=False), min_size=1, max_size=120)
keys = st.integers(min_value=0, max_value=5)


def _times(gap_list):
    t, out = 1_000.0, []
    for g in gap_list:
        t += g
        out.append(t)
    return out


def _in_window(items, now):
    """Brute force: items whose ts is in (now - WINDOW, now]."""
    return [it for it in items if now - WINDOW < it[0] <= now]


@settings(max_examples=200)
@given(gaps, st.data())
def test_counter_and_distinct_equal_brute_force(gap_list, data):
    times = _times(gap_list)
    ks = data.draw(st.lists(keys, min_size=len(times), max_size=len(times)))
    counter, distinct = SlidingCounter(WINDOW), SlidingDistinct(WINDOW)
    seen = []
    for ts, k in zip(times, ks, strict=True):
        counter.add(ts, k)
        distinct.add(ts, k)
        seen.append((ts, k))
        live = _in_window(seen, ts)
        assert counter.total() == len(live)
        assert distinct.distinct() == len({key for _, key in live})
        for key in range(6):
            assert counter.count(key) == sum(1 for _, x in live if x == key)
            assert (key in distinct) == any(x == key for _, x in live)


@settings(max_examples=200)
@given(gaps, st.data())
def test_sum_equals_brute_force(gap_list, data):
    times = _times(gap_list)
    values = data.draw(st.lists(st.floats(min_value=0, max_value=1e7), min_size=len(times), max_size=len(times)))
    window, seen = SlidingSum(WINDOW), []
    for ts, v in zip(times, values, strict=True):
        window.add(ts, v)
        seen.append((ts, v))
        expected = math.fsum(v for _, v in _in_window(seen, ts))
        assert window.total() == pytest.approx(expected, rel=1e-9, abs=1e-3)


@settings(max_examples=200)
@given(gaps, st.data())
def test_grouped_window_equals_brute_force(gap_list, data):
    times = _times(gap_list)
    n = len(times)
    groups = data.draw(st.lists(st.integers(0, 3), min_size=n, max_size=n))
    items = data.draw(st.lists(keys, min_size=n, max_size=n))
    w, seen = GroupedWindow(WINDOW), []
    for eid, (ts, g, it) in enumerate(zip(times, groups, items, strict=True)):
        w.add(ts, g, it, eid)
        seen.append((ts, g, it, eid))
        live = _in_window(seen, ts)
        for group in range(4):
            mine = [x for x in live if x[1] == group]
            assert w.count(group) == len(mine)
            assert w.distinct(group) == len({x[2] for x in mine})
            assert w.event_ids(group) == tuple(x[3] for x in mine)
            assert w.event_ids(group, limit=2) == tuple(x[3] for x in mine)[-2:]
        assert w.groups() == len({x[1] for x in live})


def test_item_counts_for_exactly_window_s():
    c = SlidingCounter(10.0)
    c.add(100.0, "a")
    c.evict(109.999)
    assert c.count("a") == 1
    c.evict(110.0)  # half-open: in the window during [100, 110)
    assert c.count("a") == 0


def test_memory_is_bounded_by_the_window():
    w, s = GroupedWindow(5.0), SlidingSum(5.0)
    for i in range(10_000):
        w.add(i * 0.01, i % 7, i % 13, i)
        s.add(i * 0.01, 1.0)
    assert len(w) == 500 and len(s) == 500
    w.evict(10_000.0)
    s.evict(10_000.0)
    assert len(w) == 0 and w.groups() == 0 and s.total() == 0.0


@pytest.mark.parametrize("make", [SlidingCounter, SlidingDistinct, SlidingSum, GroupedWindow])
def test_time_going_backwards_raises(make):
    w = make(10.0)
    w.add(5.0, 1)
    with pytest.raises(ValueError):
        w.add(4.0, 1)
    with pytest.raises(ValueError):
        w.evict(4.999)


@pytest.mark.parametrize("bad", [0, -1, math.inf, math.nan])
def test_window_must_be_positive_and_finite(bad):
    with pytest.raises(ValueError):
        SlidingCounter(bad)


@settings(max_examples=200)
@given(st.lists(st.floats(min_value=-1e6, max_value=1e6), min_size=0, max_size=200))
def test_running_stats_equal_statistics_module(values):
    rs = RunningStats()
    for v in values:
        rs.push(v)
    assert rs.n == len(values)
    if values:
        assert rs.mean == pytest.approx(statistics.fmean(values), rel=1e-9, abs=1e-6)
    if len(values) > 1:
        assert rs.variance == pytest.approx(statistics.variance(values), rel=1e-6, abs=1e-3)
    else:
        assert rs.variance == 0.0


@settings(max_examples=200)
@given(
    st.lists(st.floats(min_value=0, max_value=1e4), max_size=50),
    st.floats(min_value=0, max_value=1e4),
    st.integers(min_value=0, max_value=500),
)
def test_push_repeated_equals_pushing_k_times(prefix, x, k):
    a, b = RunningStats(), RunningStats()
    for v in prefix:
        a.push(v)
        b.push(v)
    a.push_repeated(x, k)
    for _ in range(k):
        b.push(x)
    assert a.n == b.n
    assert a.mean == pytest.approx(b.mean, rel=1e-9, abs=1e-9)
    assert a.variance == pytest.approx(b.variance, rel=1e-6, abs=1e-6)
