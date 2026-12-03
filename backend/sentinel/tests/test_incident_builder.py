"""Q28: flagged detections become incidents; none lost, none duplicated."""

from types import SimpleNamespace

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from sentinel.incident_builder import IncidentGrouper, StreamIncidentBuilder

A, B, C = "10.0.0.1", "10.0.0.2", "10.0.0.3"
V1, V2 = "192.168.10.25", "192.168.10.26"


def test_same_source_within_gap_joins():
    g = IncidentGrouper(gap_s=120, max_span_s=1800)
    g.add(1, 0.0, A, V1, "PORT_SCAN")
    g.add(2, 100.0, A, V2, "PORT_SCAN")
    g.add(3, 220.0, A, V1, "PORT_SCAN")  # 120 s after event 2: still within gap
    (inc,) = g.flush()
    assert inc.event_ids == (1, 2, 3)
    assert inc.id == "INC-0-1" and inc.start == 0.0 and inc.end == 220.0
    assert inc.hosts == (A, V1, V2) and inc.label_hint == "PORT_SCAN"


def test_gap_too_long_starts_a_new_incident():
    g = IncidentGrouper()
    g.add(1, 0.0, A, V1, "DOS")
    g.add(2, 121.0, A, V1, "DOS")
    assert [i.event_ids for i in g.flush()] == [(1,), (2,)]


def test_shared_destination_needs_the_same_label():
    g = IncidentGrouper()
    g.add(1, 0.0, A, V1, "DOS")
    g.add(2, 1.0, B, V1, "DOS")  # same dst and label: joins
    g.add(3, 2.0, C, V1, "BOTNET")  # same dst, other label: separate
    assert sorted(i.event_ids for i in g.flush()) == [(1, 2), (3,)]


def test_one_detection_can_join_two_incidents_together():
    g = IncidentGrouper()
    g.add(1, 0.0, A, V1, "DOS")
    g.add(2, 1.0, B, V2, "DOS")
    g.add(3, 2.0, A, V2, "DOS")  # shares src with 1, dst+label with 2
    (inc,) = g.flush()
    assert inc.event_ids == (1, 2, 3)


def test_incident_splits_at_max_span():
    g = IncidentGrouper(gap_s=120, max_span_s=300)
    for i in range(10):
        g.add(i, i * 100.0, A, V1, "BRUTE_FORCE")
    incidents = g.flush()
    assert [i.event_ids for i in incidents] == [(0, 1, 2), (3, 4, 5), (6, 7, 8), (9,)]
    assert all(i.end - i.start < 300 for i in incidents)


def test_close_ready_after_gap_and_at_max_span():
    g = IncidentGrouper(gap_s=120, max_span_s=1800)
    g.add(1, 0.0, A, V1, "DOS")
    assert g.close_ready(120.0) == []  # exactly gap_s idle: not yet
    (inc,) = g.close_ready(120.5)
    assert inc.event_ids == (1,)
    g.add(2, 200.0, B, V2, "DOS")
    for t in range(1, 18):  # one flow every 100 s up to t = 1900
        g.add(2 + t, 200.0 + t * 100, B, V2, "DOS")
    (long_one,) = g.close_ready(2000.0)  # still active, but 1800 s old
    assert long_one.start == 200.0
    assert g.open_count == 0


def test_closed_incident_is_never_reopened():
    g = IncidentGrouper()
    g.add(1, 0.0, A, V1, "DOS")
    g.close_ready(500.0)
    g.add(2, 500.0, A, V1, "DOS")  # same keys, but the old incident is closed
    (inc,) = g.flush()
    assert inc.event_ids == (2,) and inc.id == "INC-500-2"


def test_label_hint_is_most_common_with_alphabetical_ties():
    g = IncidentGrouper()
    for i, label in enumerate(["UNKNOWN", "DOS", "UNKNOWN", "DOS"]):
        g.add(i, float(i), A, V1, label)
    assert g.flush()[0].label_hint == "DOS"


def test_bad_input_raises():
    g = IncidentGrouper()
    g.add(1, 10.0, A, V1, "DOS")
    with pytest.raises(ValueError):
        g.add(1, 11.0, A, V1, "DOS")  # duplicate id
    with pytest.raises(ValueError):
        g.add(2, 9.0, A, V1, "DOS")  # time went backwards


detections = st.lists(
    st.tuples(
        st.floats(0, 200),  # gap to the previous detection
        st.sampled_from([A, B, C]),
        st.sampled_from([V1, V2]),
        st.sampled_from(["DOS", "PORT_SCAN"]),
        st.booleans(),  # call close_ready after this one?
    ),
    max_size=120,
)


@settings(max_examples=300)
@given(detections)
def test_every_detection_in_exactly_one_incident(rows):
    g = IncidentGrouper(gap_s=120, max_span_s=600)
    t, out = 0.0, []
    for eid, (gap, src, dst, label, close) in enumerate(rows):
        t += gap
        g.add(eid, t, src, dst, label)
        if close:
            out += g.close_ready(t)
    out += g.flush()
    ids = [e for inc in out for e in inc.event_ids]
    assert sorted(ids) == list(range(len(rows)))  # none lost, none duplicated
    assert len({inc.id for inc in out}) == len(out)
    assert all(inc.end - inc.start < 600 for inc in out)


@settings(max_examples=100)
@given(detections)
def test_grouping_is_deterministic(rows):
    def run():
        g, t = IncidentGrouper(), 0.0
        for eid, (gap, src, dst, label, _) in enumerate(rows):
            t += gap
            g.add(eid, t, src, dst, label)
        return g.flush()

    assert run() == run()


def test_builder_ignores_unflagged_and_checks_ids():
    b = StreamIncidentBuilder()
    event = SimpleNamespace(id=7, src_ip=A, dst_ip=V1)
    b.add(SimpleNamespace(flagged=False, event_id=7, ts=1.0, predicted_label="DOS"), event)
    assert b._grouper.open_count == 0
    with pytest.raises(ValueError):
        b.add(SimpleNamespace(flagged=True, event_id=8, ts=1.0, predicted_label="DOS"), event)


def test_builder_returns_contract_incidents():
    contracts = pytest.importorskip("contracts", reason="needs Person 1's contracts (Q1)")
    b = StreamIncidentBuilder()
    b.add(SimpleNamespace(flagged=True, event_id=1, ts=5.0, predicted_label="DOS"),
          SimpleNamespace(id=1, src_ip=A, dst_ip=V1))  # fmt: skip
    (inc,) = b.flush()
    assert isinstance(inc, contracts.Incident)
    assert inc.id == "INC-5-1" and list(inc.event_ids) == [1]
