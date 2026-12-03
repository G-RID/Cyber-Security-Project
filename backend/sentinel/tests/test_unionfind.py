"""Q28: the hand-written union-find agrees with a naive set merge."""

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from sentinel.unionfind import UnionFind


def _naive_components(n, pairs):
    sets = [{i} for i in range(n)]
    for a, b in pairs:
        sa = next(s for s in sets if a in s)
        sb = next(s for s in sets if b in s)
        if sa is not sb:
            sa |= sb
            sets.remove(sb)
    return {frozenset(s) for s in sets}


pairs_case = st.integers(1, 40).flatmap(
    lambda n: st.tuples(
        st.just(n),
        st.lists(st.tuples(st.integers(0, n - 1), st.integers(0, n - 1)), max_size=80),
    )
)


@settings(max_examples=300)
@given(pairs_case)
def test_components_equal_naive_merge(case):
    n, pairs = case
    uf = UnionFind(range(n))
    for a, b in pairs:
        uf.union(a, b)
    expected = _naive_components(n, pairs)
    assert {frozenset(c) for c in uf.components()} == expected
    for comp in expected:
        members = sorted(comp)
        assert all(uf.connected(members[0], m) for m in members)
        assert uf.set_size(members[0]) == len(comp)
    assert len(uf) == n


def test_path_compression_flattens_the_tree():
    uf = UnionFind(range(6))
    for i in range(5):
        uf._parent[i] = i + 1  # build a chain 0 -> 1 -> ... -> 5 by hand
    uf._size = {5: 6}
    assert uf.find(0) == 5
    assert all(uf._parent[i] == 5 for i in range(6))


def test_union_by_size_hangs_small_under_large():
    uf = UnionFind("abcd")
    uf.union("a", "b")
    uf.union("a", "c")
    root = uf.union("d", "a")  # d is smaller, so a's root stays
    assert root == uf.find("a") == uf.find("d")
    assert uf.set_size("d") == 4


def test_add_twice_and_unknown_item():
    uf = UnionFind()
    assert uf.add(1) is True
    assert uf.add(1) is False
    with pytest.raises(KeyError):
        uf.find(2)


def test_forget_removes_a_whole_set_only():
    uf = UnionFind(range(5))
    uf.union(0, 1)
    uf.union(1, 2)
    with pytest.raises(ValueError):
        uf.forget([0, 1])  # not the whole set
    uf.forget([2, 0, 1])
    assert 0 not in uf and len(uf) == 2
    assert {frozenset(c) for c in uf.components()} == {frozenset({3}), frozenset({4})}
