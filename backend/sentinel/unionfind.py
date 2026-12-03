"""Q28: union-find (disjoint sets), written by hand. No library.

parent and size dictionaries; find with path compression; union by size.
Both operations are close to O(1) amortised (inverse Ackermann).

The incident builder adds one node per flagged detection, unions nodes that
belong together, and forgets a whole component once its incident is closed so
memory stays bounded by the open incidents.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable


class UnionFind:
    """Disjoint sets over hashable items."""

    __slots__ = ("_parent", "_size")

    def __init__(self, items: Iterable[Hashable] = ()) -> None:
        self._parent: dict[Hashable, Hashable] = {}
        self._size: dict[Hashable, int] = {}
        for item in items:
            self.add(item)

    def add(self, item: Hashable) -> bool:
        """Add item as its own set. Returns False if it was already present."""
        if item in self._parent:
            return False
        self._parent[item] = item
        self._size[item] = 1
        return True

    def find(self, item: Hashable) -> Hashable:
        """Root of item's set. Raises KeyError for an unknown item."""
        parent = self._parent
        root = item
        while parent[root] != root:
            root = parent[root]
        # Path compression: point every node on the path straight at the root.
        while parent[item] != root:
            parent[item], item = root, parent[item]
        return root

    def union(self, a: Hashable, b: Hashable) -> Hashable:
        """Merge the sets of a and b; returns the root of the merged set.

        Union by size: the smaller tree hangs under the larger one. On a tie
        the root of a wins, so the result is deterministic.
        """
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return ra
        if self._size[ra] < self._size[rb]:
            ra, rb = rb, ra
        self._parent[rb] = ra
        self._size[ra] += self._size.pop(rb)
        return ra

    def connected(self, a: Hashable, b: Hashable) -> bool:
        """True when a and b are in the same set."""
        return self.find(a) == self.find(b)

    def set_size(self, item: Hashable) -> int:
        """Number of items in item's set."""
        return self._size[self.find(item)]

    def components(self) -> list[list[Hashable]]:
        """Every set as a list, members in insertion order, sets ordered by first member."""
        groups: dict[Hashable, list[Hashable]] = {}
        for item in self._parent:
            groups.setdefault(self.find(item), []).append(item)
        return list(groups.values())

    def forget(self, members: Iterable[Hashable]) -> None:
        """Remove a whole set. members must be exactly every item of one set.

        Removing only part of a set would leave nodes pointing at deleted
        parents, so this checks that the members form one complete set.
        """
        members = list(members)
        if not members:
            return
        root = self.find(members[0])
        if len(set(members)) != self._size[root] or any(self.find(m) != root for m in members):
            raise ValueError("forget() needs every member of exactly one set")
        for m in members:
            del self._parent[m]
        del self._size[root]

    def __contains__(self, item: object) -> bool:
        return item in self._parent

    def __len__(self) -> int:
        return len(self._parent)
