"""Flat hash-consed proof-carrying E-graph engine with congruence closure."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from lanky.egraph._ematch import _EGraphSaturateMixin, _HCKey
from lanky.egraph._extract import _EGraphExtractMixin
from lanky.egraph.interop import from_term
from lanky.egraph.types import (
    EClassId,
    ENode,
    Expr,
    NotEquivalentError,
    _normalize_const,
    _ProofEdge,
)

# {{{ Flat hash-consed Proof-Carrying E-Graph


class EGraph(_EGraphSaturateMixin, _EGraphExtractMixin):
    """Hash-consed flat-arena equality saturation engine with step-by-step proof extraction.

    When to use / Gotchas:
        * Use for algebraic/cancellation/Horner/FMA rewrites where you want a
          replayable :class:`EquivalenceProof` citing every ``lemma_ref``.
        * Always bound :meth:`saturate` with ``max_iters`` and ``max_nodes``
          (associative/commutative rules can grow fast otherwise).
        * Every :class:`RewriteRule` requires a non-empty ``lemma_ref``; pure
          Python stdlib at import (zero ``sympy``/``numpy``/Lean imports).

    Example:
        >>> from lanky.egraph import EGraph, RING_RULES, AstSizeCost, var
        >>> x, y = var("x"), var("y"); eg = EGraph()
        >>> root = eg.add_expr((x + y) * 1)
        >>> _ = eg.saturate(RING_RULES, max_iters=4, max_nodes=200)
        >>> best, _, proof = eg.extract(root, AstSizeCost())

    Trust / Evidence:
        ``egraph-proved`` (pure-Python saturation + proof-forest replay);
        upgradeable to ``lean-proved`` via :func:`lanky.backends.lean.replay_proof_ir`.
    """

    def __init__(self) -> None:
        # Union-find (with path compression) over dense integer IDs
        self._uf_parent: list[int] = []
        # Concrete immutable raw ENode per tid (children are concrete tids)
        self._term_nodes: list[ENode] = []
        # Current canonical ENode last registered in _hashcons/_eclasses for this tid
        self._current_canon: list[ENode | None] = []
        # Whether this tid is currently the active hashcons representative for its canon node
        self._canon_alive: list[bool] = []

        # Canonical (op, canon_children, value) tuple -> active witness tid
        self._hashcons: dict[_HCKey, int] = {}
        # Root EClassId -> {canonical ENode: witness tid}
        self._eclasses: dict[EClassId, dict[ENode, int]] = {}
        # Root EClassId -> list of parent witness tids referencing this class
        self._parents: dict[EClassId, list[int]] = {}
        # Worklist of roots needing congruence repair in rebuild()
        self._worklist: list[EClassId] = []
        # Classes modified (new canonical node or union) since last dirty reset
        self._dirty_classes: set[EClassId] | None = None

        # Acyclic Proof Forest (NO path compression; union by size via re-rooting)
        self._pf_parent: list[int] = []
        self._pf_edge: list[_ProofEdge | None] = []
        self._pf_size: list[int] = []
        self._pf_clock: int = 0

    # {{{ Introspection

    @property
    def num_classes(self) -> int:
        """Number of distinct equivalence classes."""
        return len(self._eclasses)

    @property
    def class_count(self) -> int:
        """Alias for :attr:`num_classes`."""
        return len(self._eclasses)

    @property
    def num_nodes(self) -> int:
        """Number of distinct canonical E-nodes currently in the hashcons."""
        return len(self._hashcons)

    @property
    def node_count(self) -> int:
        """Alias for :attr:`num_nodes`."""
        return len(self._hashcons)

    def classes(self) -> tuple[EClassId, ...]:
        """All canonical root :data:`EClassId`s."""
        return tuple(self._eclasses.keys())

    def nodes(self, cid: EClassId) -> tuple[ENode, ...]:
        """All canonical :class:`ENode`s in ``find(cid)``."""
        root = self.find(cid)
        return tuple(self._eclasses[root].keys())

    def equivalent(self, a: EClassId | Expr, b: EClassId | Expr) -> bool:
        """Return whether ``a`` and ``b`` belong to the same equivalence class."""
        ta = a if isinstance(a, int) else self._resolve_witness_id(a)
        tb = b if isinstance(b, int) else self._resolve_witness_id(b)
        if ta is None or tb is None:
            return False
        return self.find(ta) == self.find(tb)

    def get_const(self, cid: EClassId) -> Any | None:
        """Return a constant value stored in class ``cid``, or ``None``."""
        root = self.find(cid)
        for node in self._eclasses[root]:
            if node.op == "const":
                return node.value
        return None

    def is_const(self, cid: EClassId) -> bool:
        """Whether class ``cid`` contains a ``const`` node."""
        return self.get_const(cid) is not None

    def is_nonzero_const(self, cid: EClassId) -> bool:
        """Whether class ``cid`` contains a non-zero constant."""
        val = self.get_const(cid)
        return val is not None and val != 0

    # }}}

    # {{{ Union-Find & Proof Forest primitives

    def find(self, cid: EClassId) -> EClassId:
        """Find the canonical root :data:`EClassId` with path compression."""
        uf = self._uf_parent
        root = uf[cid]
        if root == cid:
            return cid
        while uf[root] != root:
            root = uf[root]
        cur = cid
        while uf[cur] != root:
            nxt = uf[cur]
            uf[cur] = root
            cur = nxt
        return root

    def _pf_root(self, tid: int) -> int:
        cur = tid
        pf = self._pf_parent
        while pf[cur] != cur:
            cur = pf[cur]
        return cur

    def _pf_reroot(self, tid: int) -> None:
        """Make ``tid`` the root of its proof-forest tree without altering undirected edges."""
        chain: list[int] = []
        cur = tid
        pf = self._pf_parent
        while pf[cur] != cur:
            chain.append(cur)
            cur = pf[cur]
        chain.append(cur)
        if len(chain) <= 1:
            return
        old_root = chain[-1]
        total_size = self._pf_size[old_root]
        pf_edge = self._pf_edge
        for idx in range(len(chain) - 1, 0, -1):
            parent_node = chain[idx]
            child_node = chain[idx - 1]
            edge = pf_edge[child_node]
            assert edge is not None
            pf[parent_node] = child_node
            pf_edge[parent_node] = edge.flipped()
        pf[tid] = tid
        pf_edge[tid] = None
        self._pf_size[tid] = total_size

    def _pf_link(self, u: int, v: int, edge: _ProofEdge) -> bool:
        """Link ``u`` and ``v`` in the proof forest if not already connected."""
        ru = self._pf_root(u)
        rv = self._pf_root(v)
        if ru == rv:
            return False
        if self._pf_size[ru] <= self._pf_size[rv]:
            self._pf_reroot(u)
            self._pf_parent[u] = v
            self._pf_edge[u] = edge
            self._pf_size[rv] += self._pf_size[u]
        else:
            self._pf_reroot(v)
            self._pf_parent[v] = u
            self._pf_edge[v] = edge.flipped()
            self._pf_size[ru] += self._pf_size[v]
        return True

    def _pf_path(self, start: int, end: int) -> list[tuple[int, int, _ProofEdge]]:
        """Return the unique directed edge sequence ``(u, v, edge)`` from ``start`` to ``end``."""
        if start == end:
            return []
        ancestors: dict[int, int] = {}
        up_start: list[int] = []
        cur = start
        pf = self._pf_parent
        while True:
            ancestors[cur] = len(up_start)
            up_start.append(cur)
            if pf[cur] == cur:
                break
            cur = pf[cur]

        up_end: list[int] = []
        cur = end
        while cur not in ancestors:
            up_end.append(cur)
            if pf[cur] == cur:
                raise NotEquivalentError(
                    f"term IDs {start} and {end} are not connected in the proof forest"
                )
            cur = pf[cur]
        lca = cur
        lca_idx = ancestors[lca]

        edges: list[tuple[int, int, _ProofEdge]] = []
        pf_edge = self._pf_edge
        for node in up_start[:lca_idx]:
            p = pf[node]
            edge = pf_edge[node]
            assert edge is not None
            edges.append((node, p, edge))
        for node in reversed(up_end):
            p = pf[node]
            edge = pf_edge[node]
            assert edge is not None
            edges.append((p, node, edge.flipped()))
        return edges

    # }}}

    # {{{ Adding nodes, expressions, and lanky terms

    def _alloc_tid(self, raw: ENode) -> int:
        tid = len(self._uf_parent)
        self._uf_parent.append(tid)
        self._term_nodes.append(raw)
        self._current_canon.append(None)
        self._canon_alive.append(False)
        self._pf_parent.append(tid)
        self._pf_edge.append(None)
        self._pf_size.append(1)
        return tid

    def _add_raw(self, op: str, raw_children: tuple[int, ...], value: Any = None) -> int:
        """Intern concrete node ``(op, raw_children, value)`` and return its concrete ``tid``."""
        if op == "const":
            if isinstance(value, bool):
                op = "bool"
            else:
                value = _normalize_const(value)
        arity = len(raw_children)
        find = self.find
        if arity == 0:
            canon_children: tuple[int, ...] = ()
        elif arity == 1:
            canon_children = (find(raw_children[0]),)
        elif arity == 2:
            canon_children = (find(raw_children[0]), find(raw_children[1]))
        else:
            canon_children = tuple(find(c) for c in raw_children)

        hc_key: _HCKey = (op, canon_children, value)
        existing_tid = self._hashcons.get(hc_key)
        if existing_tid is not None:
            if self._term_nodes[existing_tid].children == raw_children:
                return existing_tid
            raw = ENode(op, raw_children, value)
            tid = self._alloc_tid(raw)
            existing_root = find(existing_tid)
            self._uf_parent[tid] = existing_root
            self._pf_clock += 1
            self._pf_link(
                tid,
                existing_tid,
                _ProofEdge(kind="congruence", timestamp=self._pf_clock),
            )
            return tid

        canon = ENode(op, canon_children, value)
        raw = canon if canon_children == raw_children else ENode(op, raw_children, value)
        tid = self._alloc_tid(raw)
        self._current_canon[tid] = canon
        self._canon_alive[tid] = True
        self._hashcons[hc_key] = tid
        self._eclasses[tid] = {canon: tid}
        if self._dirty_classes is not None:
            self._dirty_classes.add(tid)
        parents = self._parents
        parents[tid] = []
        if arity == 1:
            parents[canon_children[0]].append(tid)
        elif arity == 2:
            c0, c1 = canon_children
            parents[c0].append(tid)
            if c1 != c0:
                parents[c1].append(tid)
        elif arity > 2:
            for child_root in set(canon_children):
                parents[child_root].append(tid)
        return tid

    def add(self, node: ENode) -> EClassId:
        """Add an :class:`ENode` to the E-graph and return its :data:`EClassId`."""
        return self._add_raw(node.op, node.children, node.value)

    def add_expr(self, expr: Expr) -> EClassId:
        """Recursively add a pure-Python :class:`Expr` and return its concrete :data:`EClassId`."""
        child_tids = tuple(self.add_expr(c) for c in expr.children)
        return self._add_raw(expr.op, child_tids, expr.value)

    def add_term(self, term: Any) -> EClassId:
        """Convert a :mod:`lanky.terms` expression into the E-graph and return its ID."""
        return self.add_expr(from_term(term))

    # }}}

    # {{{ Union & congruence closure rebuild()

    def _merge_uf(self, r1: EClassId, r2: EClassId) -> EClassId:
        """Merge canonical roots ``r1`` and ``r2`` in union-find/eclasses/parents."""
        if r1 == r2:
            return r1
        if len(self._eclasses[r1]) < len(self._eclasses[r2]):
            r1, r2 = r2, r1
        self._uf_parent[r2] = r1

        moved_nodes = self._eclasses.pop(r2)
        target_nodes = self._eclasses[r1]
        hashcons = self._hashcons
        for canon, witness_tid in moved_nodes.items():
            if canon not in target_nodes:
                target_nodes[canon] = witness_tid
            else:
                active = hashcons.get((canon.op, canon.children, canon.value))
                if active is not None:
                    target_nodes[canon] = active

        moved_parents = self._parents.pop(r2, [])
        if moved_parents:
            self._parents[r1].extend(moved_parents)
        self._worklist.append(r1)
        if self._dirty_classes is not None:
            self._dirty_classes.add(r1)
        return r1

    def _union_tids(self, u: int, v: int, edge: _ProofEdge) -> EClassId:
        ru = self.find(u)
        rv = self.find(v)
        if ru == rv:
            return ru
        self._pf_link(u, v, edge)
        return self._merge_uf(ru, rv)

    def union(
        self,
        a: EClassId,
        b: EClassId,
        *,
        rule_name: str = "external",
        lemma_ref: str = "external.axiom",
        direction: Literal["forward", "backward"] = "forward",
        subst: Mapping[str, EClassId] | None = None,
    ) -> EClassId:
        """Merge classes ``a`` and ``b`` with an explicit proof justification."""
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return ra
        self._pf_clock += 1
        edge = _ProofEdge(
            kind="rewrite",
            timestamp=self._pf_clock,
            rule_name=rule_name,
            lemma_ref=lemma_ref,
            direction=direction,
            subst=tuple(sorted(subst.items())) if subst else (),
        )
        return self._union_tids(a, b, edge)

    def rebuild(self) -> int:
        """Restore hashcons & congruence-closure invariants via worklist repair."""
        congruence_merges = 0
        while self._worklist:
            todo = list(dict.fromkeys(self.find(cid) for cid in self._worklist))
            self._worklist.clear()
            for cid in todo:
                congruence_merges += self._repair(cid)
        return congruence_merges

    def _repair(self, cid: EClassId) -> int:
        find = self.find
        root = find(cid)
        parent_tids = self._parents.get(root, [])
        self._parents[root] = []

        congruence_merges = 0
        surviving: list[int] = []
        canon_alive = self._canon_alive
        current_canon = self._current_canon
        term_nodes = self._term_nodes
        hashcons = self._hashcons
        eclasses = self._eclasses
        dirty = self._dirty_classes

        for tid in parent_tids:
            if not canon_alive[tid]:
                continue
            prev_canon = current_canon[tid]
            raw = term_nodes[tid]
            rc = raw.children
            arity = len(rc)
            if arity == 1:
                new_children: tuple[int, ...] = (find(rc[0]),)
            elif arity == 2:
                new_children = (find(rc[0]), find(rc[1]))
            else:
                new_children = tuple(find(c) for c in rc)
            new_key: _HCKey = (raw.op, new_children, raw.value)
            owner = find(tid)

            changed = prev_canon is None or prev_canon.children != new_children
            if changed:
                if prev_canon is not None:
                    prev_key: _HCKey = (prev_canon.op, prev_canon.children, prev_canon.value)
                    if hashcons.get(prev_key) == tid:
                        del hashcons[prev_key]
                    owner_nodes = eclasses.get(owner)
                    if owner_nodes is not None and owner_nodes.get(prev_canon) == tid:
                        del owner_nodes[prev_canon]
                new_canon = ENode(raw.op, new_children, raw.value)
                current_canon[tid] = new_canon
                if dirty is not None:
                    dirty.add(owner)
            else:
                assert prev_canon is not None
                new_canon = prev_canon

            existing_tid = hashcons.get(new_key)
            if existing_tid is not None and existing_tid != tid:
                canon_alive[tid] = False
                if find(tid) != find(existing_tid):
                    self._pf_clock += 1
                    self._union_tids(
                        tid,
                        existing_tid,
                        _ProofEdge(kind="congruence", timestamp=self._pf_clock),
                    )
                    congruence_merges += 1
            else:
                hashcons[new_key] = tid
                owner = find(tid)
                eclasses[owner][new_canon] = tid
                surviving.append(tid)

        final_root = find(root)
        seen_parents: dict[ENode, int] = {}
        for tid in self._parents[final_root]:
            if canon_alive[tid]:
                canon = current_canon[tid]
                if canon is not None:
                    seen_parents[canon] = tid
        for tid in surviving:
            if not canon_alive[tid]:
                continue
            canon = current_canon[tid]
            assert canon is not None
            if canon in seen_parents and seen_parents[canon] != tid:
                other_tid = seen_parents[canon]
                if find(tid) != find(other_tid):
                    self._pf_clock += 1
                    self._union_tids(
                        tid,
                        other_tid,
                        _ProofEdge(kind="congruence", timestamp=self._pf_clock),
                    )
                    congruence_merges += 1
            else:
                seen_parents[canon] = tid
        self._parents[final_root] = list(seen_parents.values())
        return congruence_merges

    # }}}

    # {{{ Invariant self-check (for testing & debugging)

    def check_invariants(self) -> None:
        """Assert union-find, hashcons, and proof-forest invariants."""
        for root, nodes in self._eclasses.items():
            assert self.find(root) == root, f"non-root key {root} in _eclasses"
            for canon, witness_tid in nodes.items():
                assert all(self.find(c) == c for c in canon.children), (
                    f"non-canonical child in {canon}"
                )
                assert self._hashcons.get((canon.op, canon.children, canon.value)) == witness_tid, (
                    f"hashcons mismatch for {canon}"
                )
                assert self.find(witness_tid) == root, (
                    f"witness {witness_tid} not in root {root}"
                )
        total_eclass_nodes = sum(len(nodes) for nodes in self._eclasses.values())
        assert total_eclass_nodes == len(self._hashcons), (
            f"eclass node count {total_eclass_nodes} != hashcons size {len(self._hashcons)}"
        )
        uf_to_pf: dict[int, int] = {}
        pf_to_uf: dict[int, int] = {}
        for tid in range(len(self._uf_parent)):
            uf_r = self.find(tid)
            pf_r = self._pf_root(tid)
            if uf_r in uf_to_pf:
                assert uf_to_pf[uf_r] == pf_r, f"UF class {uf_r} split across PF trees"
            else:
                uf_to_pf[uf_r] = pf_r
            if pf_r in pf_to_uf:
                assert pf_to_uf[pf_r] == uf_r, f"PF tree {pf_r} merges distinct UF classes"
            else:
                pf_to_uf[pf_r] = uf_r

    # }}}


# }}}
