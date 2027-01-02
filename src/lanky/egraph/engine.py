"""Flat hash-consed proof-carrying E-graph engine with congruence closure."""

from __future__ import annotations

import math
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType
from typing import Any, Literal

from lanky.costs import count as _count
from lanky.egraph.interop import from_term, to_term
from lanky.egraph.types import (
    AstSizeCost,
    CostModel,
    EClassId,
    ENode,
    EquivalenceProof,
    Expr,
    NotEquivalentError,
    PatNode,
    Pattern,
    PatVar,
    ProofStep,
    RewriteRule,
    SaturationStats,
    _eval_exact_const,
    _ProofEdge,
    _prune_proof_steps,
    _replace_at,
    _WitnessTree,
    render_expr,
)

# {{{ Flat hash-consed Proof-Carrying E-Graph


class EGraph:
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

        # Canonical ENode -> active witness tid
        self._hashcons: dict[ENode, int] = {}
        # Root EClassId -> {canonical ENode: witness tid}
        self._eclasses: dict[EClassId, dict[ENode, int]] = {}
        # Root EClassId -> list of parent witness tids referencing this class
        self._parents: dict[EClassId, list[int]] = {}
        # Worklist of roots needing congruence repair in rebuild()
        self._worklist: list[EClassId] = []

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

    def expr_of(self, tid: EClassId) -> Expr:
        """Reconstruct the exact concrete :class:`Expr` of term ID ``tid``."""
        raw = self._term_nodes[tid]
        return Expr(raw.op, tuple(self.expr_of(c) for c in raw.children), raw.value)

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
        while self._pf_parent[cur] != cur:
            cur = self._pf_parent[cur]
        return cur

    def _pf_reroot(self, tid: int) -> None:
        """Make ``tid`` the root of its proof-forest tree without altering undirected edges."""
        chain: list[int] = []
        cur = tid
        while self._pf_parent[cur] != cur:
            chain.append(cur)
            cur = self._pf_parent[cur]
        chain.append(cur)  # old root
        if len(chain) <= 1:
            return
        old_root = chain[-1]
        total_size = self._pf_size[old_root]
        for idx in range(len(chain) - 1, 0, -1):
            parent_node = chain[idx]
            child_node = chain[idx - 1]
            edge = self._pf_edge[child_node]
            assert edge is not None
            self._pf_parent[parent_node] = child_node
            self._pf_edge[parent_node] = edge.flipped()
        self._pf_parent[tid] = tid
        self._pf_edge[tid] = None
        self._pf_size[tid] = total_size

    def _pf_link(self, u: int, v: int, edge: _ProofEdge) -> bool:
        """Link ``u`` and ``v`` in the proof forest if not already connected.

        ``edge`` is oriented from ``u`` to ``v``.
        """
        ru = self._pf_root(u)
        rv = self._pf_root(v)
        if ru == rv:
            return False
        # Re-root the smaller tree so total re-rooting work is O(N log N).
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
        while True:
            ancestors[cur] = len(up_start)
            up_start.append(cur)
            if self._pf_parent[cur] == cur:
                break
            cur = self._pf_parent[cur]

        up_end: list[int] = []
        cur = end
        while cur not in ancestors:
            up_end.append(cur)
            if self._pf_parent[cur] == cur:
                raise NotEquivalentError(
                    f"term IDs {start} and {end} are not connected in the proof forest"
                )
            cur = self._pf_parent[cur]
        lca = cur
        lca_idx = ancestors[lca]

        edges: list[tuple[int, int, _ProofEdge]] = []
        # Walk start -> lca (following parent pointers directly)
        for node in up_start[:lca_idx]:
            p = self._pf_parent[node]
            edge = self._pf_edge[node]
            assert edge is not None
            edges.append((node, p, edge))
        # Walk lca -> end (reversing edges from end -> lca)
        for node in reversed(up_end):
            p = self._pf_parent[node]
            edge = self._pf_edge[node]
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

        canon = ENode(op, canon_children, value)
        existing_tid = self._hashcons.get(canon)
        if existing_tid is not None:
            # Exact same concrete children -> zero allocation!
            if self._term_nodes[existing_tid].children == raw_children:
                return existing_tid
            # Different concrete children that are already equivalent ->
            # allocate a concrete tid and attach via a congruence proof edge.
            raw = canon if canon_children == raw_children else ENode(op, raw_children, value)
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

        raw = canon if canon_children == raw_children else ENode(op, raw_children, value)
        tid = self._alloc_tid(raw)
        self._current_canon[tid] = canon
        self._canon_alive[tid] = True
        self._hashcons[canon] = tid
        self._eclasses[tid] = {canon: tid}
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
        # Keep the class with more nodes as the surviving root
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
                # Duplicate canonical node after merge; keep active hashcons owner
                active = hashcons.get(canon)
                if active is not None:
                    target_nodes[canon] = active

        moved_parents = self._parents.pop(r2, [])
        if moved_parents:
            self._parents[r1].extend(moved_parents)
        self._worklist.append(r1)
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
        """Restore hashcons & congruence-closure invariants via worklist repair.

        Returns the number of congruence merges performed.
        """
        congruence_merges = 0
        while self._worklist:
            todo = list(dict.fromkeys(self.find(cid) for cid in self._worklist))
            self._worklist.clear()
            for cid in todo:
                congruence_merges += self._repair(cid)
        return congruence_merges

    def _repair(self, cid: EClassId) -> int:
        root = self.find(cid)
        parent_tids = self._parents.get(root, [])
        self._parents[root] = []

        congruence_merges = 0
        # 1. Re-canonicalize every live parent node in hashcons & eclasses
        surviving: list[int] = []
        for tid in parent_tids:
            if not self._canon_alive[tid]:
                continue
            prev_canon = self._current_canon[tid]
            raw = self._term_nodes[tid]
            new_canon = ENode(raw.op, tuple(self.find(c) for c in raw.children), raw.value)
            owner = self.find(tid)

            if prev_canon is not None and prev_canon != new_canon:
                if self._hashcons.get(prev_canon) == tid:
                    del self._hashcons[prev_canon]
                owner_nodes = self._eclasses.get(owner)
                if owner_nodes is not None and owner_nodes.get(prev_canon) == tid:
                    del owner_nodes[prev_canon]
                self._current_canon[tid] = new_canon

            existing_tid = self._hashcons.get(new_canon)
            if existing_tid is not None and existing_tid != tid:
                self._canon_alive[tid] = False
                if self.find(tid) != self.find(existing_tid):
                    self._pf_clock += 1
                    self._union_tids(
                        tid,
                        existing_tid,
                        _ProofEdge(kind="congruence", timestamp=self._pf_clock),
                    )
                    congruence_merges += 1
            else:
                self._hashcons[new_canon] = tid
                owner = self.find(tid)
                self._eclasses[owner][new_canon] = tid
                surviving.append(tid)

        # 2. Deduplicate surviving parents for the (possibly updated) root
        final_root = self.find(root)
        seen_parents: dict[ENode, int] = {}
        for tid in self._parents[final_root]:
            if self._canon_alive[tid]:
                canon = self._current_canon[tid]
                if canon is not None:
                    seen_parents[canon] = tid
        for tid in surviving:
            if not self._canon_alive[tid]:
                continue
            canon = self._current_canon[tid]
            assert canon is not None
            if canon in seen_parents and seen_parents[canon] != tid:
                other_tid = seen_parents[canon]
                if self.find(tid) != self.find(other_tid):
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

    # {{{ E-matching & bounded equality saturation

    def _ematch_compiled(
        self,
        pat: Pattern,
        cid: EClassId,
        subst: dict[str, EClassId],
        out: list[dict[str, EClassId]],
        class_op_nodes: Mapping[EClassId, Mapping[tuple[str, int], list[ENode]]],
    ) -> None:
        """Backtracking e-matcher over a read-phase canonical snapshot (zero generator overhead)."""
        if type(pat) is PatVar:
            name = pat.name
            bound = subst.get(name)
            if bound is None:
                subst[name] = cid
                out.append(dict(subst))
                del subst[name]
            elif bound == cid:
                out.append(dict(subst))
            return

        pat_children = pat.children
        pat_arity = len(pat_children)
        buckets = class_op_nodes.get(cid)
        if buckets is None:
            return
        nodes = buckets.get((pat.op, pat_arity))
        if not nodes:
            return

        pat_val = pat.value

        for node in nodes:
            if node.value != pat_val:
                continue
            if pat_arity == 0:
                out.append(dict(subst))
            elif pat_arity == 1:
                self._ematch_compiled(pat_children[0], node.children[0], subst, out, class_op_nodes)
            elif pat_arity == 2:
                self._ematch_pair(
                    pat_children[0],
                    pat_children[1],
                    node.children[0],
                    node.children[1],
                    subst,
                    out,
                    class_op_nodes,
                )
            else:
                self._ematch_tuple(pat_children, node.children, 0, subst, out, class_op_nodes)

    def _ematch_pair(
        self,
        p0: Pattern,
        p1: Pattern,
        c0: EClassId,
        c1: EClassId,
        subst: dict[str, EClassId],
        out: list[dict[str, EClassId]],
        class_op_nodes: Mapping[EClassId, Mapping[tuple[str, int], list[ENode]]],
    ) -> None:
        """Fast path for binary operators (the common case in algebraic rules)."""
        if type(p0) is PatVar:
            n0 = p0.name
            b0 = subst.get(n0)
            if b0 is None:
                subst[n0] = c0
                self._ematch_compiled(p1, c1, subst, out, class_op_nodes)
                del subst[n0]
            elif b0 == c0:
                self._ematch_compiled(p1, c1, subst, out, class_op_nodes)
            return
        if type(p1) is PatVar:
            n1 = p1.name
            b1 = subst.get(n1)
            if b1 is None:
                subst[n1] = c1
                self._ematch_compiled(p0, c0, subst, out, class_op_nodes)
                del subst[n1]
            elif b1 == c1:
                self._ematch_compiled(p0, c0, subst, out, class_op_nodes)
            return
        mid: list[dict[str, EClassId]] = []
        self._ematch_compiled(p0, c0, subst, mid, class_op_nodes)
        for m in mid:
            self._ematch_compiled(p1, c1, m, out, class_op_nodes)

    def _ematch_tuple(
        self,
        pats: tuple[Pattern, ...],
        cids: tuple[EClassId, ...],
        idx: int,
        subst: dict[str, EClassId],
        out: list[dict[str, EClassId]],
        class_op_nodes: Mapping[EClassId, Mapping[tuple[str, int], list[ENode]]],
    ) -> None:
        if idx == len(pats):
            out.append(dict(subst))
            return
        p = pats[idx]
        c = cids[idx]
        if type(p) is PatVar:
            name = p.name
            bound = subst.get(name)
            if bound is None:
                subst[name] = c
                self._ematch_tuple(pats, cids, idx + 1, subst, out, class_op_nodes)
                del subst[name]
            elif bound == c:
                self._ematch_tuple(pats, cids, idx + 1, subst, out, class_op_nodes)
            return
        mid: list[dict[str, EClassId]] = []
        self._ematch_compiled(p, c, subst, mid, class_op_nodes)
        for m in mid:
            self._ematch_tuple(pats, cids, idx + 1, m, out, class_op_nodes)

    def _lookup_pattern(self, pat: Pattern, subst: Mapping[str, EClassId]) -> int | None:
        """Read-only lookup: return witness tid if ``pat(subst)`` already exists in hashcons."""
        if type(pat) is PatVar:
            return subst[pat.name]
        children = pat.children
        arity = len(children)
        find = self.find
        if arity == 0:
            canon_children: tuple[EClassId, ...] = ()
        elif arity == 1:
            f0 = self._lookup_pattern(children[0], subst)
            if f0 is None:
                return None
            canon_children = (find(f0),)
        elif arity == 2:
            f0 = self._lookup_pattern(children[0], subst)
            if f0 is None:
                return None
            f1 = self._lookup_pattern(children[1], subst)
            if f1 is None:
                return None
            canon_children = (find(f0), find(f1))
        else:
            child_roots: list[EClassId] = []
            for child in children:
                found = self._lookup_pattern(child, subst)
                if found is None:
                    return None
                child_roots.append(find(found))
            canon_children = tuple(child_roots)
        return self._hashcons.get(ENode(pat.op, canon_children, pat.value))

    def _instantiate_pattern(self, pat: Pattern, subst: Mapping[str, EClassId]) -> int:
        if type(pat) is PatVar:
            return subst[pat.name]
        child_tids = tuple(self._instantiate_pattern(c, subst) for c in pat.children)
        return self._add_raw(pat.op, child_tids, pat.value)

    _FOLDABLE_OPS = frozenset(("add", "sub", "mul", "neg", "pow", "fma"))

    def _fold_constants_pass(self, max_nodes: int) -> int:
        """Proof-carrying exact constant folding for ``int``/``Fraction`` arithmetic."""
        const_by_root: dict[EClassId, Any] = {}
        for root, node_map in self._eclasses.items():
            for node in node_map:
                if node.op == "const":
                    const_by_root[root] = node.value
                    break
        if not const_by_root:
            return 0
        merges = 0
        pending: list[tuple[int, Any]] = []
        foldable = self._FOLDABLE_OPS
        for root, node_map in self._eclasses.items():
            if root in const_by_root:
                continue
            for node, witness_tid in node_map.items():
                if node.op not in foldable:
                    continue
                vals = [const_by_root.get(c) for c in node.children]
                if any(v is None or isinstance(v, (bool, float, complex)) for v in vals):
                    continue
                folded = _eval_exact_const(node.op, vals)
                if folded is not None:
                    pending.append((witness_tid, folded))
                    break
        for witness_tid, folded in pending:
            if self.num_nodes >= max_nodes:
                break
            # Build exact const-child witness so the proof edge connects const op -> const
            raw = self._term_nodes[witness_tid]
            const_child_tids = tuple(
                self._add_raw("const", (), self.get_const(c)) for c in raw.children
            )
            exact_lhs_tid = self._add_raw(raw.op, const_child_tids, raw.value)
            const_rhs_tid = self._add_raw("const", (), folded)
            if self.find(exact_lhs_tid) != self.find(const_rhs_tid):
                self._pf_clock += 1
                self._union_tids(
                    exact_lhs_tid,
                    const_rhs_tid,
                    _ProofEdge(
                        kind="rewrite",
                        timestamp=self._pf_clock,
                        rule_name="const_fold",
                        lemma_ref="arith.const_eval",
                        direction="forward",
                    ),
                )
                merges += 1
        return merges

    def saturate(
        self,
        rules: Sequence[RewriteRule],
        *,
        max_iters: int = 30,
        max_nodes: int = 10_000,
        fold_constants: bool = True,
        stop_when: Callable[[EGraph], bool] | None = None,
    ) -> SaturationStats:
        """Run bounded equality saturation until fixpoint, goal predicate, or budget."""
        t0 = time.perf_counter()
        self.rebuild()

        if stop_when is not None and stop_when(self):
            return SaturationStats(
                iterations=0,
                applied_rewrites=0,
                congruence_merges=0,
                num_classes=self.num_classes,
                num_nodes=self.num_nodes,
                saturated=False,
                stop_reason="goal_reached",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # Expand bidirectional rules into directed (lhs, rhs, rule, direction) pairs
        directed: list[tuple[Pattern, Pattern, RewriteRule, Literal["forward", "backward"]]] = []
        for rule in rules:
            directed.append((rule.lhs, rule.rhs, rule, "forward"))
            if rule.bidirectional:
                directed.append((rule.rhs, rule.lhs, rule, "backward"))

        total_applied = 0
        total_cong = 0
        iterations = 0
        stop_reason: Literal["saturated", "iter_limit", "node_limit", "goal_reached"] = (
            "iter_limit"
        )

        for _ in range(max_iters):
            iterations += 1
            if self.num_nodes >= max_nodes:
                stop_reason = "node_limit"
                break

            # Build per-iteration canonical (op, arity) index for fast e-matching
            class_op_nodes: dict[EClassId, dict[tuple[str, int], list[ENode]]] = {}
            op_arity_classes: dict[tuple[str, int], list[EClassId]] = defaultdict(list)
            for root, node_map in self._eclasses.items():
                buckets: dict[tuple[str, int], list[ENode]] = defaultdict(list)
                for node in node_map:
                    buckets[(node.op, len(node.children))].append(node)
                class_op_nodes[root] = buckets
                for key in buckets:
                    op_arity_classes[key].append(root)
            all_roots = tuple(self._eclasses.keys())

            # Read phase: collect matches against the current E-graph snapshot
            matches: list[
                tuple[
                    EClassId,
                    Pattern,
                    Pattern,
                    RewriteRule,
                    Literal["forward", "backward"],
                    dict[str, EClassId],
                ]
            ] = []

            scratch_subst: dict[str, EClassId] = {}
            found_substs: list[dict[str, EClassId]] = []
            for lhs, rhs, rule, direction in directed:
                if type(lhs) is PatNode:
                    candidate_classes = op_arity_classes.get((lhs.op, len(lhs.children)), ())
                else:
                    candidate_classes = all_roots
                guard = rule.guard
                for cid in candidate_classes:
                    found_substs.clear()
                    self._ematch_compiled(lhs, cid, scratch_subst, found_substs, class_op_nodes)
                    for subst in found_substs:
                        if guard is not None and not guard(self, subst):
                            continue
                        # Skip if rhs is already present in the exact same class
                        existing_rhs = self._lookup_pattern(rhs, subst)
                        if existing_rhs is not None and self.find(existing_rhs) == cid:
                            continue
                        matches.append((cid, lhs, rhs, rule, direction, subst))

            # Write phase: apply collected matches up to max_nodes
            iter_changes = 0
            hit_node_limit = False
            for cid, lhs, rhs, rule, direction, subst in matches:
                if self.num_nodes >= max_nodes:
                    hit_node_limit = True
                    break
                # Re-check equivalence in case an earlier match in this batch merged them
                existing_rhs = self._lookup_pattern(rhs, subst)
                if existing_rhs is not None and self.find(existing_rhs) == self.find(cid):
                    continue
                lhs_tid = self._instantiate_pattern(lhs, subst)
                rhs_tid = self._instantiate_pattern(rhs, subst)
                if self.find(lhs_tid) != self.find(rhs_tid):
                    self._pf_clock += 1
                    edge = _ProofEdge(
                        kind="rewrite",
                        timestamp=self._pf_clock,
                        rule_name=rule.name,
                        lemma_ref=rule.lemma_ref,
                        direction=direction,
                        subst=tuple(sorted(subst.items())),
                    )
                    self._union_tids(lhs_tid, rhs_tid, edge)
                    total_applied += 1
                    iter_changes += 1

            if fold_constants and not hit_node_limit:
                folded = self._fold_constants_pass(max_nodes)
                total_applied += folded
                iter_changes += folded

            cong = self.rebuild()
            total_cong += cong

            if stop_when is not None and stop_when(self):
                stop_reason = "goal_reached"
                break
            if hit_node_limit or self.num_nodes >= max_nodes:
                stop_reason = "node_limit"
                break
            if iter_changes == 0 and cong == 0:
                stop_reason = "saturated"
                break

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _count(
            "egraph",
            iterations=iterations,
            nodes=self.num_nodes,
            stopped_at_a_limit=int(stop_reason in ("iter_limit", "node_limit")),
        )
        return SaturationStats(
            iterations=iterations,
            applied_rewrites=total_applied,
            congruence_merges=total_cong,
            num_classes=self.num_classes,
            num_nodes=self.num_nodes,
            saturated=(stop_reason == "saturated"),
            stop_reason=stop_reason,
            elapsed_ms=elapsed_ms,
        )

    # }}}

    # {{{ Read-only proof extraction (explain)

    def _resolve_witness_tree(self, expr: Expr) -> _WitnessTree | None:
        child_trees: list[_WitnessTree] = []
        child_roots: list[EClassId] = []
        for child in expr.children:
            sub = self._resolve_witness_tree(child)
            if sub is None:
                return None
            child_trees.append(sub)
            child_roots.append(self.find(sub.witness_tid))
        canon = ENode(expr.op, tuple(child_roots), expr.value)
        witness_tid = self._hashcons.get(canon)
        if witness_tid is None:
            return None
        return _WitnessTree(expr=expr, witness_tid=witness_tid, children=tuple(child_trees))

    def _resolve_witness_id(self, expr: Expr) -> int | None:
        tree = self._resolve_witness_tree(expr)
        return None if tree is None else tree.witness_tid

    def _to_witness_tree(self, item: EClassId | Expr | Any) -> _WitnessTree:
        if isinstance(item, int) and not isinstance(item, bool):
            if item < 0 or item >= len(self._term_nodes):
                raise IndexError(f"unknown EClassId {item}")
            return self._witness_tree_of_tid(item)
        expr = item if isinstance(item, Expr) else from_term(item)
        tree = self._resolve_witness_tree(expr)
        if tree is None:
            raise NotEquivalentError(
                f"expression {render_expr(expr)!r} is not represented in this E-graph"
            )
        return tree

    def _witness_tree_of_tid(self, tid: int) -> _WitnessTree:
        raw = self._term_nodes[tid]
        children = tuple(self._witness_tree_of_tid(c) for c in raw.children)
        expr = Expr(raw.op, tuple(c.expr for c in children), raw.value)
        return _WitnessTree(expr=expr, witness_tid=tid, children=children)

    def _emit_tid_path(
        self,
        start_tid: int,
        end_tid: int,
        prefix: tuple[int, ...],
        cur_expr: Expr,
        steps: list[ProofStep],
    ) -> Expr:
        if start_tid == end_tid:
            return cur_expr
        for u, v, edge in self._pf_path(start_tid, end_tid):
            if edge.kind == "rewrite":
                target_sub = self.expr_of(v)
                next_expr = _replace_at(cur_expr, prefix, target_sub)
                if next_expr != cur_expr:
                    subst_map = MappingProxyType(
                        {name: self.expr_of(tid) for name, tid in edge.subst}
                    )
                    steps.append(
                        ProofStep(
                            before=cur_expr,
                            after=next_expr,
                            rule_name=edge.rule_name,
                            lemma_ref=edge.lemma_ref,
                            direction=edge.direction,
                            path=prefix,
                            substitution=subst_map,
                        )
                    )
                    cur_expr = next_expr
            else:
                raw_u = self._term_nodes[u]
                raw_v = self._term_nodes[v]
                for idx, (cu, cv) in enumerate(zip(raw_u.children, raw_v.children, strict=True)):
                    if cu != cv:
                        cur_expr = self._emit_tid_path(cu, cv, (*prefix, idx), cur_expr, steps)
        return cur_expr

    def _align_tree_to_witness(
        self,
        tree: _WitnessTree,
        prefix: tuple[int, ...],
        cur_expr: Expr,
        steps: list[ProofStep],
    ) -> Expr:
        """Transform ``tree.expr`` at ``prefix`` into ``expr_of(tree.witness_tid)``."""
        raw_w = self._term_nodes[tree.witness_tid]
        for idx, (child_tree, w_child_tid) in enumerate(
            zip(tree.children, raw_w.children, strict=True)
        ):
            child_prefix = (*prefix, idx)
            cur_expr = self._align_tree_to_witness(child_tree, child_prefix, cur_expr, steps)
            cur_expr = self._emit_tid_path(
                child_tree.witness_tid, w_child_tid, child_prefix, cur_expr, steps
            )
        return cur_expr

    def _align_witness_to_tree(
        self,
        tree: _WitnessTree,
        prefix: tuple[int, ...],
        cur_expr: Expr,
        steps: list[ProofStep],
    ) -> Expr:
        """Transform ``expr_of(tree.witness_tid)`` at ``prefix`` into ``tree.expr``."""
        raw_w = self._term_nodes[tree.witness_tid]
        for idx, (child_tree, w_child_tid) in enumerate(
            zip(tree.children, raw_w.children, strict=True)
        ):
            child_prefix = (*prefix, idx)
            cur_expr = self._emit_tid_path(
                w_child_tid, child_tree.witness_tid, child_prefix, cur_expr, steps
            )
            cur_expr = self._align_witness_to_tree(child_tree, child_prefix, cur_expr, steps)
        return cur_expr

    def explain(
        self, e1: EClassId | Expr | Any, e2: EClassId | Expr | Any
    ) -> EquivalenceProof:
        """Extract a minimal, replayable step-by-step :class:`EquivalenceProof` for ``e1 == e2``."""
        tree1 = self._to_witness_tree(e1)
        tree2 = self._to_witness_tree(e2)
        if self.find(tree1.witness_tid) != self.find(tree2.witness_tid):
            raise NotEquivalentError(
                f"{render_expr(tree1.expr)!r} and {render_expr(tree2.expr)!r} "
                "are in different E-classes"
            )
        if tree1.expr == tree2.expr:
            return EquivalenceProof(
                source=tree1.expr,
                target=tree2.expr,
                steps=(),
                lemmas_used=frozenset(),
            )

        raw_steps: list[ProofStep] = []
        cur = tree1.expr
        cur = self._align_tree_to_witness(tree1, (), cur, raw_steps)
        cur = self._emit_tid_path(tree1.witness_tid, tree2.witness_tid, (), cur, raw_steps)
        cur = self._align_witness_to_tree(tree2, (), cur, raw_steps)
        assert cur == tree2.expr

        pruned = _prune_proof_steps(tree1.expr, raw_steps)
        lemmas = frozenset(step.lemma_ref for step in pruned)
        return EquivalenceProof(
            source=tree1.expr,
            target=tree2.expr,
            steps=pruned,
            lemmas_used=lemmas,
        )

    # }}}

    # {{{ Cost-model extraction

    def _compute_best_nodes(
        self, cost_model: CostModel
    ) -> tuple[dict[EClassId, float], dict[EClassId, int], dict[EClassId, tuple[ENode, int]]]:
        best_cost: dict[EClassId, float] = {}
        best_depth: dict[EClassId, int] = {}
        best_node: dict[EClassId, tuple[ENode, int]] = {}

        max_rounds = len(self._eclasses) + 2
        for _ in range(max_rounds):
            changed = False
            for root, nodes in self._eclasses.items():
                for node, witness_tid in nodes.items():
                    if any(c not in best_cost for c in node.children):
                        continue
                    child_costs = tuple(best_cost[c] for c in node.children)
                    child_depths = tuple(best_depth[c] for c in node.children)
                    cand_cost = float(cost_model.node_cost(node, child_costs, child_depths))
                    cand_depth = 0 if not child_depths else 1 + max(child_depths)

                    prev_cost = best_cost.get(root, math.inf)
                    prev_depth = best_depth.get(root, 1 << 30)
                    # Strict cost decrease, or tie-break by smaller depth for determinism
                    if cand_cost < prev_cost - 1e-12 or (
                        abs(cand_cost - prev_cost) <= 1e-12 and cand_depth < prev_depth
                    ):
                        best_cost[root] = cand_cost
                        best_depth[root] = cand_depth
                        best_node[root] = (node, witness_tid)
                        changed = True
            if not changed:
                break
        return best_cost, best_depth, best_node

    def _build_extracted_tree(
        self,
        root: EClassId,
        best_node: Mapping[EClassId, tuple[ENode, int]],
        visiting: set[EClassId],
    ) -> _WitnessTree:
        cid = self.find(root)
        if cid in visiting:
            raise RuntimeError(f"cycle detected while extracting E-class {cid}")
        visiting.add(cid)
        try:
            node, witness_tid = best_node[cid]
            child_trees = tuple(
                self._build_extracted_tree(c, best_node, visiting) for c in node.children
            )
            expr = Expr(node.op, tuple(c.expr for c in child_trees), node.value)
            return _WitnessTree(expr=expr, witness_tid=witness_tid, children=child_trees)
        finally:
            visiting.remove(cid)

    def extract(
        self,
        root_id: EClassId,
        cost_model: CostModel | None = None,
    ) -> tuple[Expr, float, EquivalenceProof]:
        """Extract the minimum-cost :class:`Expr` in ``root_id`` along with its proof."""
        self.rebuild()
        model: CostModel = AstSizeCost() if cost_model is None else cost_model
        best_cost, _, best_node = self._compute_best_nodes(model)
        root = self.find(root_id)
        if root not in best_node:
            raise ValueError(f"E-class {root_id} has no extractable finite-cost expression")
        extracted_tree = self._build_extracted_tree(root, best_node, set())
        source_tree = self._witness_tree_of_tid(root_id)

        raw_steps: list[ProofStep] = []
        cur = source_tree.expr
        cur = self._emit_tid_path(
            source_tree.witness_tid, extracted_tree.witness_tid, (), cur, raw_steps
        )
        cur = self._align_witness_to_tree(extracted_tree, (), cur, raw_steps)
        assert cur == extracted_tree.expr

        pruned = _prune_proof_steps(source_tree.expr, raw_steps)
        proof = EquivalenceProof(
            source=source_tree.expr,
            target=extracted_tree.expr,
            steps=pruned,
            lemmas_used=frozenset(step.lemma_ref for step in pruned),
        )
        return extracted_tree.expr, best_cost[root], proof

    def extract_term_with_proof(
        self,
        root_id: EClassId,
        cost_model: CostModel | None = None,
    ) -> tuple[Any, float, EquivalenceProof]:
        """Extract the optimal expression as a :mod:`lanky.terms` node, cost, and proof."""
        expr, cost, proof = self.extract(root_id, cost_model)
        return to_term(expr), cost, proof

    def extract_term(
        self,
        root_id: EClassId,
        cost_model: CostModel | None = None,
    ) -> Any:
        """Extract the optimal expression in ``root_id`` as a :mod:`lanky.terms` node."""
        expr, _, _ = self.extract(root_id, cost_model)
        return to_term(expr)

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
                assert self._hashcons.get(canon) == witness_tid, (
                    f"hashcons mismatch for {canon}"
                )
                assert self.find(witness_tid) == root, (
                    f"witness {witness_tid} not in root {root}"
                )
        total_eclass_nodes = sum(len(nodes) for nodes in self._eclasses.values())
        assert total_eclass_nodes == len(self._hashcons), (
            f"eclass node count {total_eclass_nodes} != hashcons size {len(self._hashcons)}"
        )
        # Proof-forest components must partition tids identically to union-find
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


