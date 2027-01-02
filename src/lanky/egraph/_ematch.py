"""Fast E-matching and incremental bounded equality saturation mixin for :class:`EGraph`.

Pure Python stdlib only — zero eager heavy imports.
"""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

from lanky.costs import count as _count
from lanky.egraph.types import (
    EClassId,
    ENode,
    PatNode,
    Pattern,
    PatVar,
    RewriteRule,
    SaturationStats,
    _eval_exact_const,
    _ProofEdge,
)

_HCKey = tuple[str, tuple[int, ...], Any]


def _pattern_depth(pat: Pattern) -> int:
    """Maximum operator depth of ``pat`` (0 for a bare :class:`PatVar`)."""
    if type(pat) is PatVar:
        return 0
    if not pat.children:
        return 1
    return 1 + max(_pattern_depth(c) for c in pat.children)


def _classify_pattern(pat: Pattern) -> tuple[int, Any]:
    """Classify common binary/nested-binary pattern shapes for fast non-recursive matching.

    Returns ``(kind, payload)`` where:
    * ``kind == 1``: ``PatNode(op, (PatVar(v0), PatVar(v1)), val)``
    * ``kind == 2``: left-nested binary ``PatNode(op, (PatNode(op2, ...), PatVar), val)``
    * ``kind == 3``: right-nested binary ``PatNode(op, (PatVar, PatNode(op2, ...)), val)``
    * ``kind == 0``: general pattern (handled by the backtracking matcher).
    """
    if type(pat) is not PatNode or len(pat.children) != 2:
        return 0, None
    c0, c1 = pat.children
    t0, t1 = type(c0), type(c1)
    if t0 is PatVar and t1 is PatVar:
        return 1, (pat.value, c0.name, c1.name)
    if (
        t0 is PatNode
        and t1 is PatVar
        and len(c0.children) == 2
        and type(c0.children[0]) is PatVar
        and type(c0.children[1]) is PatVar
    ):
        return 2, (
            pat.value,
            (c0.op, 2),
            c0.value,
            c0.children[0].name,
            c0.children[1].name,
            c1.name,
        )
    if (
        t0 is PatVar
        and t1 is PatNode
        and len(c1.children) == 2
        and type(c1.children[0]) is PatVar
        and type(c1.children[1]) is PatVar
    ):
        return 3, (
            pat.value,
            c0.name,
            (c1.op, 2),
            c1.value,
            c1.children[0].name,
            c1.children[1].name,
        )
    return 0, None


class _EGraphSaturateMixin:
    """Mixin implementing fast e-matching, exact constant folding, and bounded saturation."""

    _uf_parent: list[int]
    _term_nodes: list[ENode]
    _canon_alive: list[bool]
    _hashcons: dict[_HCKey, int]
    _eclasses: dict[EClassId, dict[ENode, int]]
    _parents: dict[EClassId, list[int]]
    _dirty_classes: set[EClassId] | None
    _pf_clock: int

    @property
    def num_classes(self) -> int: ...

    @property
    def num_nodes(self) -> int: ...

    def find(self, cid: EClassId) -> EClassId: ...

    def rebuild(self) -> int: ...

    def _add_raw(self, op: str, raw_children: tuple[int, ...], value: Any = None) -> int: ...

    def _union_tids(self, u: int, v: int, edge: _ProofEdge) -> EClassId: ...

    def _ematch_compiled(
        self,
        pat: Pattern,
        cid: EClassId,
        subst: dict[str, EClassId],
        out: list[dict[str, EClassId]],
        class_op_nodes: Mapping[EClassId, Mapping[tuple[str, int], list[ENode]]],
    ) -> None:
        """Backtracking e-matcher over a read-phase canonical snapshot."""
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
        return self._hashcons.get((pat.op, canon_children, pat.value))

    def _lookup_pattern_frozen(
        self, pat: Pattern, subst: Mapping[str, EClassId], hashcons: Mapping[_HCKey, int]
    ) -> int | None:
        """Read-phase lookup assuming canonical ``subst`` and rebuilt union-find."""
        if type(pat) is PatVar:
            return subst[pat.name]
        children = pat.children
        arity = len(children)
        uf = self._uf_parent
        if arity == 0:
            canon_children: tuple[EClassId, ...] = ()
        elif arity == 1:
            f0 = self._lookup_pattern_frozen(children[0], subst, hashcons)
            if f0 is None:
                return None
            r0 = uf[f0]
            while uf[r0] != r0:
                r0 = uf[r0]
            canon_children = (r0,)
        elif arity == 2:
            f0 = self._lookup_pattern_frozen(children[0], subst, hashcons)
            if f0 is None:
                return None
            f1 = self._lookup_pattern_frozen(children[1], subst, hashcons)
            if f1 is None:
                return None
            r0 = uf[f0]
            while uf[r0] != r0:
                r0 = uf[r0]
            r1 = uf[f1]
            while uf[r1] != r1:
                r1 = uf[r1]
            canon_children = (r0, r1)
        else:
            child_roots: list[EClassId] = []
            for child in children:
                found = self._lookup_pattern_frozen(child, subst, hashcons)
                if found is None:
                    return None
                r = uf[found]
                while uf[r] != r:
                    r = uf[r]
                child_roots.append(r)
            canon_children = tuple(child_roots)
        return hashcons.get((pat.op, canon_children, pat.value))

    def _instantiate_pattern(self, pat: Pattern, subst: Mapping[str, EClassId]) -> int:
        if type(pat) is PatVar:
            return subst[pat.name]
        children = pat.children
        arity = len(children)
        if arity == 0:
            return self._add_raw(pat.op, (), pat.value)
        if arity == 1:
            return self._add_raw(
                pat.op, (self._instantiate_pattern(children[0], subst),), pat.value
            )
        if arity == 2:
            return self._add_raw(
                pat.op,
                (
                    self._instantiate_pattern(children[0], subst),
                    self._instantiate_pattern(children[1], subst),
                ),
                pat.value,
            )
        return self._add_raw(
            pat.op,
            tuple(self._instantiate_pattern(c, subst) for c in children),
            pat.value,
        )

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
        pending: list[tuple[int, list[Any], Any]] = []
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
                    pending.append((witness_tid, vals, folded))
                    break
        find = self.find
        for witness_tid, vals, folded in pending:
            if self.num_nodes >= max_nodes:
                break
            raw = self._term_nodes[witness_tid]
            const_child_tids = tuple(self._add_raw("const", (), v) for v in vals)
            exact_lhs_tid = self._add_raw(raw.op, const_child_tids, raw.value)
            const_rhs_tid = self._add_raw("const", (), folded)
            if find(exact_lhs_tid) != find(const_rhs_tid):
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

    def _dirty_ancestors(self, seed: set[EClassId], max_depth: int) -> list[set[EClassId]]:
        """Propagate ``seed`` dirty roots upward through ``_parents`` up to ``max_depth`` hops."""
        find = self.find
        eclasses = self._eclasses
        parents = self._parents
        canon_alive = self._canon_alive
        d0 = {find(c) for c in seed if find(c) in eclasses}
        levels: list[set[EClassId]] = [d0]
        frontier = d0
        for _ in range(max_depth):
            next_frontier: set[EClassId] = set()
            for cid in frontier:
                for ptid in parents.get(cid, ()):
                    if canon_alive[ptid]:
                        proot = find(ptid)
                        if proot not in levels[-1]:
                            next_frontier.add(proot)
            merged = levels[-1] | next_frontier
            levels.append(merged)
            frontier = next_frontier
            if not frontier:
                while len(levels) <= max_depth:
                    levels.append(merged)
                break
        return levels

    def saturate(
        self,
        rules: Sequence[RewriteRule],
        *,
        max_iters: int = 30,
        max_nodes: int = 10_000,
        fold_constants: bool = True,
        stop_when: Callable[[Any], bool] | None = None,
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

        directed: list[
            tuple[
                Pattern,
                Pattern,
                RewriteRule,
                Literal["forward", "backward"],
                int,
                tuple[str, int] | None,
                int,
                Any,
            ]
        ] = []
        max_pat_depth = 0
        for rule in rules:
            fd = _pattern_depth(rule.lhs)
            if fd > max_pat_depth:
                max_pat_depth = fd
            fkey = (rule.lhs.op, len(rule.lhs.children)) if type(rule.lhs) is PatNode else None
            fkind, fpay = _classify_pattern(rule.lhs)
            directed.append((rule.lhs, rule.rhs, rule, "forward", fd, fkey, fkind, fpay))
            if rule.bidirectional:
                bd = _pattern_depth(rule.rhs)
                if bd > max_pat_depth:
                    max_pat_depth = bd
                bkey = (rule.rhs.op, len(rule.rhs.children)) if type(rule.rhs) is PatNode else None
                bkind, bpay = _classify_pattern(rule.rhs)
                directed.append((rule.rhs, rule.lhs, rule, "backward", bd, bkey, bkind, bpay))

        total_applied = 0
        total_cong = 0
        iterations = 0
        stop_reason: Literal["saturated", "iter_limit", "node_limit", "goal_reached"] = (
            "iter_limit"
        )
        dirty_levels: list[set[EClassId]] | None = None
        find = self.find
        lookup = self._lookup_pattern
        lookup_frozen = self._lookup_pattern_frozen
        hashcons = self._hashcons

        try:
            for _ in range(max_iters):
                iterations += 1
                if self.num_nodes >= max_nodes:
                    stop_reason = "node_limit"
                    break

                class_op_nodes: dict[EClassId, dict[tuple[str, int], list[ENode]]] = {}
                op_arity_classes: dict[tuple[str, int], list[EClassId]] = defaultdict(list)
                for root, node_map in self._eclasses.items():
                    buckets: dict[tuple[str, int], list[ENode]] = {}
                    for node in node_map:
                        k = (node.op, len(node.children))
                        lst = buckets.get(k)
                        if lst is None:
                            buckets[k] = [node]
                        else:
                            lst.append(node)
                    class_op_nodes[root] = buckets
                    for key in buckets:
                        op_arity_classes[key].append(root)
                all_roots = tuple(self._eclasses.keys())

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
                for lhs, rhs, rule, direction, depth, root_key, shape_kind, payload in directed:
                    candidate_classes: Sequence[EClassId] = (
                        op_arity_classes.get(root_key, ()) if root_key is not None else all_roots
                    )
                    if not candidate_classes:
                        continue
                    guard = rule.guard
                    if dirty_levels is not None and guard is None:
                        dirty_set = dirty_levels[depth]
                        if not dirty_set:
                            continue
                        candidates: Sequence[EClassId] = [
                            c for c in candidate_classes if c in dirty_set
                        ]
                        if not candidates:
                            continue
                    else:
                        candidates = candidate_classes

                    if shape_kind == 1:
                        pat_val, v0, v1 = payload
                        same_var = v0 == v1
                        assert root_key is not None
                        for cid in candidates:
                            for node in class_op_nodes[cid][root_key]:
                                if node.value != pat_val:
                                    continue
                                c0, c1 = node.children
                                if same_var:
                                    if c0 != c1:
                                        continue
                                    sub = {v0: c0}
                                else:
                                    sub = {v0: c0, v1: c1}
                                if guard is not None and not guard(self, sub):  # type: ignore[arg-type]
                                    continue
                                ex_rhs = lookup_frozen(rhs, sub, hashcons)
                                if ex_rhs is not None and find(ex_rhs) == cid:
                                    continue
                                matches.append((cid, lhs, rhs, rule, direction, sub))
                    elif shape_kind == 2:
                        pat_val, sub_key, sub_val, v0, v1, v2 = payload
                        assert root_key is not None
                        for cid in candidates:
                            for node in class_op_nodes[cid][root_key]:
                                if node.value != pat_val:
                                    continue
                                left_cid, c2 = node.children
                                inner_nodes = class_op_nodes[left_cid].get(sub_key)
                                if not inner_nodes:
                                    continue
                                for inode in inner_nodes:
                                    if inode.value != sub_val:
                                        continue
                                    c0, c1 = inode.children
                                    if v0 == v1 and c0 != c1:
                                        continue
                                    if v0 == v2 and c0 != c2:
                                        continue
                                    if v1 == v2 and c1 != c2:
                                        continue
                                    sub = {v0: c0, v1: c1, v2: c2}
                                    if guard is not None and not guard(self, sub):  # type: ignore[arg-type]
                                        continue
                                    ex_rhs = lookup_frozen(rhs, sub, hashcons)
                                    if ex_rhs is not None and find(ex_rhs) == cid:
                                        continue
                                    matches.append((cid, lhs, rhs, rule, direction, sub))
                    elif shape_kind == 3:
                        pat_val, v0, sub_key, sub_val, v1, v2 = payload
                        assert root_key is not None
                        for cid in candidates:
                            for node in class_op_nodes[cid][root_key]:
                                if node.value != pat_val:
                                    continue
                                c0, right_cid = node.children
                                inner_nodes = class_op_nodes[right_cid].get(sub_key)
                                if not inner_nodes:
                                    continue
                                for inode in inner_nodes:
                                    if inode.value != sub_val:
                                        continue
                                    c1, c2 = inode.children
                                    if v0 == v1 and c0 != c1:
                                        continue
                                    if v0 == v2 and c0 != c2:
                                        continue
                                    if v1 == v2 and c1 != c2:
                                        continue
                                    sub = {v0: c0, v1: c1, v2: c2}
                                    if guard is not None and not guard(self, sub):  # type: ignore[arg-type]
                                        continue
                                    ex_rhs = lookup_frozen(rhs, sub, hashcons)
                                    if ex_rhs is not None and find(ex_rhs) == cid:
                                        continue
                                    matches.append((cid, lhs, rhs, rule, direction, sub))
                    else:
                        for cid in candidates:
                            found_substs.clear()
                            self._ematch_compiled(
                                lhs, cid, scratch_subst, found_substs, class_op_nodes
                            )
                            for subst in found_substs:
                                if guard is not None and not guard(self, subst):  # type: ignore[arg-type]
                                    continue
                                ex_rhs = lookup_frozen(rhs, subst, hashcons)
                                if ex_rhs is not None and find(ex_rhs) == cid:
                                    continue
                                matches.append((cid, lhs, rhs, rule, direction, subst))

                touched: set[EClassId] = set()
                self._dirty_classes = touched
                iter_changes = 0
                hit_node_limit = False
                for cid, lhs, rhs, rule, direction, subst in matches:
                    if self.num_nodes >= max_nodes:
                        hit_node_limit = True
                        break
                    existing_rhs = lookup(rhs, subst)
                    if existing_rhs is not None and find(existing_rhs) == find(cid):
                        continue
                    lhs_tid = self._instantiate_pattern(lhs, subst)
                    rhs_tid = self._instantiate_pattern(rhs, subst)
                    if find(lhs_tid) != find(rhs_tid):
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
                self._dirty_classes = None

                if stop_when is not None and stop_when(self):
                    stop_reason = "goal_reached"
                    break
                if hit_node_limit or self.num_nodes >= max_nodes:
                    stop_reason = "node_limit"
                    break
                if iter_changes == 0 and cong == 0:
                    stop_reason = "saturated"
                    break

                dirty_levels = self._dirty_ancestors(touched, max_pat_depth)
        finally:
            self._dirty_classes = None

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
