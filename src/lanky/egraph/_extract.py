"""Proof extraction and worklist/CSE cost-model extraction mixin for :class:`EGraph`.

Pure Python stdlib only — zero eager heavy imports.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from lanky.egraph.interop import from_term, to_term
from lanky.egraph.types import (
    AstSizeCost,
    CostModel,
    CseCostModel,
    EClassId,
    ENode,
    EquivalenceProof,
    Expr,
    NotEquivalentError,
    ProofStep,
    _ProofEdge,
    _prune_proof_steps,
    _replace_at,
    _WitnessTree,
    render_expr,
)

if TYPE_CHECKING:
    from lanky.egraph.engine import EGraph


class _EGraphExtractMixin:
    """Mixin implementing memoized DAG reconstruction, proof extraction, and cost extraction."""

    _term_nodes: list[ENode]
    _hashcons: dict[tuple[str, tuple[int, ...], Any], int]
    _eclasses: dict[EClassId, dict[ENode, int]]

    def find(self, cid: EClassId) -> EClassId: ...

    def rebuild(self) -> int: ...

    def _pf_path(self, start: int, end: int) -> list[tuple[int, int, _ProofEdge]]: ...

    # {{{ Memoized DAG reconstruction

    def expr_of(self, tid: EClassId, _memo: dict[int, Expr] | None = None) -> Expr:
        """Reconstruct the exact concrete :class:`Expr` of term ID ``tid`` in O(|DAG|)."""
        memo = {} if _memo is None else _memo
        cached = memo.get(tid)
        if cached is not None:
            return cached
        raw = self._term_nodes[tid]
        if not raw.children:
            expr = Expr(raw.op, (), raw.value)
        else:
            expr = Expr(raw.op, tuple(self.expr_of(c, memo) for c in raw.children), raw.value)
        memo[tid] = expr
        return expr

    def _witness_tree_of_tid(
        self, tid: int, _memo: dict[int, _WitnessTree] | None = None
    ) -> _WitnessTree:
        memo = {} if _memo is None else _memo
        cached = memo.get(tid)
        if cached is not None:
            return cached
        raw = self._term_nodes[tid]
        if not raw.children:
            tree = _WitnessTree(expr=Expr(raw.op, (), raw.value), witness_tid=tid, children=())
        else:
            children = tuple(self._witness_tree_of_tid(c, memo) for c in raw.children)
            expr = Expr(raw.op, tuple(c.expr for c in children), raw.value)
            tree = _WitnessTree(expr=expr, witness_tid=tid, children=children)
        memo[tid] = tree
        return tree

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
        witness_tid = self._hashcons.get((expr.op, tuple(child_roots), expr.value))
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

    def _emit_tid_path(
        self,
        start_tid: int,
        end_tid: int,
        prefix: tuple[int, ...],
        cur_expr: Expr,
        steps: list[ProofStep],
        expr_memo: dict[int, Expr],
    ) -> Expr:
        if start_tid == end_tid:
            return cur_expr
        for u, v, edge in self._pf_path(start_tid, end_tid):
            if edge.kind == "rewrite":
                target_sub = self.expr_of(v, expr_memo)
                next_expr = _replace_at(cur_expr, prefix, target_sub)
                if next_expr != cur_expr:
                    subst_map = MappingProxyType(
                        {name: self.expr_of(tid, expr_memo) for name, tid in edge.subst}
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
                        cur_expr = self._emit_tid_path(
                            cu, cv, (*prefix, idx), cur_expr, steps, expr_memo
                        )
        return cur_expr

    def _align_tree_to_witness(
        self,
        tree: _WitnessTree,
        prefix: tuple[int, ...],
        cur_expr: Expr,
        steps: list[ProofStep],
        expr_memo: dict[int, Expr],
    ) -> Expr:
        """Transform ``tree.expr`` at ``prefix`` into ``expr_of(tree.witness_tid)``."""
        raw_w = self._term_nodes[tree.witness_tid]
        for idx, (child_tree, w_child_tid) in enumerate(
            zip(tree.children, raw_w.children, strict=True)
        ):
            child_prefix = (*prefix, idx)
            cur_expr = self._align_tree_to_witness(
                child_tree, child_prefix, cur_expr, steps, expr_memo
            )
            cur_expr = self._emit_tid_path(
                child_tree.witness_tid, w_child_tid, child_prefix, cur_expr, steps, expr_memo
            )
        return cur_expr

    def _align_witness_to_tree(
        self,
        tree: _WitnessTree,
        prefix: tuple[int, ...],
        cur_expr: Expr,
        steps: list[ProofStep],
        expr_memo: dict[int, Expr],
    ) -> Expr:
        """Transform ``expr_of(tree.witness_tid)`` at ``prefix`` into ``tree.expr``."""
        raw_w = self._term_nodes[tree.witness_tid]
        for idx, (child_tree, w_child_tid) in enumerate(
            zip(tree.children, raw_w.children, strict=True)
        ):
            child_prefix = (*prefix, idx)
            cur_expr = self._emit_tid_path(
                w_child_tid, child_tree.witness_tid, child_prefix, cur_expr, steps, expr_memo
            )
            cur_expr = self._align_witness_to_tree(
                child_tree, child_prefix, cur_expr, steps, expr_memo
            )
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
        expr_memo: dict[int, Expr] = {}
        cur = tree1.expr
        cur = self._align_tree_to_witness(tree1, (), cur, raw_steps, expr_memo)
        cur = self._emit_tid_path(
            tree1.witness_tid, tree2.witness_tid, (), cur, raw_steps, expr_memo
        )
        cur = self._align_witness_to_tree(tree2, (), cur, raw_steps, expr_memo)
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

    # {{{ Cost-model extraction (worklist Dijkstra + CSE-aware DAG mode)

    def _compute_best_nodes(
        self, cost_model: CostModel
    ) -> tuple[dict[EClassId, float], dict[EClassId, int], dict[EClassId, tuple[ENode, int]]]:
        """Compute optimal bottom-up E-nodes using reverse-adjacency priority propagation.

        Runs in ``O(|E| log |V|)`` for monotone cost models (instead of quadratic
        ``O(|V| * |E|)`` Bellman-Ford), with a per-class relaxation cap to remain
        guaranteed-terminating even on custom non-monotone cost models.
        """
        if isinstance(cost_model, CseCostModel) and cost_model.cse_aware:
            return self._compute_best_nodes_cse(cost_model)

        best_cost: dict[EClassId, float] = {}
        best_depth: dict[EClassId, int] = {}
        best_node: dict[EClassId, tuple[ENode, int]] = {}
        parents_of: dict[EClassId, list[tuple[EClassId, ENode, int]]] = {}
        heap: list[tuple[float, int, EClassId]] = []

        node_cost = cost_model.node_cost
        for root, nodes in self._eclasses.items():
            for node, witness_tid in nodes.items():
                children = node.children
                if not children:
                    cand_cost = float(node_cost(node, (), ()))
                    prev_cost = best_cost.get(root, math.inf)
                    if cand_cost < prev_cost - 1e-12 or (
                        abs(cand_cost - prev_cost) <= 1e-12
                        and root in best_node
                        and witness_tid < best_node[root][1]
                    ):
                        best_cost[root] = cand_cost
                        best_depth[root] = 0
                        best_node[root] = (node, witness_tid)
                elif len(children) == 1:
                    parents_of.setdefault(children[0], []).append((root, node, witness_tid))
                elif len(children) == 2:
                    c0, c1 = children
                    parents_of.setdefault(c0, []).append((root, node, witness_tid))
                    if c1 != c0:
                        parents_of.setdefault(c1, []).append((root, node, witness_tid))
                else:
                    for c in set(children):
                        parents_of.setdefault(c, []).append((root, node, witness_tid))

        for root, cost in best_cost.items():
            heapq.heappush(heap, (cost, 0, root))

        relax_cap = len(self._eclasses) + 2
        relax_counts: dict[EClassId, int] = {}

        while heap:
            cost, depth, cid = heapq.heappop(heap)
            if cost > best_cost[cid] + 1e-12 or (
                abs(cost - best_cost[cid]) <= 1e-12 and depth > best_depth[cid]
            ):
                continue
            parent_list = parents_of.get(cid)
            if not parent_list:
                continue
            for root, node, witness_tid in parent_list:
                children = node.children
                arity = len(children)
                if arity == 1:
                    c0 = children[0]
                    if c0 not in best_cost:
                        continue
                    child_costs: tuple[float, ...] = (best_cost[c0],)
                    child_depths: tuple[int, ...] = (best_depth[c0],)
                    cand_depth = 1 + child_depths[0]
                elif arity == 2:
                    c0, c1 = children
                    if c0 not in best_cost or c1 not in best_cost:
                        continue
                    d0, d1 = best_depth[c0], best_depth[c1]
                    child_costs = (best_cost[c0], best_cost[c1])
                    child_depths = (d0, d1)
                    cand_depth = 1 + (d0 if d0 >= d1 else d1)
                else:
                    if any(c not in best_cost for c in children):
                        continue
                    child_costs = tuple(best_cost[c] for c in children)
                    child_depths = tuple(best_depth[c] for c in children)
                    cand_depth = 1 + max(child_depths)

                cand_cost = float(node_cost(node, child_costs, child_depths))
                prev_cost = best_cost.get(root, math.inf)
                prev_depth = best_depth.get(root, 1 << 30)
                prev_tid = best_node[root][1] if root in best_node else (1 << 30)
                if cand_cost < prev_cost - 1e-12 or (
                    abs(cand_cost - prev_cost) <= 1e-12
                    and (
                        cand_depth < prev_depth
                        or (cand_depth == prev_depth and witness_tid < prev_tid)
                    )
                ):
                    count = relax_counts.get(root, 0) + 1
                    if count > relax_cap:
                        continue
                    relax_counts[root] = count
                    best_cost[root] = cand_cost
                    best_depth[root] = cand_depth
                    best_node[root] = (node, witness_tid)
                    heapq.heappush(heap, (cand_cost, cand_depth, root))

        return best_cost, best_depth, best_node

    def _compute_best_nodes_cse(
        self, cost_model: CseCostModel
    ) -> tuple[dict[EClassId, float], dict[EClassId, int], dict[EClassId, tuple[ENode, int]]]:
        """DAG/CSE-aware extraction pricing each shared E-class once per extracted DAG."""
        best_cost: dict[EClassId, float] = {}
        best_depth: dict[EClassId, int] = {}
        best_node: dict[EClassId, tuple[ENode, int]] = {}
        best_deps: dict[EClassId, frozenset[EClassId]] = {}
        local_costs: dict[EClassId, float] = {}
        parents_of: dict[EClassId, list[tuple[EClassId, ENode, int]]] = {}
        heap: list[tuple[float, int, EClassId]] = []

        depth_w = cost_model.depth_weight
        local_fn = cost_model.local_cost

        for root, nodes in self._eclasses.items():
            for node, witness_tid in nodes.items():
                children = node.children
                if not children:
                    lc = float(local_fn(node))
                    prev_cost = best_cost.get(root, math.inf)
                    if lc < prev_cost - 1e-12:
                        best_cost[root] = lc
                        best_depth[root] = 0
                        best_node[root] = (node, witness_tid)
                        best_deps[root] = frozenset((root,))
                        local_costs[root] = lc
                else:
                    for c in set(children):
                        parents_of.setdefault(c, []).append((root, node, witness_tid))

        for root, cost in best_cost.items():
            heapq.heappush(heap, (cost, 0, root))

        relax_cap = len(self._eclasses) + 2
        relax_counts: dict[EClassId, int] = {}

        while heap:
            cost, depth, cid = heapq.heappop(heap)
            if cost > best_cost[cid] + 1e-12 or (
                abs(cost - best_cost[cid]) <= 1e-12 and depth > best_depth[cid]
            ):
                continue
            parent_list = parents_of.get(cid)
            if not parent_list:
                continue
            for root, node, witness_tid in parent_list:
                children = node.children
                if any(c not in best_deps for c in children):
                    continue
                # Prevent cycles in extracted DAG
                if any(root in best_deps[c] for c in children):
                    continue
                lc = float(local_fn(node))
                if len(children) == 1:
                    c0 = children[0]
                    union_deps = best_deps[c0] | frozenset((root,))
                    dag_cost = lc + best_cost[c0] - (depth_w * best_depth[c0] if depth_w else 0.0)
                    cand_depth = 1 + best_depth[c0]
                else:
                    merged: set[EClassId] = set()
                    max_d = 0
                    for c in children:
                        merged.update(best_deps[c])
                        d = best_depth[c]
                        if d > max_d:
                            max_d = d
                    dag_cost = lc + sum(local_costs[c] for c in merged)
                    merged.add(root)
                    union_deps = frozenset(merged)
                    cand_depth = 1 + max_d
                cand_cost = dag_cost + (depth_w * cand_depth if depth_w else 0.0)
                prev_cost = best_cost.get(root, math.inf)
                prev_depth = best_depth.get(root, 1 << 30)
                if cand_cost < prev_cost - 1e-12 or (
                    abs(cand_cost - prev_cost) <= 1e-12 and cand_depth < prev_depth
                ):
                    count = relax_counts.get(root, 0) + 1
                    if count > relax_cap:
                        continue
                    relax_counts[root] = count
                    best_cost[root] = cand_cost
                    best_depth[root] = cand_depth
                    best_node[root] = (node, witness_tid)
                    best_deps[root] = union_deps
                    local_costs[root] = lc
                    heapq.heappush(heap, (cand_cost, cand_depth, root))

        return best_cost, best_depth, best_node

    def _build_extracted_tree(
        self,
        root: EClassId,
        best_node: Mapping[EClassId, tuple[ENode, int]],
        visiting: set[EClassId],
        memo: dict[EClassId, _WitnessTree],
    ) -> _WitnessTree:
        cid = self.find(root)
        cached = memo.get(cid)
        if cached is not None:
            return cached
        if cid in visiting:
            raise RuntimeError(f"cycle detected while extracting E-class {cid}")
        visiting.add(cid)
        try:
            node, witness_tid = best_node[cid]
            child_trees = tuple(
                self._build_extracted_tree(c, best_node, visiting, memo) for c in node.children
            )
            expr = Expr(node.op, tuple(c.expr for c in child_trees), node.value)
            tree = _WitnessTree(expr=expr, witness_tid=witness_tid, children=child_trees)
            memo[cid] = tree
            return tree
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
        extracted_tree = self._build_extracted_tree(root, best_node, set(), {})
        source_tree = self._witness_tree_of_tid(root_id)

        raw_steps: list[ProofStep] = []
        expr_memo: dict[int, Expr] = {}
        cur = source_tree.expr
        cur = self._emit_tid_path(
            source_tree.witness_tid, extracted_tree.witness_tid, (), cur, raw_steps, expr_memo
        )
        cur = self._align_witness_to_tree(extracted_tree, (), cur, raw_steps, expr_memo)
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


# Keep mypy/pyright aware that EGraph subclasses _EGraphExtractMixin
_EGRAPH_TYPE_HINT: type[EGraph] | None = None
