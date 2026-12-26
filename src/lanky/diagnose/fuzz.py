"""Adversarial boundary fuzzer and claim counterexample diagnosis."""

from __future__ import annotations

import random
from collections.abc import Iterator, Mapping, Sequence
from fractions import Fraction
from typing import Any

import pymbolic.primitives as prim

from lanky._term_ops import unrefined
from lanky.diagnose.core import (
    _COMPLEX_BOUNDARIES,
    _EXP_INT_BOUNDARIES,
    _EXP_NAT_BOUNDARIES,
    _GAPS,
    _INT_BOUNDARIES,
    _MAX_EXP_BOUND,
    _MAX_SIZE_BOUND,
    _NAT_BOUNDARIES,
    _REAL_BOUNDARIES,
    _SIZE_INT_BOUNDARIES,
    _SIZE_NAT_BOUNDARIES,
    ClaimDiagnosis,
    ViolatedSubexpr,
    _attribute_violation,
    _clone_value,
    _describe_witness,
    _eval_candidate,
    _extract_exponent_vars,
    _extract_int_constants,
    _extract_scalar_equalities,
    _fmt_assignment,
    _require_claim,
    _try_solve_scalar,
)
from lanky.diagnose.shrink import _shrink_context
from lanky.intervals import ComplexValue
from lanky.prelude import FinType, FnType, Sort
from lanky.terms import Undecided, evaluate, exact_reading, render, truth_value
from lanky.testing import (
    MAX_NAT,
    REJECTION_FACTOR,
    SkipSample,
    Table,
    sample_value,
    sampling_order,
    satisfy_hypotheses,
    sort_sampler,
    walk_shape,
)
from lanky.theory import Claim

# {{{ adversarial boundary fuzzer


def _boundary_pool_for_sort(
    sort: Any,
    *,
    is_size: bool,
    is_exp: bool = False,
    ast_constants: Sequence[int],
) -> list[Any]:
    """Ordered adversarial scalar boundary candidates for ``sort``."""
    base = unrefined(sort)
    if isinstance(base, Sort):
        if base.name == "Nat":
            if is_size:
                pool = list(_SIZE_NAT_BOUNDARIES)
            elif is_exp:
                pool = list(_EXP_NAT_BOUNDARIES)
            else:
                pool = list(_NAT_BOUNDARIES)
            cap = _MAX_SIZE_BOUND if is_size else (_MAX_EXP_BOUND if is_exp else None)
            for c in ast_constants:
                for neighbor in (c - 1, c, c + 1):
                    if neighbor >= 0 and (cap is None or neighbor <= cap):
                        if neighbor not in pool:
                            pool.append(neighbor)
            return pool
        if base.name == "Int":
            if is_size:
                pool = list(_SIZE_INT_BOUNDARIES)
            elif is_exp:
                pool = list(_EXP_INT_BOUNDARIES)
            else:
                pool = list(_INT_BOUNDARIES)
            cap = _MAX_SIZE_BOUND if is_size else (_MAX_EXP_BOUND if is_exp else None)
            for c in ast_constants:
                for neighbor in (c - 1, c, c + 1):
                    if cap is None or -2 <= neighbor <= cap:
                        if neighbor not in pool:
                            pool.append(neighbor)
            return pool
        if base.name == "Real":
            rpool: list[Any] = list(_REAL_BOUNDARIES)
            for c in ast_constants:
                for neighbor in (c - 1, c, c + 1):
                    frac = Fraction(neighbor)
                    if frac not in rpool:
                        rpool.append(frac)
            return rpool
        if base.name in ("Bool", "Prop"):
            return [False, True]
        if base.name == "Complex":
            return list(_COMPLEX_BOUNDARIES)
    return [0, 1]


def _make_boundary_table(
    sort: FnType,
    context: dict[str, Any],
    name: str,
    pattern: str,
    rng: random.Random,
) -> Table | None:
    """Build a structured adversarial Table for ``Fn[Fin[bound], codomain]``."""
    dom = unrefined(sort.domain)
    if not isinstance(dom, FinType):
        return None
    try:
        bound = int(evaluate(dom.bound, context))
    except Exception:  # noqa: BLE001
        return None
    if bound < 0 or bound > 64:
        return None
    if bound == 0:
        return Table([], name=name, codomain=sort.codomain)
    cod = unrefined(sort.codomain)
    if isinstance(cod, FnType):
        rows: list[Any] = []
        for _ in range(bound):
            row = _make_boundary_table(cod, context, "a family", pattern, rng)
            if row is None:
                return None
            rows.append(row)
        return Table(rows, name=name, codomain=sort.codomain)
    if isinstance(cod, FinType):
        try:
            cbound = int(evaluate(cod.bound, context))
        except Exception:  # noqa: BLE001
            return None
        if cbound <= 0:
            return None
        if pattern == "zeros":
            vals = [0] * bound
        elif pattern == "ones":
            vals = [min(1, cbound - 1)] * bound
        elif pattern == "inc":
            vals = [i % cbound for i in range(bound)]
        elif pattern == "max":
            vals = [cbound - 1] * bound
        else:
            vals = [rng.randrange(cbound) for _ in range(bound)]
        return Table(vals, name=name, codomain=sort.codomain)
    if isinstance(cod, Sort):
        if cod.name == "Nat":
            if pattern == "zeros":
                vals = [0] * bound
            elif pattern == "ones":
                vals = [1] * bound
            elif pattern == "inc":
                vals = list(range(bound))
            elif pattern == "dec":
                vals = list(range(bound - 1, -1, -1))
            else:
                vals = [rng.randrange(MAX_NAT + 1) for _ in range(bound)]
            return Table(vals, name=name, codomain=sort.codomain)
        if cod.name == "Int":
            if pattern == "zeros":
                vals = [0] * bound
            elif pattern == "ones":
                vals = [1] * bound
            elif pattern == "neg":
                vals = [-1] * bound
            elif pattern == "inc":
                vals = list(range(bound))
            else:
                vals = [rng.randrange(-MAX_NAT, MAX_NAT + 1) for _ in range(bound)]
            return Table(vals, name=name, codomain=sort.codomain)
        if cod.name == "Real":
            if pattern == "zeros":
                vals = [Fraction(0)] * bound
            elif pattern == "ones":
                vals = [Fraction(1)] * bound
            elif pattern == "neg":
                vals = [Fraction(-1)] * bound
            else:
                vals = [Fraction(rng.randrange(-4, 5), rng.randrange(1, 5)) for _ in range(bound)]
            return Table(vals, name=name, codomain=sort.codomain)
        if cod.name in ("Bool", "Prop"):
            vals = [pattern == "ones"] * bound if pattern in ("zeros", "ones") else [
                rng.random() < 0.5 for _ in range(bound)
            ]
            return Table(vals, name=name, codomain=sort.codomain)
    return None


def _complete_assignment(
    ordered_vars: Sequence[tuple[str, Any]],
    hypotheses: Sequence[Any],
    sorts: Mapping[str, Any],
    scalar_eqs: Mapping[str, list[Any]],
    sizes: set[str],
    partial: Mapping[str, Any],
    table_pattern: str,
    rng: random.Random,
    *,
    max_int: int = MAX_NAT,
) -> dict[str, Any] | None:
    """Fill remaining variables, solve scalar equalities, and satisfy table definitions."""
    ctx: dict[str, Any] = {}
    sampler = sort_sampler(rng, ctx)
    with exact_reading():
        for name, sort in ordered_vars:
            if name in partial:
                ctx[name] = _clone_value(partial[name])
                continue
            if name in scalar_eqs:
                ok, solved = _try_solve_scalar(name, sort, scalar_eqs[name], ctx, sampler, sizes)
                if ok:
                    ctx[name] = solved
                    continue
            base = unrefined(sort)
            if isinstance(base, FnType) and isinstance(unrefined(base.domain), FinType):
                tbl = _make_boundary_table(base, ctx, name, table_pattern, rng)
                if tbl is not None:
                    ctx[name] = tbl
                    continue
            try:
                cap = min(max_int, _MAX_SIZE_BOUND) if name in sizes else max_int
                ctx[name] = sample_value(sort, rng, ctx, name, largest_integer=cap)
            except (SkipSample, Undecided, *_GAPS, TypeError, ValueError):
                return None
        if hypotheses:
            try:
                satisfy_hypotheses(hypotheses, ctx, sorts, sampler)
            except (SkipSample, Undecided, *_GAPS, TypeError, ValueError):
                return None
    return ctx


def _generate_boundary_partials(
    ordered_vars: Sequence[tuple[str, Any]],
    sizes: set[str],
    exp_vars: set[str],
    ast_constants: Sequence[int],
    pools: Mapping[str, list[Any]],
    scalar_eqs: Mapping[str, list[Any]],
) -> Iterator[tuple[dict[str, Any], str]]:
    """Yield structured adversarial partial assignments ``(partial, table_pattern)``."""
    scalar_vars = [
        (name, sort)
        for name, sort in ordered_vars
        if not isinstance(unrefined(sort), FnType | FinType)
    ]
    independent_scalars = [
        (name, sort) for name, sort in scalar_vars if name not in scalar_eqs
    ]

    def val_for(sort: Any, target: int, *, is_size: bool, is_exp: bool = False) -> Any:
        base = unrefined(sort)
        cap = _MAX_SIZE_BOUND if is_size else (_MAX_EXP_BOUND if is_exp else None)
        if isinstance(base, Sort):
            if base.name == "Nat":
                v = max(0, target)
                return min(v, cap) if cap is not None else v
            if base.name == "Int":
                return min(max(target, -1), cap) if cap is not None else target
            if base.name == "Real":
                return Fraction(target)
            if base.name in ("Bool", "Prop"):
                return bool(target)
            if base.name == "Complex":
                return ComplexValue(Fraction(target), Fraction(0))
        return max(0, target)

    # Tier 1: Uniform anchors (all-0, all-1, all--1, all-2, lo==hi, int32 boundary)
    for anchor in (0, 1, -1, 2, 3, 2**15, 2**31 - 1):
        partial = {
            name: val_for(sort, anchor, is_size=name in sizes, is_exp=name in exp_vars)
            for name, sort in independent_scalars
        }
        for pat in ("zeros", "ones", "inc"):
            yield partial, pat

    # Tier 1b: Empty & single-element sizes with adversarial non-size values
    if sizes:
        for sz in (0, 1, 2):
            for non_sz in (0, 1, -1, 2, 2**31 - 1):
                partial = {
                    name: val_for(
                        sort,
                        sz if name in sizes else non_sz,
                        is_size=name in sizes,
                        is_exp=name in exp_vars,
                    )
                    for name, sort in independent_scalars
                }
                for pat in ("zeros", "ones", "inc"):
                    yield partial, pat

    # Tier 1c: Adjacent pairs (lo, hi) = (0, 1), (1, 0), (-1, 0), (1, 2), (2^31-1, 2^31)
    if len(independent_scalars) >= 2:
        for a, b in ((0, 1), (1, 0), (-1, 0), (0, -1), (1, 2), (2, 1), (0, 2), (2**31 - 1, 2**31)):
            partial = {}
            for idx, (name, sort) in enumerate(independent_scalars):
                partial[name] = val_for(
                    sort,
                    a if idx % 2 == 0 else b,
                    is_size=name in sizes,
                    is_exp=name in exp_vars,
                )
            yield partial, "zeros"
            yield partial, "inc"

    # Tier 2: Single-variable boundary sweep from bases 0 and 1
    for base_anchor in (0, 1):
        base_map = {
            name: val_for(sort, base_anchor, is_size=name in sizes, is_exp=name in exp_vars)
            for name, sort in independent_scalars
        }
        for name, _sort in independent_scalars:
            for cand in pools.get(name, ()):
                partial = dict(base_map)
                partial[name] = cand
                yield partial, "zeros"
                if any(isinstance(unrefined(s), FnType) for _, s in ordered_vars):
                    yield partial, "ones"

    # Tier 3: Pairwise small-boundary grid for up to 6 independent scalar variables
    if 2 <= len(independent_scalars) <= 6:
        for i in range(len(independent_scalars)):
            n1, s1 = independent_scalars[i]
            p1 = pools.get(n1, ())[:5]
            for j in range(i + 1, len(independent_scalars)):
                n2, s2 = independent_scalars[j]
                p2 = pools.get(n2, ())[:5]
                base_map = {
                    name: val_for(sort, 0, is_size=name in sizes, is_exp=name in exp_vars)
                    for name, sort in independent_scalars
                }
                for v1 in p1:
                    for v2 in p2:
                        partial = dict(base_map)
                        partial[n1] = v1
                        partial[n2] = v2
                        yield partial, "zeros"


def _diagnose_term(
    claim_name: str,
    variables: Sequence[tuple[str, Any]],
    hypotheses: Sequence[Any],
    goal: Any,
    *,
    max_trials: int = 200,
    seed: int = 0,
    shrink_steps_limit: int = 500,
) -> ClaimDiagnosis:
    """Core boundary fuzzer + delta shrinker + failure attributor on a raw term."""
    if not variables and not hypotheses and not isinstance(goal, prim.ExpressionNode):
        holds = bool(truth_value(goal, goal))
        if holds:
            return ClaimDiagnosis(
                claim_name=claim_name,
                status="NO_COUNTEREXAMPLE_FOUND",
                summary=f"{claim_name}: constant True; no counterexample exists",
                trials=1,
                valid_trials=1,
            )
        violated = ViolatedSubexpr(expr=render(goal), term=goal)
        return ClaimDiagnosis(
            claim_name=claim_name,
            status="COUNTEREXAMPLE_FOUND",
            minimal_witness={},
            raw_witness={},
            violated_subexpr=violated,
            summary=f"{claim_name}: constant False violates {violated.format()}",
            trials=1,
            valid_trials=1,
        )

    rng = random.Random(seed)
    ordered = sampling_order(variables)
    sorts = dict(ordered)
    sizes, depth = walk_shape(ordered, hypotheses, goal)
    exp_vars = _extract_exponent_vars([*hypotheses, goal])
    ast_constants = _extract_int_constants([*hypotheses, goal])
    scalar_eqs = _extract_scalar_equalities(hypotheses, sorts)
    pools = {
        name: _boundary_pool_for_sort(
            sort,
            is_size=name in sizes,
            is_exp=name in exp_vars,
            ast_constants=ast_constants,
        )
        for name, sort in ordered
    }
    max_size_draw = min(_MAX_SIZE_BOUND, max(2, int(256 ** (1 / depth)))) if depth else MAX_NAT

    trials = 0
    valid_trials = 0
    undecided_trials = 0
    seen: set[str] = set()

    def test_context(ctx: dict[str, Any]) -> ClaimDiagnosis | None:
        nonlocal trials, valid_trials, undecided_trials
        key = repr(_describe_witness(ordered, ctx))
        if key in seen:
            return None
        seen.add(key)
        trials += 1
        verdict = _eval_candidate(ordered, hypotheses, goal, ctx, rng)
        if verdict == "INVALID":
            return None
        if verdict == "UNDECIDED":
            undecided_trials += 1
            return None
        valid_trials += 1
        if verdict == "FAIL":
            raw_desc = _describe_witness(variables, ctx)
            shrunk_ctx, s_steps = _shrink_context(
                variables, hypotheses, goal, ctx, max_steps=shrink_steps_limit, seed=seed
            )
            min_desc = _describe_witness(variables, shrunk_ctx)
            with exact_reading():
                violated = _attribute_violation(goal, shrunk_ctx, sort_sampler(rng, shrunk_ctx))
            at_part = f" (at {_fmt_assignment(violated.point)})" if violated.point else ""
            witness_str = _fmt_assignment(min_desc) if min_desc else "{}"
            summary = f"Counterexample {witness_str}{at_part} violates {violated.format()}"
            return ClaimDiagnosis(
                claim_name=claim_name,
                status="COUNTEREXAMPLE_FOUND",
                minimal_witness=min_desc,
                raw_witness=raw_desc,
                violated_subexpr=violated,
                summary=summary,
                trials=trials,
                valid_trials=valid_trials,
                undecided_trials=undecided_trials,
                shrink_steps=s_steps,
            )
        return None

    # Phase 1: Structured adversarial boundary probes
    boundary_budget = max(max_trials * 2, 100)
    for partial, pattern in _generate_boundary_partials(
        ordered, sizes, exp_vars, ast_constants, pools, scalar_eqs
    ):
        if trials >= boundary_budget and valid_trials >= max_trials:
            break
        ctx = _complete_assignment(
            ordered, hypotheses, sorts, scalar_eqs, sizes, partial, pattern, rng,
            max_int=max_size_draw,
        )
        if ctx is None:
            continue
        found = test_context(ctx)
        if found is not None:
            return found

    # Phase 2: Randomized trials (mixing boundary-pool picks and standard sampling)
    random_budget = max_trials * REJECTION_FACTOR
    for step in range(random_budget):
        if valid_trials >= max_trials:
            break
        partial = {}
        if step % 3 == 0:
            # Boundary-biased random draw
            for name, sort in ordered:
                if name in scalar_eqs:
                    continue
                if not isinstance(unrefined(sort), FnType | FinType):
                    pool = pools.get(name)
                    if pool:
                        partial[name] = rng.choice(pool)
        pattern = rng.choice(("rand", "zeros", "ones", "inc"))
        ctx = _complete_assignment(
            ordered, hypotheses, sorts, scalar_eqs, sizes, partial, pattern, rng,
            max_int=max_size_draw,
        )
        if ctx is None:
            continue
        found = test_context(ctx)
        if found is not None:
            return found

    if valid_trials == 0:
        return ClaimDiagnosis(
            claim_name=claim_name,
            status="HYPOTHESIS_UNSATISFIABLE",
            minimal_witness=None,
            violated_subexpr=None,
            summary=(
                f"No assignment satisfied the hypotheses of {claim_name} "
                f"across {trials} trials"
            ),
            trials=trials,
            valid_trials=0,
            undecided_trials=undecided_trials,
        )

    return ClaimDiagnosis(
        claim_name=claim_name,
        status="NO_COUNTEREXAMPLE_FOUND",
        minimal_witness=None,
        violated_subexpr=None,
        summary=(
            f"No counterexample found for {claim_name} across "
            f"{valid_trials} valid trials ({trials} probes)"
        ),
        trials=trials,
        valid_trials=valid_trials,
        undecided_trials=undecided_trials,
    )


def diagnose_claim(
    claim_fn: Claim,
    *,
    max_trials: int = 200,
    seed: int = 0,
) -> ClaimDiagnosis:
    """Adversarially fuzz ``claim_fn``, delta-shrink any counterexample, and attribute failure."""
    claim = _require_claim(claim_fn)
    return _diagnose_term(
        claim.__name__,
        claim.variables,
        [prop for _, prop in claim.hypotheses],
        claim.goal,
        max_trials=max_trials,
        seed=seed,
    )


# }}}


