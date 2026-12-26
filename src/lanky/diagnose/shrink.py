"""Complexity metric and delta counterexample shrinker."""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from fractions import Fraction
from numbers import Integral
from typing import Any

from lanky._term_ops import unrefined
from lanky.diagnose.core import (
    _GAPS,
    _clone_context,
    _clone_value,
    _describe_witness,
    _eval_candidate,
    _extract_scalar_equalities,
    _normalize_witness,
    _require_claim,
    _try_solve_scalar,
)
from lanky.intervals import ComplexValue
from lanky.prelude import FinType, FnType, Sort
from lanky.terms import Undecided, evaluate, exact_reading
from lanky.testing import (
    SkipSample,
    Table,
    sampling_order,
    satisfy_hypotheses,
    sort_sampler,
    walk_shape,
)
from lanky.theory import Claim

# {{{ complexity metric & delta counterexample shrinker


def _value_complexity(value: Any) -> tuple[int, float, int]:
    """Lexicographic complexity ``(table_len, scalar_magnitude, negative_count)``."""
    if isinstance(value, Table):
        t_len = len(value.values)
        mag = 0.0
        neg = 0
        for item in value.values:
            c_len, c_mag, c_neg = _value_complexity(item)
            t_len += c_len
            mag += c_mag
            neg += c_neg
        return (t_len, mag, neg)
    if isinstance(value, bool):
        return (0, 1.0 if value else 0.0, 0)
    if isinstance(value, Integral):
        v = int(value)
        return (0, float(abs(v)), 1 if v < 0 else 0)
    if isinstance(value, Fraction):
        return (0, float(abs(value.numerator) + (value.denominator - 1)), 1 if value < 0 else 0)
    if isinstance(value, float):
        return (0, abs(value), 1 if value < 0 else 0)
    if isinstance(value, ComplexValue | complex):
        r_len, r_mag, r_neg = _value_complexity(value.real)
        i_len, i_mag, i_neg = _value_complexity(value.imag)
        return (r_len + i_len, r_mag + i_mag, r_neg + i_neg)
    return (0, 0.0, 0)


def _context_complexity(
    variables: Sequence[tuple[str, Any]],
    context: Mapping[str, Any],
) -> tuple[int, float, int]:
    t_len = 0
    mag = 0.0
    neg = 0
    for name, _ in variables:
        if name in context:
            c_len, c_mag, c_neg = _value_complexity(context[name])
            t_len += c_len
            mag += c_mag
            neg += c_neg
    return (t_len, mag, neg)


def _resize_table(
    table: Table,
    sort: FnType,
    context: dict[str, Any],
    *,
    from_tail: bool = False,
) -> Table | None:
    """Resize ``table`` (recursively) to match updated bounds in ``context``."""
    dom = unrefined(sort.domain)
    if not isinstance(dom, FinType):
        return _clone_value(table)
    try:
        new_bound = int(evaluate(dom.bound, context))
    except Exception:  # noqa: BLE001
        return None
    if new_bound < 0 or new_bound > 256:
        return None
    vals = table.values
    if new_bound <= len(vals):
        sliced = vals[len(vals) - new_bound :] if from_tail else vals[:new_bound]
    else:
        pad_count = new_bound - len(vals)
        pad_val = _default_zero_for_sort(sort.codomain, context)
        if pad_val is None:
            return None
        sliced = [*vals, *(_clone_value(pad_val) for _ in range(pad_count))]
    cod = unrefined(sort.codomain)
    if isinstance(cod, FnType):
        new_rows: list[Any] = []
        for row in sliced:
            if not isinstance(row, Table):
                return None
            resized = _resize_table(row, cod, context, from_tail=from_tail)
            if resized is None:
                return None
            new_rows.append(resized)
        return Table(new_rows, name=table.name, codomain=table.codomain)
    return Table([_clone_value(v) for v in sliced], name=table.name, codomain=table.codomain)


def _default_zero_for_sort(sort: Any, context: dict[str, Any]) -> Any:
    base = unrefined(sort)
    if isinstance(base, Sort):
        if base.name in ("Nat", "Int"):
            return 0
        if base.name == "Real":
            return Fraction(0)
        if base.name in ("Bool", "Prop"):
            return False
        if base.name == "Complex":
            return ComplexValue(Fraction(0), Fraction(0))
    if isinstance(base, FinType):
        try:
            bound = int(evaluate(base.bound, context))
        except Exception:  # noqa: BLE001
            return None
        return 0 if bound > 0 else None
    if isinstance(base, FnType):
        dom = unrefined(base.domain)
        if isinstance(dom, FinType):
            try:
                bound = int(evaluate(dom.bound, context))
            except Exception:  # noqa: BLE001
                return None
            if bound < 0 or bound > 256:
                return None
            if bound == 0:
                return Table([], codomain=base.codomain)
            entry = _default_zero_for_sort(base.codomain, context)
            if entry is None:
                return None
            return Table([_clone_value(entry) for _ in range(bound)], codomain=base.codomain)
    return None


def _adapt_dependents(
    ordered_vars: Sequence[tuple[str, Any]],
    hypotheses: Sequence[Any],
    sorts: Mapping[str, Any],
    scalar_eqs: Mapping[str, list[Any]],
    sizes: set[str],
    candidate: dict[str, Any],
    rng: random.Random,
    *,
    from_tail: bool = False,
    recompute_defs: bool = False,
) -> dict[str, Any] | None:
    """Resize dependent tables and optionally re-run definitional hypotheses."""
    ctx = _clone_context(candidate)
    sampler = sort_sampler(rng, ctx)
    with exact_reading():
        if recompute_defs and scalar_eqs:
            for name, sort in ordered_vars:
                if name in scalar_eqs:
                    ok, val = _try_solve_scalar(name, sort, scalar_eqs[name], ctx, sampler, sizes)
                    if ok:
                        ctx[name] = val
        for name, sort in ordered_vars:
            base = unrefined(sort)
            if isinstance(base, FinType):
                try:
                    bound = int(evaluate(base.bound, ctx))
                except Exception:  # noqa: BLE001
                    return None
                if bound <= 0:
                    return None
                if isinstance(ctx.get(name), int) and ctx[name] >= bound:
                    ctx[name] = bound - 1
            elif isinstance(base, FnType) and isinstance(ctx.get(name), Table):
                resized = _resize_table(ctx[name], base, ctx, from_tail=from_tail)
                if resized is None:
                    return None
                ctx[name] = resized
        if recompute_defs and hypotheses:
            try:
                satisfy_hypotheses(hypotheses, ctx, sorts, sampler)
            except (SkipSample, Undecided, *_GAPS, TypeError, ValueError):
                pass
    return ctx


def _shrink_int_candidates(x: int, *, allow_neg: bool) -> list[int]:
    """Ordered candidate values strictly closer to 0 (or positive twin) than ``x``."""
    out: list[int] = []
    if x == 0:
        return out
    out.append(0)
    if x < 0 and allow_neg:
        out.append(-x)
    if abs(x) > 1:
        out.append(1 if x > 0 else -1)
    # Binary search halving steps toward 0
    step = abs(x) // 2
    while step >= 1:
        cand = x - step if x > 0 else x + step
        if cand != x and cand not in out and (allow_neg or cand >= 0):
            out.append(cand)
        step //= 2
    neighbor = x - 1 if x > 0 else x + 1
    if neighbor not in out and (allow_neg or neighbor >= 0):
        out.append(neighbor)
    return out


def _shrink_real_candidates(x: Fraction) -> list[Fraction]:
    out: list[Fraction] = []
    if x == 0:
        return out
    out.append(Fraction(0))
    if x < 0:
        out.append(-x)
    if abs(x) > 1:
        out.append(Fraction(1) if x > 0 else Fraction(-1))
    trunc = Fraction(int(x))
    if trunc != x and trunc not in out:
        out.append(trunc)
    half = x / 2
    if half != x and half not in out:
        out.append(half)
    for denom in (1, 2, 4, 10):
        approx = Fraction(round(x * denom), denom)
        if approx != x and abs(approx) <= abs(x) and approx not in out:
            out.append(approx)
    return out


def _shrink_context(
    variables: Sequence[tuple[str, Any]],
    hypotheses: Sequence[Any],
    goal: Any,
    initial: dict[str, Any],
    *,
    max_steps: int = 500,
    seed: int = 0,
) -> tuple[dict[str, Any], int]:
    """Delta-shrink ``initial`` toward zero/minimum length while preserving violation."""
    rng = random.Random(seed)
    ordered = sampling_order(variables)
    sorts = dict(ordered)
    sizes, _depth = walk_shape(ordered, hypotheses, goal)
    scalar_eqs = _extract_scalar_equalities(hypotheses, sorts)

    best = _clone_context(initial)
    best_score = _context_complexity(ordered, best)
    steps = 0

    def try_candidate(
        raw_cand: dict[str, Any],
        *,
        adapt: bool = False,
    ) -> bool:
        nonlocal best, best_score, steps
        variants: list[dict[str, Any]] = []
        if not adapt:
            variants.append(raw_cand)
        else:
            for from_tail in (False, True):
                for recompute in (False, True):
                    adapted = _adapt_dependents(
                        ordered,
                        hypotheses,
                        sorts,
                        scalar_eqs,
                        sizes,
                        raw_cand,
                        rng,
                        from_tail=from_tail,
                        recompute_defs=recompute,
                    )
                    if adapted is not None:
                        variants.append(adapted)
        for cand in variants:
            score = _context_complexity(ordered, cand)
            if score >= best_score:
                continue
            if _eval_candidate(ordered, hypotheses, goal, cand, rng) == "FAIL":
                best = cand
                best_score = score
                steps += 1
                return True
        return False

    def shrink_table_entries(
        table: Table, setter_path: list[int], var_name: str, entry_sort: Any
    ) -> bool:
        """Shrink entries of a Table in-place via candidate clones."""
        changed = False
        cod = unrefined(entry_sort)
        for idx in range(len(table.values)):
            if steps >= max_steps:
                return changed
            val = table.values[idx]
            if isinstance(val, Table) and isinstance(cod, FnType):
                if shrink_table_entries(val, [*setter_path, idx], var_name, cod.codomain):
                    changed = True
                continue
            if isinstance(val, int) and not isinstance(val, bool):
                allow_neg = isinstance(cod, Sort) and cod.name == "Int"
                cands = _shrink_int_candidates(val, allow_neg=allow_neg)
            elif isinstance(val, Fraction):
                cands = _shrink_real_candidates(val)
            elif isinstance(val, bool) and val:
                cands = [False]
            else:
                continue
            for new_v in cands:
                if steps >= max_steps:
                    return changed
                probe = _clone_context(best)
                target = probe[var_name]
                for p in setter_path:
                    target = target.values[p]
                target.values[idx] = new_v
                # Try both direct and with hypothesis recomputation (e.g., scan tables)
                if try_candidate(probe, adapt=False) or try_candidate(probe, adapt=True):
                    changed = True
                    # Refresh table reference from updated best
                    target = best[var_name]
                    for p in setter_path:
                        target = target.values[p]
                    table = target
                    break
        return changed

    improved = True
    while improved and steps < max_steps:
        improved = False

        # Pass 1: individual scalar variables (including size variables with table resizing)
        for name, sort in ordered:
            if steps >= max_steps:
                break
            val = best[name]
            base = unrefined(sort)
            is_size = name in sizes
            if isinstance(val, int) and not isinstance(val, bool):
                allow_neg = isinstance(base, Sort) and base.name == "Int"
                # First try direct quick targets (0, 1, -1, -val) then binary search toward 0
                if val == 0:
                    continue
                quick = [0]
                if val < 0 and allow_neg:
                    quick.append(-val)
                if abs(val) > 1:
                    quick.append(1 if val > 0 else -1)
                shrunk_var = False
                for q in quick:
                    if not allow_neg and q < 0:
                        continue
                    probe = _clone_context(best)
                    probe[name] = q
                    if try_candidate(probe, adapt=is_size or bool(scalar_eqs)) or (
                        not is_size and try_candidate(probe, adapt=True)
                    ):
                        shrunk_var = True
                        improved = True
                        break
                if shrunk_var:
                    continue
                # Binary search between 0 and current val
                lo_v = 0
                hi_v = abs(val)
                sign = 1 if val > 0 else -1
                while lo_v + 1 < hi_v and steps < max_steps:
                    mid = (lo_v + hi_v) // 2
                    probe = _clone_context(best)
                    probe[name] = sign * mid
                    if try_candidate(probe, adapt=is_size or bool(scalar_eqs)) or (
                        not is_size and try_candidate(probe, adapt=True)
                    ):
                        hi_v = mid
                        improved = True
                    else:
                        lo_v = mid
            elif isinstance(val, Fraction):
                for q in _shrink_real_candidates(val):
                    if steps >= max_steps:
                        break
                    probe = _clone_context(best)
                    probe[name] = q
                    if try_candidate(probe, adapt=bool(scalar_eqs)):
                        improved = True
                        break
            elif isinstance(val, bool) and val:
                probe = _clone_context(best)
                probe[name] = False
                if try_candidate(probe, adapt=False):
                    improved = True
            elif isinstance(val, Table) and isinstance(base, FnType):
                if shrink_table_entries(val, [], name, base.codomain):
                    improved = True

        # Pass 2: coupled shift of integer variables toward 0 (handles lo < hi, a == b + 1)
        if not improved and steps < max_steps:
            int_vars = [
                (name, sort)
                for name, sort in ordered
                if isinstance(best[name], int) and not isinstance(best[name], bool)
            ]
            # Try shifting all non-size positive int variables down together
            pos_vars = [
                name
                for name, _ in int_vars
                if best[name] > 0 and name not in sizes
            ]
            if len(pos_vars) >= 2:
                max_delta = min(best[name] for name in pos_vars)
                lo_d = 0
                hi_d = max_delta
                # First try full shift by max_delta
                probe = _clone_context(best)
                for name in pos_vars:
                    probe[name] = best[name] - max_delta
                if try_candidate(probe, adapt=bool(scalar_eqs)):
                    improved = True
                else:
                    while lo_d + 1 < hi_d and steps < max_steps:
                        mid = (lo_d + hi_d + 1) // 2
                        probe = _clone_context(best)
                        for name in pos_vars:
                            probe[name] = best[name] - mid
                        if try_candidate(probe, adapt=bool(scalar_eqs)):
                            improved = True
                            break
                        hi_d = mid - 1
            # Try shrinking pairs of integer variables together by equal delta
            if not improved and 2 <= len(int_vars) <= 8:
                for i in range(len(int_vars)):
                    if improved or steps >= max_steps:
                        break
                    n1, s1 = int_vars[i]
                    v1 = best[n1]
                    for j in range(i + 1, len(int_vars)):
                        if improved or steps >= max_steps:
                            break
                        n2, s2 = int_vars[j]
                        v2 = best[n2]
                        if v1 > 0 and v2 > 0:
                            delta = min(v1, v2)
                            for d in (delta, max(1, delta // 2), 1):
                                probe = _clone_context(best)
                                probe[n1] = v1 - d
                                probe[n2] = v2 - d
                                need_adapt = (n1 in sizes) or (n2 in sizes) or bool(scalar_eqs)
                                if try_candidate(probe, adapt=need_adapt):
                                    improved = True
                                    break
                        elif v1 < 0 and v2 < 0:
                            delta = min(-v1, -v2)
                            for d in (delta, max(1, delta // 2), 1):
                                probe = _clone_context(best)
                                probe[n1] = v1 + d
                                probe[n2] = v2 + d
                                if try_candidate(probe, adapt=bool(scalar_eqs)):
                                    improved = True
                                    break

    return best, steps


def shrink_counterexample(
    claim_fn: Claim,
    witness: Mapping[str, Any],
    *,
    max_steps: int = 500,
) -> dict[str, Any]:
    """Delta-shrink ``witness`` toward zero/minimum array lengths while keeping it a counterexample.

    Raises :class:`TypeError` if ``claim_fn`` is not a :class:`~lanky.theory.Claim`,
    or :class:`ValueError` if ``witness`` does not satisfy the hypotheses and violate
    the claim's goal.
    """
    claim = _require_claim(claim_fn)
    variables = claim.variables
    hypotheses = [prop for _, prop in claim.hypotheses]
    goal = claim.goal
    ctx = _normalize_witness(variables, witness)
    rng = random.Random(0)
    verdict = _eval_candidate(variables, hypotheses, goal, ctx, rng)
    if verdict != "FAIL":
        raise ValueError(
            f"supplied witness is not a counterexample to {claim.__name__} "
            f"(evaluation status: {verdict})"
        )
    shrunk, _steps = _shrink_context(variables, hypotheses, goal, ctx, max_steps=max_steps)
    return _describe_witness(variables, shrunk)


# }}}


