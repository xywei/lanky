"""Bytecode compilation and per-term cached evaluation for IR terms."""

from __future__ import annotations

import builtins
from collections.abc import Callable, Iterable
from fractions import Fraction
from typing import Any

from lanky.ir.errors import (
    _EXACT,
    _OPEN,
    Polarity,
    Undecided,
    UnknownVariableError,
    _intervals,
    _prelude_types,
)
from lanky.ir.nodes import (
    Abs,
    Add,
    BitwiseXor,
    Call,
    Comparison,
    Elementary,
    Exists,
    Extremum,
    FloorDiv,
    Forall,
    HasSum,
    LeftShift,
    LogicalAnd,
    LogicalNot,
    LogicalOr,
    MixedPartial,
    OpaqueCall,
    Power,
    Product,
    Quotient,
    Remainder,
    RightShift,
    Subscript,
    Sum,
    Term,
    Var,
    _canonical_expr_type,
)
from lanky.ir.trace import elementary_value

_SEEN_SENTINEL = object()

_SUB_NODES = (
    Forall,
    Exists,
    Sum,
    LogicalAnd,
    LogicalOr,
    LogicalNot,
    MixedPartial,
    HasSum,
)


def _term_cache(expr: Term) -> dict[tuple[bool, int], Any] | None:
    try:
        cache = getattr(expr, "_eval_cache", None)
        if cache is None:
            cache = {}
            object.__setattr__(expr, "_eval_cache", cache)
        return cache
    except (AttributeError, TypeError):
        return None


def _eval_cached(
    expr: Any, context: dict[str, Any], sampler: Any, polarity: Polarity, exact: bool
) -> Any:
    """Evaluate via direct dispatch on first call and compiled bytecode on repeat calls."""
    from lanky.ir.eval import _eval_direct

    key = (exact, polarity.value)
    cache = _term_cache(expr) if isinstance(expr, Term) else None
    if cache is not None:
        entry = cache.get(key)
        if entry is not None and entry is not _SEEN_SENTINEL:
            return entry(context, sampler)
        if entry is None:
            cache[key] = _SEEN_SENTINEL
            return _eval_direct(expr, context, sampler, polarity, exact)
    fn = compile_eval(expr, exact=exact, polarity=polarity)
    return fn(context, sampler)


def _compile_logical(
    children: tuple[Any, ...], settles: bool, exact: bool, polarity: Polarity
) -> Callable[[dict[str, Any], Any], bool]:
    from lanky.ir.eval import truth_value

    compiled = tuple(
        (child, compile_eval(child, exact=exact, polarity=polarity)) for child in children
    )

    def _eval_logic(ctx: dict[str, Any], sampler: Any) -> bool:
        pending: Exception | None = None
        for node, fn in compiled:
            try:
                val = fn(ctx, sampler)
                if type(val) is not bool:
                    val = truth_value(val, node)
                if val == settles:
                    return settles
            except _OPEN as exc:
                if pending is None:
                    pending = exc
        if pending is not None:
            raise pending
        return not settles

    return _eval_logic


def _compile_sum(expr: Sum, exact: bool) -> Callable[[dict[str, Any], Any], Any]:
    from lanky.ir.eval import _POINT_COUNTER, _UNSET, LankyEvaluationMapper, truth_value

    fin_type = _prelude_types()[0]
    body_fn = compile_eval(expr.body, exact=exact, polarity=Polarity.MIXED)
    guard_node = expr.guard
    guard_fn = (
        None
        if guard_node is None
        else compile_eval(guard_node, exact=exact, polarity=Polarity.MIXED)
    )
    if all(type(domain) is fin_type for _var, domain in expr.binders):
        bound_fns = tuple(
            (var.name, compile_eval(domain.bound, exact=exact, polarity=Polarity.MIXED))
            for var, domain in expr.binders
        )
        if len(bound_fns) == 1 and guard_fn is None:
            v0, b0 = bound_fns[0]

            def _sum1(ctx: dict[str, Any], sampler: Any) -> Any:
                saved = ctx.get(v0, _UNSET)
                counter = _POINT_COUNTER.get()
                total: Any = 0
                try:
                    n0 = int(b0(ctx, sampler))
                    if counter is None:
                        for p0 in range(n0):
                            ctx[v0] = p0
                            total = total + body_fn(ctx, sampler)
                    else:
                        for p0 in range(n0):
                            counter()
                            ctx[v0] = p0
                            total = total + body_fn(ctx, sampler)
                finally:
                    if saved is _UNSET:
                        ctx.pop(v0, None)
                    else:
                        ctx[v0] = saved
                return total

            return _sum1

        last = len(bound_fns) - 1

        def _sum_fin(ctx: dict[str, Any], sampler: Any) -> Any:
            counter = _POINT_COUNTER.get()
            total: Any = 0

            def _loop(level: int) -> None:
                nonlocal total
                name, bfn = bound_fns[level]
                saved = ctx.get(name, _UNSET)
                try:
                    n = int(bfn(ctx, sampler))
                    for pt in range(n):
                        if counter is not None:
                            counter()
                        ctx[name] = pt
                        if level == last:
                            if guard_fn is not None:
                                g = guard_fn(ctx, sampler)
                                if type(g) is not bool:
                                    g = truth_value(g, guard_node)
                                if not g:
                                    continue
                            total = total + body_fn(ctx, sampler)
                        else:
                            _loop(level + 1)
                finally:
                    if saved is _UNSET:
                        ctx.pop(name, None)
                    else:
                        ctx[name] = saved

            _loop(0)
            return total

        return _sum_fin

    def _sum_general(ctx: dict[str, Any], sampler: Any) -> Any:
        mapper = LankyEvaluationMapper(ctx, sampler, Polarity.MIXED)
        mapper.exact = exact
        return mapper.map_lanky_sum(expr)

    return _sum_general


def _compile_quantifier(
    expr: Forall | Exists, exact: bool, polarity: Polarity
) -> Callable[[dict[str, Any], Any], bool]:
    from lanky.ir.eval import _POINT_COUNTER, _UNSET, LankyEvaluationMapper, truth_value

    fin_type = _prelude_types()[0]
    settles = isinstance(expr, Exists)
    antecedent = polarity if settles else polarity.flipped()
    body_node = expr.body
    guard_node = expr.guard
    body_fn = compile_eval(body_node, exact=exact, polarity=polarity)
    guard_fn = (
        None if guard_node is None else compile_eval(guard_node, exact=exact, polarity=antecedent)
    )
    if all(type(domain) is fin_type for _var, domain in expr.binders):
        bound_fns = tuple(
            (var.name, compile_eval(domain.bound, exact=exact, polarity=Polarity.MIXED))
            for var, domain in expr.binders
        )
        if not bound_fns:
            def _quant0(ctx: dict[str, Any], sampler: Any) -> bool:
                admitted: bool | Exception = True
                if guard_fn is not None:
                    try:
                        g = guard_fn(ctx, sampler)
                        if type(g) is not bool:
                            g = truth_value(g, guard_node)
                        if not g:
                            return not settles
                    except _OPEN as exc:
                        admitted = exc
                try:
                    b = body_fn(ctx, sampler)
                    if type(b) is not bool:
                        b = truth_value(b, body_node)
                except _OPEN:
                    raise
                if b != settles:
                    return not settles
                if admitted is True:
                    return settles
                raise admitted  # type: ignore[misc]

            return _quant0

        last = len(bound_fns) - 1

        def _quant_fin(ctx: dict[str, Any], sampler: Any) -> bool:
            counter = _POINT_COUNTER.get()
            pending: Exception | None = None

            def _loop(level: int) -> bool | None:
                nonlocal pending
                name, bfn = bound_fns[level]
                saved = ctx.get(name, _UNSET)
                try:
                    try:
                        n = int(bfn(ctx, sampler))
                    except _OPEN as exc:
                        if pending is None:
                            pending = exc
                        return None
                    for pt in range(n):
                        if counter is not None:
                            counter()
                        ctx[name] = pt
                        if level == last:
                            admitted: bool | Exception = True
                            if guard_fn is not None:
                                try:
                                    g = guard_fn(ctx, sampler)
                                    if type(g) is not bool:
                                        g = truth_value(g, guard_node)
                                    if not g:
                                        continue
                                except _OPEN as exc:
                                    admitted = exc
                            try:
                                b = body_fn(ctx, sampler)
                                if type(b) is not bool:
                                    b = truth_value(b, body_node)
                            except _OPEN as exc:
                                if pending is None:
                                    pending = exc
                                continue
                            if b != settles:
                                continue
                            if admitted is True:
                                return settles
                            if pending is None:
                                pending = admitted  # type: ignore[assignment]
                        else:
                            res = _loop(level + 1)
                            if res is not None:
                                return res
                finally:
                    if saved is _UNSET:
                        ctx.pop(name, None)
                    else:
                        ctx[name] = saved
                return None

            res = _loop(0)
            if res is not None:
                return res
            if pending is not None:
                raise pending
            return not settles

        return _quant_fin

    def _quant_general(ctx: dict[str, Any], sampler: Any) -> bool:
        mapper = LankyEvaluationMapper(ctx, sampler, polarity)
        mapper.exact = exact
        return mapper._quantify(expr)

    return _quant_general


def _compile_expr_body(
    expr: Any,
    *,
    exact: bool,
    polarity: Polarity,
    arg2: str,
    sub_compiler: Callable[[Any, Polarity], Callable[[dict[str, Any], Any], Any]],
    fallback_emit: Callable[[Any, Polarity, Callable[[Any, str], str]], str],
    arith_ops: dict[str, str] | None = None,
    extra_env: dict[str, Any] | None = None,
) -> Callable[[dict[str, Any], Any], Any]:
    """Compile an expression node to a flat ``(ctx, arg2) -> value`` Python callable."""
    from lanky.ir.eval import (
        _COMPARISONS,
        _exact_cmp,
        _exact_pow,
        _exact_quot,
        _ord_cmp,
        truth_value,
    )

    env: dict[str, Any] = {
        "_abs": builtins.abs,
        "_max": builtins.max,
        "_min": builtins.min,
        "_truth": truth_value,
        "_ord_cmp": _ord_cmp,
    }
    if exact:
        env["_quot"] = _exact_quot
        env["_pow"] = _exact_pow
        env["_ecmp"] = _exact_cmp
        env["_elem"] = _intervals().elementary
    else:
        env["_elem"] = elementary_value
    if extra_env:
        env.update(extra_env)
    ops = arith_ops or {}
    var_names: set[str] = set()
    counter = [0]

    def bind(val: Any, prefix: str = "_c") -> str:
        idx = counter[0]
        counter[0] = idx + 1
        name = f"{prefix}{idx}"
        env[name] = val
        return name

    def emit(node: Any, pol: Polarity) -> str:
        nc = _canonical_expr_type(node)
        if nc is int:
            return repr(node) if -10**9 < node < 10**9 else bind(node)
        if nc is bool:
            return "True" if node else "False"
        if nc is Var:
            var_names.add(node.name)
            return f"ctx[{node.name!r}]"
        if nc is Fraction:
            return bind(node)
        if nc is float or nc is complex:
            return bind(_intervals().exact(node) if exact else node)
        if nc is Add:
            if not node.children:
                return "0"
            return "(" + " + ".join(emit(c, Polarity.MIXED) for c in node.children) + ")"
        if nc is Product:
            if not node.children:
                return "1"
            return "(" + " * ".join(emit(c, Polarity.MIXED) for c in node.children) + ")"
        if nc is FloorDiv:
            a, b = emit(node.numerator, Polarity.MIXED), emit(node.denominator, Polarity.MIXED)
            return f"{ops['fdiv']}({a}, {b})" if "fdiv" in ops else f"({a} // {b})"
        if nc is Remainder:
            a, b = emit(node.numerator, Polarity.MIXED), emit(node.denominator, Polarity.MIXED)
            return f"{ops['mod']}({a}, {b})" if "mod" in ops else f"({a} % {b})"
        if nc is Quotient:
            a, b = emit(node.numerator, Polarity.MIXED), emit(node.denominator, Polarity.MIXED)
            if "tdiv" in ops:
                return f"{ops['tdiv']}({a}, {b})"
            return f"_quot({a}, {b})" if exact else f"({a} / {b})"
        if nc is Power:
            a, b = emit(node.base, Polarity.MIXED), emit(node.exponent, Polarity.MIXED)
            if "pow" in ops:
                return f"{ops['pow']}({a}, {b})"
            return f"_pow({a}, {b})" if exact else f"({a} ** {b})"
        if nc is LeftShift:
            a, b = emit(node.shiftee, Polarity.MIXED), emit(node.shift, Polarity.MIXED)
            return f"{ops['lsh']}({a}, {b})" if "lsh" in ops else f"({a} << {b})"
        if nc is RightShift:
            return f"({emit(node.shiftee, Polarity.MIXED)} >> {emit(node.shift, Polarity.MIXED)})"
        if nc is BitwiseXor:
            return "(" + " ^ ".join(emit(c, Polarity.MIXED) for c in node.children) + ")"
        if nc is Subscript:
            return f"{emit(node.aggregate, Polarity.MIXED)}[{emit(node.index, Polarity.MIXED)}]"
        if nc is Call:
            args = ", ".join(emit(p, Polarity.MIXED) for p in node.parameters)
            return f"{emit(node.function, Polarity.MIXED)}({args})"
        if nc is Comparison:
            left = emit(node.left, Polarity.MIXED)
            right = emit(node.right, Polarity.MIXED)
            op_str = node.operator
            op_fn = _COMPARISONS[op_str]
            if exact:
                op_n, node_n, pol_n = bind(op_fn, "_op"), bind(node, "_n"), bind(pol, "_p")
                return f"_ecmp({op_n}, {op_str!r}, {node_n}, {pol_n}, {left}, {right})"
            if op_str in ("==", "!="):
                return f"({left} {op_str} {right})"
            return f"_ord_cmp({bind(op_fn, '_op')}, {left}, {right})"
        if nc is Abs:
            return f"_abs({emit(node.operand, Polarity.MIXED)})"
        if nc is Elementary:
            return f"_elem({node.function!r}, {emit(node.argument, Polarity.MIXED)})"
        if nc is Extremum:
            args = ", ".join(emit(a, Polarity.MIXED) for a in node.arguments)
            return f"_{node.function}([{args}])"
        if nc is OpaqueCall:
            args = ", ".join(emit(a, Polarity.MIXED) for a in node.arguments)
            tup = f"({args},)" if len(node.arguments) == 1 else f"({args})"
            return f"{bind(node.symbol, '_s')}.value({tup}, exact={exact!r})"
        if nc is tuple:
            items = ", ".join(emit(item, Polarity.MIXED) for item in node)
            return f"({items},)" if len(node) == 1 else f"({items})"
        if nc in _SUB_NODES:
            return f"{bind(sub_compiler(node, pol), '_f')}(ctx, {arg2})"
        if not isinstance(node, Term):
            return bind(_intervals().exact(node) if exact else node)
        return fallback_emit(node, pol, bind)

    raw = eval(f"lambda ctx, {arg2}: {emit(expr, polarity)}", env)  # noqa: S307
    if not var_names:
        return raw
    raw_code = raw.__code__

    def fn(ctx: dict[str, Any], arg: Any) -> Any:
        try:
            return raw(ctx, arg)
        except KeyError as exc:
            tb = exc.__traceback__
            while tb is not None and tb.tb_next is not None:
                tb = tb.tb_next
            if (
                tb is not None
                and tb.tb_frame.f_code is raw_code
                and exc.args
                and type(exc.args[0]) is str
                and exc.args[0] in var_names
                and exc.args[0] not in ctx
            ):
                raise UnknownVariableError(exc.args[0]) from None
            raise

    return fn


def compile_eval(
    expr: Any, *, exact: bool = False, polarity: Polarity = Polarity.POSITIVE
) -> Callable[[dict[str, Any], Any], Any]:
    """Compile ``expr`` into a fast ``(context, sampler) -> value`` callable."""
    from lanky.ir.eval import LankyEvaluationMapper, truth_value

    if not isinstance(expr, Term):
        val = _intervals().exact(expr) if exact else expr
        return lambda _ctx, _s, _v=val: _v

    key = (exact, polarity.value)
    cache = _term_cache(expr)
    if cache is not None:
        cached = cache.get(key)
        if cached is not None and cached is not _SEEN_SENTINEL:
            return cached

    cls = _canonical_expr_type(expr)
    if cls is LogicalAnd:
        fn = _compile_logical(expr.children, False, exact, polarity)
    elif cls is LogicalOr:
        fn = _compile_logical(expr.children, True, exact, polarity)
    elif cls is LogicalNot:
        child = expr.child
        child_fn = compile_eval(child, exact=exact, polarity=polarity.flipped())

        def fn(ctx: dict[str, Any], sampler: Any) -> bool:
            v = child_fn(ctx, sampler)
            return not (v if type(v) is bool else truth_value(v, child))
    elif cls is Sum:
        fn = _compile_sum(expr, exact)
    elif cls is Forall or cls is Exists:
        fn = _compile_quantifier(expr, exact, polarity)
    elif cls is MixedPartial:
        def fn(_ctx: dict[str, Any], _sampler: Any) -> Any:
            raise Undecided("mixed derivatives require a derivative certificate")
    elif cls is HasSum:
        def fn(_ctx: dict[str, Any], _sampler: Any) -> Any:
            raise Undecided("a finite sample cannot determine convergence of a series")
    else:
        def _fb_emit(node: Any, pol: Polarity, bind: Callable[[Any, str], str]) -> str:
            def _fallback(
                ctx: dict[str, Any], sampler: Any, _e: Any = node, _p: Polarity = pol
            ) -> Any:
                mapper = LankyEvaluationMapper(ctx, sampler, _p)
                mapper.exact = exact
                return mapper._dispatch(_e)

            return f"{bind(_fallback, '_fb')}(ctx, sampler)"

        fn = _compile_expr_body(
            expr,
            exact=exact,
            polarity=polarity,
            arg2="sampler",
            sub_compiler=lambda n, p: compile_eval(n, exact=exact, polarity=p),
            fallback_emit=_fb_emit,
        )

    if cache is not None:
        cache[key] = fn
    return fn


def evaluate(
    expr: Any,
    context: dict[str, Any] | None = None,
    sampler: Callable[[Any], Iterable[Any]] | None = None,
    polarity: Polarity = Polarity.POSITIVE,
) -> Any:
    """Evaluate ``expr`` at ``context`` (with ``sampler`` for unbounded sorts and ``polarity``)."""
    exact = _EXACT.get()
    if not isinstance(expr, Term):
        return _intervals().exact(expr) if exact else expr
    ctx = {} if context is None else (context if type(context) is dict else dict(context))
    return _eval_cached(expr, ctx, sampler, polarity, exact)
