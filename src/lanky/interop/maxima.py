"""Strictly-lazy bidirectional bridge and optional CAS oracle for Maxima.

Translates between native :mod:`lanky.ir` terms and Maxima algebraic syntax
(:func:`to_maxima`, :func:`from_maxima`), and provides an optional subprocess
cross-check helper (:func:`maxima_simplify_zero`, :func:`check_identity_maxima`,
:class:`MaximaOracle`) emitting ``evidence_tier="cas-checked"`` certificates.
No third-party dependencies are required and no subprocess is spawned on import.
"""

from __future__ import annotations

import hashlib
import math
import numbers
import re
import shutil
import subprocess
from collections.abc import Callable
from fractions import Fraction
from typing import TYPE_CHECKING, Any

from lanky.ir import nodes as _n
from lanky.ir.errors import as_term

if TYPE_CHECKING:
    from lanky.proof_ir.types import Certificate, Obligation

__all__ = [
    "DEFAULT_TIMEOUT", "MaximaOracle", "MaximaParseError", "MaximaUnavailableError",
    "Untranslatable", "check_identity_maxima", "from_maxima", "is_available",
    "maxima_simplify_zero", "maxima_version", "to_maxima",
]

DEFAULT_TIMEOUT: float = 10.0
_FORMAL_ONLY = (_n.Forall, _n.Exists, _n.HasSum, _n.MixedPartial, _n.Sum)
_ELEM_TO_MAXIMA = {
    "exp": "exp", "log": "log", "sqrt": "sqrt", "real": "realpart",
    "imag": "imagpart", "conj": "conjugate", "sin": "sin", "cos": "cos", "tan": "tan",
}
_MAXIMA_TO_ELEM = {
    "exp": "exp", "log": "log", "sqrt": "sqrt",
    "realpart": "real", "imagpart": "imag", "conjugate": "conj",
}
_CMP_TO_MAXIMA = {"==": "=", "!=": "#", "<": "<", "<=": "<=", ">": ">", ">=": ">="}
_MAXIMA_TO_CMP = {v: k for k, v in _CMP_TO_MAXIMA.items()}
_KEYWORDS = {"and": "AND", "or": "OR", "not": "NOT", "true": "TRUE", "false": "FALSE"}
_PREC_OR, _PREC_AND, _PREC_NOT, _PREC_CMP = 1, 2, 3, 4
_PREC_ADD, _PREC_MUL, _PREC_UNARY, _PREC_POW, _PREC_ATOM = 5, 6, 7, 8, 9
_OUTPUT_LABEL_RE = re.compile(r"^\(%o\d+\)\s*")
_TOKEN_RE = re.compile(
    r"(?P<WS>\s+)|(?P<FLOAT>(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+)"
    r"|(?P<INT>\d+)|(?P<IDENT>[%A-Za-z_][A-Za-z0-9_]*)"
    r"|(?P<OP>\*\*|<=|>=|[+\-*/^=#<>()\[\],;$])"
)
_MISSING_BIN_MSG = (
    "maxima binary was not found on PATH; install Maxima for lanky.interop.maxima checks"
)


class Untranslatable(ValueError):
    """Raised when a lanky term or Maxima expression has no supported translation."""


class MaximaParseError(Untranslatable):
    """Raised when :func:`from_maxima` cannot parse a Maxima expression string."""


class MaximaUnavailableError(RuntimeError):
    """Raised when a Maxima subprocess check is requested without ``maxima`` on ``PATH``."""


def _is_bool(val: Any) -> bool:
    c = type(val)
    return isinstance(val, bool) or (c.__module__ == "numpy" and c.__name__ in ("bool", "bool_"))


def _is_neg_real(val: Any) -> bool:
    return (
        isinstance(val, (int, float, Fraction, numbers.Real))
        and not _is_bool(val)
        and (not isinstance(val, float) or math.isfinite(val))
        and val < 0
    )


def _is_negation(node: Any) -> bool:
    if type(node) is not _n.Product or len(node.children) != 2:
        return False
    first = node.children[0]
    return (type(first) is int and first == -1) or (
        isinstance(first, numbers.Integral) and not _is_bool(first) and int(first) == -1
    )


def _library_definition(name: str) -> Any | None:
    from lanky.definitions import named

    return named(name)


def _wrap(text: str, prec: int, outer: int) -> str:
    return f"({text})" if prec < outer else text


# {{{ Term -> Maxima translation


def _emit_complex(val: complex, outer: int) -> str:
    re_p, im_p = val.real, val.imag
    if not (math.isfinite(re_p) and math.isfinite(im_p)):
        raise Untranslatable(f"cannot translate non-finite complex {val!r} to Maxima")
    if im_p == 0:
        return _wrap(repr(re_p), _PREC_UNARY, outer) if re_p < 0 else repr(re_p)
    fmt = lambda x: str(int(x)) if x.is_integer() else repr(x)  # noqa: E731
    imag = lambda m: "%i" if m == 1.0 else f"{fmt(m)}*%i"  # noqa: E731
    if re_p == 0:
        if im_p < 0:
            return _wrap(f"-{imag(-im_p)}", _PREC_UNARY, outer)
        return _wrap(imag(im_p), _PREC_ATOM if im_p == 1.0 else _PREC_MUL, outer)
    return _wrap(f"{fmt(re_p)}{' + ' if im_p > 0 else ' - '}{imag(abs(im_p))}", _PREC_ADD, outer)


def _emit_scalar(term: Any, outer: int) -> str | None:
    if _is_bool(term):
        return "true" if bool(term) else "false"
    if type(term) is int or isinstance(term, numbers.Integral):
        iv = int(term)
        return _wrap(str(iv), _PREC_UNARY, outer) if iv < 0 else str(iv)
    if isinstance(term, (Fraction, numbers.Rational)):
        num, den = int(term.numerator), int(term.denominator)
        if den == 1:
            return _wrap(str(num), _PREC_UNARY, outer) if num < 0 else str(num)
        return _wrap(f"{num}/{den}", _PREC_MUL, outer)
    if type(term) is float or isinstance(term, numbers.Real):
        fv = float(term)
        if not math.isfinite(fv):
            raise Untranslatable(f"cannot translate non-finite float {fv!r} to Maxima")
        return _wrap(repr(fv), _PREC_UNARY, outer) if fv < 0 else repr(fv)
    return _emit_complex(complex(term), outer) if isinstance(term, numbers.Complex) else None


def to_maxima(term: Any, *, on_unknown: Callable[[Any], str] | None = None) -> str:
    """Translate a native :mod:`lanky.ir` term (or scalar) to exact Maxima syntax."""

    def _unknown(node: Any) -> str:
        if on_unknown is not None:
            res = on_unknown(node)
            if not isinstance(res, str):
                raise TypeError(f"on_unknown must return str, got {type(res).__name__}")
            return res
        kind = "formal-only lanky node " if isinstance(node, _FORMAL_ONLY) else ""
        raise Untranslatable(
            f"cannot translate {kind}{type(node).__name__} ({node!r}) to Maxima; "
            "pass on_unknown= to handle it"
        )

    def _is_frac(node: Any) -> bool:
        return (
            isinstance(node, (Fraction, numbers.Rational))
            and not _is_bool(node) and int(node.denominator) != 1
        )

    def _neg_op(inner: Any) -> str:
        wrap = isinstance(inner, (_n.Add, _n.Product, _n.Quotient)) or _is_neg_real(inner)
        return f"({_emit(inner, 0)})" if wrap else _emit(inner, _PREC_UNARY)

    def _q_side(node: Any) -> str:
        wrap = (
            isinstance(node, (_n.Add, _n.Product, _n.Quotient))
            or _is_negation(node) or _is_frac(node) or _is_neg_real(node)
        )
        return f"({_emit(node, 0)})" if wrap else _emit(node, _PREC_MUL + 1)

    def _emit(node: Any, outer: int) -> str:
        if isinstance(node, str):
            return _unknown(node)
        node = as_term(node)
        try:
            scalar = _emit_scalar(node, outer)
        except Untranslatable:
            if on_unknown is not None:
                return _unknown(node)
            raise
        if scalar is not None:
            return scalar
        if isinstance(node, _n.Var):
            return node.name
        if isinstance(node, _n.Add):
            if not node.children:
                return "0"
            if len(node.children) == 1:
                return _emit(node.children[0], outer)
            parts = [_emit(node.children[0], _PREC_ADD)]
            for c in node.children[1:]:
                if _is_negation(c):
                    parts.append(f" - {_neg_op(c.children[1])}")
                elif _is_neg_real(c):
                    parts.append(f" - {_emit(-c, _PREC_MUL)}")
                else:
                    parts.append(f" + {_emit(c, _PREC_ADD)}")
            return _wrap("".join(parts), _PREC_ADD, outer)
        if isinstance(node, _n.Product):
            if not node.children:
                return "1"
            if len(node.children) == 1:
                return _emit(node.children[0], outer)
            if _is_negation(node):
                return _wrap(f"-{_neg_op(node.children[1])}", _PREC_UNARY, outer)
            rendered = [
                f"({_emit(c, 0)})"
                if isinstance(c, _n.Quotient) or _is_frac(c)
                or _is_negation(c) or (idx > 0 and _is_neg_real(c))
                else _emit(c, _PREC_MUL)
                for idx, c in enumerate(node.children)
            ]
            return _wrap("*".join(rendered), _PREC_MUL, outer)
        if isinstance(node, _n.Quotient):
            return _wrap(f"{_q_side(node.numerator)}/{_q_side(node.denominator)}", _PREC_MUL, outer)
        if isinstance(node, _n.Power):
            base_s, exp = _emit(node.base, _PREC_POW + 1), node.exponent
            neg_exp = _is_neg_real(exp) or _is_negation(exp)
            exp_s = f"({_emit(exp, 0)})" if neg_exp else _emit(exp, _PREC_POW)
            return _wrap(f"{base_s}^{exp_s}", _PREC_POW, outer)
        if isinstance(node, _n.Abs):
            return f"abs({_emit(node.operand, 0)})"
        if isinstance(node, _n.Elementary) and node.function in _ELEM_TO_MAXIMA:
            return f"{_ELEM_TO_MAXIMA[node.function]}({_emit(node.argument, 0)})"
        if isinstance(node, _n.Extremum):
            return f"{node.function}({', '.join(_emit(a, 0) for a in node.arguments)})"
        if isinstance(node, _n.OpaqueCall):
            if node.symbol.name == "pi" and not node.arguments:
                return "%pi"
            return f"{node.symbol.name}({', '.join(_emit(a, 0) for a in node.arguments)})"
        if isinstance(node, _n.Call) and isinstance(node.function, _n.Var):
            return f"{node.function.name}({', '.join(_emit(p, 0) for p in node.parameters)})"
        if isinstance(node, _n.Subscript):
            agg, idx = _emit(node.aggregate, _PREC_ATOM), node.index
            idx_s = ", ".join(_emit(i, 0) for i in idx) if isinstance(idx, tuple) else _emit(idx, 0)
            return f"{agg}[{idx_s}]"
        if isinstance(node, _n.Comparison) and node.operator in _CMP_TO_MAXIMA:
            lhs, rhs = _emit(node.left, _PREC_CMP + 1), _emit(node.right, _PREC_CMP + 1)
            return _wrap(f"{lhs} {_CMP_TO_MAXIMA[node.operator]} {rhs}", _PREC_CMP, outer)
        if isinstance(node, _n.LogicalAnd):
            body = " and ".join(_emit(c, _PREC_AND) for c in node.children)
            return _wrap(body, _PREC_AND, outer) if node.children else "true"
        if isinstance(node, _n.LogicalOr):
            body = " or ".join(_emit(c, _PREC_OR) for c in node.children)
            return _wrap(body, _PREC_OR, outer) if node.children else "false"
        if isinstance(node, _n.LogicalNot):
            return _wrap(f"not {_emit(node.child, _PREC_NOT)}", _PREC_NOT, outer)
        return _unknown(node)

    return _emit(term, 0)


# }}}


# {{{ Maxima -> Term recursive-descent parser


def _tokenize(text: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    pos, end = 0, len(text)
    while pos < end:
        if (match := _TOKEN_RE.match(text, pos)) is None:
            raise MaximaParseError(f"unexpected character {text[pos]!r} at pos {pos} in {text!r}")
        kind = match.lastgroup
        assert kind is not None
        lexeme, pos = match.group(kind), match.end()
        if kind != "WS":
            tok = (
                _KEYWORDS.get(lexeme, "IDENT") if kind == "IDENT"
                else ("POW" if lexeme in ("^", "**") else lexeme) if kind == "OP"
                else kind
            )
            tokens.append((tok, lexeme))
    tokens.append(("EOF", ""))
    return tokens


def _negate_value(val: Any) -> Any:
    if isinstance(val, _n.Term):
        return _n.Product((-1, val))
    if isinstance(val, bool):
        raise MaximaParseError("cannot apply unary minus to boolean literal")
    return -val


class _MaximaParser:
    def __init__(self, tokens: list[tuple[str, str]], *, recognize_builtins: bool) -> None:
        self._tokens, self._pos, self._recognize_builtins = tokens, 0, recognize_builtins

    def _peek(self) -> tuple[str, str]:
        return self._tokens[self._pos]

    def _consume(self, expected: str | None = None) -> tuple[str, str]:
        tok = self._tokens[self._pos]
        if expected is not None and tok[0] != expected:
            raise MaximaParseError(f"expected {expected!r}, got {tok[1]!r} ({tok[0]})")
        self._pos += 1
        return tok

    def _parse_seq(self, close: str) -> list[Any]:
        items: list[Any] = []
        if self._peek()[0] != close:
            items.append(self._parse_or())
            while self._peek()[0] == ",":
                self._consume(",")
                items.append(self._parse_or())
        self._consume(close)
        return items

    def parse(self) -> Any:
        if self._peek()[0] == "EOF":
            raise MaximaParseError("cannot parse empty Maxima expression")
        expr = self._parse_or()
        if self._peek()[0] in (";", "$"):
            self._consume()
        if self._peek()[0] != "EOF":
            raise MaximaParseError(f"unexpected trailing token {self._peek()[1]!r}")
        return expr

    def _parse_bool(self, tok: str, sub: Callable[[], Any], cls: type) -> Any:
        items = [sub()]
        while self._peek()[0] == tok:
            self._consume(tok)
            items.append(sub())
        return items[0] if len(items) == 1 else cls(tuple(items))

    def _parse_or(self) -> Any:
        return self._parse_bool(
            "OR",
            lambda: self._parse_bool("AND", self._parse_not, _n.LogicalAnd),
            _n.LogicalOr,
        )

    def _parse_not(self) -> Any:
        if self._peek()[0] == "NOT":
            self._consume("NOT")
            return _n.LogicalNot(self._parse_not())
        left = self._parse_add()
        if (tok_kind := self._peek()[0]) in _MAXIMA_TO_CMP:
            self._consume()
            right = self._parse_add()
            if self._peek()[0] in _MAXIMA_TO_CMP:
                raise MaximaParseError("chained comparisons are not supported in Maxima parser")
            return _n.Comparison(left, _MAXIMA_TO_CMP[tok_kind], right)
        return left

    def _parse_add(self) -> Any:
        parts = [self._parse_mul()]
        while self._peek()[0] in ("+", "-"):
            op, rhs = self._consume()[0], self._parse_mul()
            parts.append(rhs if op == "+" else _negate_value(rhs))
        flat = [c for p in parts for c in (p.children if type(p) is _n.Add else (p,))]
        return flat[0] if len(flat) == 1 else _n.Add(tuple(flat))

    def _parse_mul(self) -> Any:
        left = self._parse_unary()
        while self._peek()[0] in ("*", "/"):
            op, rhs = self._consume()[0], self._parse_unary()
            if op == "*":
                lp = left.children if type(left) is _n.Product and not _is_negation(left) else (
                    left,
                )
                rp = rhs.children if type(rhs) is _n.Product and not _is_negation(rhs) else (rhs,)
                left = _n.Product((*lp, *rp))
            elif type(left) is int and type(rhs) is int and rhs != 0:
                left = Fraction(left, rhs)
            else:
                left = _n.Quotient(left, rhs)
        return left

    def _parse_unary(self) -> Any:
        if (kind := self._peek()[0]) in ("-", "+"):
            self._consume()
            sub = self._parse_unary()
            return _negate_value(sub) if kind == "-" else sub
        node = self._parse_atom()
        while self._peek()[0] == "[":
            self._consume("[")
            indices = self._parse_seq("]")
            if not indices:
                raise MaximaParseError("empty subscript in Maxima expression")
            node = _n.Subscript(node, indices[0] if len(indices) == 1 else tuple(indices))
        if self._peek()[0] == "POW":
            self._consume("POW")
            return _n.Power(node, self._parse_unary())
        return node

    def _parse_atom(self) -> Any:
        kind, lexeme = self._peek()
        if kind in ("INT", "FLOAT", "TRUE", "FALSE"):
            self._consume()
            return (
                int(lexeme) if kind == "INT" else float(lexeme) if kind == "FLOAT"
                else kind == "TRUE"
            )
        if kind == "(":
            self._consume("(")
            inner = self._parse_or()
            self._consume(")")
            return inner
        if kind == "IDENT":
            self._consume("IDENT")
            if self._peek()[0] == "(":
                return self._parse_call(lexeme)
            if self._recognize_builtins:
                if lexeme == "%pi" and (pi_def := _library_definition("pi")) is not None:
                    return _n.OpaqueCall(pi_def, ())
                if lexeme == "%e":
                    return _n.Elementary("exp", 1)
                if lexeme == "%i":
                    return 1j
            return _n.Var(lexeme)
        raise MaximaParseError(f"unexpected token {lexeme!r} ({kind}) in Maxima expression")

    def _parse_call(self, fn_name: str) -> Any:
        self._consume("(")
        args = tuple(self._parse_seq(")"))
        if self._recognize_builtins:
            if fn_name == "abs" and len(args) == 1:
                return _n.Abs(args[0])
            if fn_name in _MAXIMA_TO_ELEM and len(args) == 1:
                return _n.Elementary(_MAXIMA_TO_ELEM[fn_name], args[0])
            if fn_name in ("min", "max") and len(args) >= 2:
                return _n.Extremum(fn_name, args)
            defn = _library_definition(fn_name)
            if defn is not None and len(args) == len(defn.parameters):
                return _n.OpaqueCall(defn, args)
        return _n.Call(_n.Var(fn_name), args)


def from_maxima(expr: str, *, recognize_builtins: bool = True) -> Any:
    """Parse a Maxima algebraic/boolean expression string into native :mod:`lanky.ir` terms."""
    if not isinstance(expr, str):
        raise TypeError(f"from_maxima expects str, got {type(expr).__name__}")
    return _MaximaParser(_tokenize(expr), recognize_builtins=recognize_builtins).parse()


# }}}


# {{{ Lazy Maxima discovery & subprocess cross-check helpers


def is_available() -> bool:
    """Return whether the optional external ``maxima`` CLI binary is on ``PATH``."""
    return shutil.which("maxima") is not None


def maxima_version(*, timeout: float = 5.0) -> str | None:
    """Return the installed Maxima version string, or ``None`` if unavailable."""
    exe = shutil.which("maxima")
    if exe is None:
        return None
    try:
        proc = subprocess.run(
            [exe, "--version"], stdin=subprocess.DEVNULL, capture_output=True,
            text=True, timeout=timeout, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return (
        next((line.strip() for line in proc.stdout.splitlines() if line.strip()), None)
        if proc.returncode == 0 else None
    )


def _extract_maxima_result(stdout: str, *, echoed_expr: str = "") -> str:
    echoed = re.sub(r"\s+", "", echoed_expr).rstrip(";$")
    lines = [
        line for raw in stdout.splitlines()
        if (line := _OUTPUT_LABEL_RE.sub("", raw.strip()).strip())
        and not line.startswith("display2d:")
        and not (echoed and re.sub(r"\s+", "", line).rstrip(";$") == echoed)
    ]
    return lines[-1].rstrip(";$").strip() if lines else ""


def _run_maxima_batch(batch_expr: str, *, timeout: float) -> tuple[int, str, str]:
    bad_t = not isinstance(timeout, (int, float)) or isinstance(timeout, bool)
    if bad_t or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError(f"timeout must be a positive finite number, got {timeout!r}")
    if (exe := shutil.which("maxima")) is None:
        raise MaximaUnavailableError(_MISSING_BIN_MSG)
    cmd = [exe, "--very-quiet", f"--batch-string=display2d:false$ {batch_expr}"]
    try:
        proc = subprocess.run(
            cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True,
            timeout=float(timeout), check=False,
        )
    except FileNotFoundError as exc:
        raise MaximaUnavailableError(_MISSING_BIN_MSG) from exc
    return proc.returncode, proc.stdout, proc.stderr


def _declined_cert(obligation_id: str, reason: str, **extra: Any) -> Certificate:
    from lanky.proof_ir.types import Certificate

    return Certificate(
        obligation_id=obligation_id, status="declined", evidence_tier=None,
        backend="maxima", metadata={"reason": reason, **extra},
    )


def maxima_simplify_zero(expr: Any, *, timeout: float = DEFAULT_TIMEOUT) -> tuple[bool, str]:
    """Check whether Maxima simplifies ``expr`` to exact ``0`` via ``ratsimp(radcan(...))``."""
    batch_expr = f"ratsimp(radcan({expr if isinstance(expr, str) else to_maxima(expr)}));"
    rc, stdout, _ = _run_maxima_batch(batch_expr, timeout=timeout)
    simplified = _extract_maxima_result(stdout, echoed_expr=batch_expr)
    return (rc == 0 and simplified == "0"), simplified


def check_identity_maxima(
    lhs: Any, rhs: Any, *, obligation_id: str | None = None, timeout: float = DEFAULT_TIMEOUT,
) -> Certificate:
    """Cross-check ``lhs == rhs`` in Maxima and return a :class:`~lanky.proof_ir.Certificate`."""
    from lanky.proof_ir.types import Certificate, Discharge, EvidenceTier, ExternalOracle

    lhs_m, rhs_m = to_maxima(lhs), to_maxima(rhs)
    ob_id = obligation_id or (
        "maxima:" + hashlib.sha256(f"{lhs_m}=={rhs_m}".encode()).hexdigest()[:16]
    )
    batch_expr = f"ratsimp(radcan(({lhs_m}) - ({rhs_m})));"
    meta_base = {"lhs_maxima": lhs_m, "rhs_maxima": rhs_m, "timeout": float(timeout)}
    try:
        rc, stdout, stderr = _run_maxima_batch(batch_expr, timeout=timeout)
    except subprocess.TimeoutExpired:
        return _declined_cert(
            ob_id,
            f"maxima timed out (machine-dependent) after {timeout:g} s",
            timed_out=True,
            **meta_base,
        )
    simplified = _extract_maxima_result(stdout, echoed_expr=batch_expr)
    if rc == 0 and simplified == "0":
        tactic = "ratsimp(radcan((lhs) - (rhs)))"
        oracle = ExternalOracle(
            backend="maxima", tactic=tactic, witness="0", detail=f"({lhs_m}) - ({rhs_m}) -> 0",
        )
        return Certificate(
            obligation_id=ob_id, status="checked", evidence_tier=EvidenceTier.CAS_CHECKED.value,
            proof=Discharge(oracle, goal=_n.Comparison(as_term(lhs), "==", as_term(rhs))),
            backend="maxima",
            metadata={**meta_base, "maxima_output": simplified, "tactic": tactic},
        )
    detail = stderr.strip().splitlines()[0] if stderr.strip() else f"exit code {rc}"
    reason = (
        f"maxima failed ({detail})" if rc != 0
        else f"maxima simplified difference to {simplified!r}, not '0'"
    )
    return _declined_cert(ob_id, reason, maxima_output=simplified, returncode=rc, **meta_base)


class MaximaOracle:
    """Optional heuristic CAS oracle delegating identity cross-checks to Maxima."""

    name = "maxima"

    def __init__(self, timeout: float = DEFAULT_TIMEOUT) -> None:
        self.timeout = timeout

    def trust_class(self) -> str:
        return "heuristic"

    def is_available(self) -> bool:
        return is_available()

    def availability(self) -> tuple[bool, str]:
        return (True, maxima_version() or "maxima") if is_available() else (
            False, "maxima binary not found on PATH",
        )

    def check_identity(
        self, lhs: Any, rhs: Any, *, obligation_id: str | None = None,
    ) -> Certificate:
        return check_identity_maxima(lhs, rhs, obligation_id=obligation_id, timeout=self.timeout)

    def prove_obligation(self, obligation: Obligation) -> Certificate:
        goal = obligation.goal
        while isinstance(goal, _n.Forall) and goal.guard is None:
            goal = goal.body
        if not isinstance(goal, _n.Comparison) or goal.operator != "==":
            return _declined_cert(obligation.id, "MaximaOracle only checks equality obligations")
        try:
            return self.check_identity(goal.left, goal.right, obligation_id=obligation.id)
        except (Untranslatable, MaximaUnavailableError) as exc:
            return _declined_cert(obligation.id, str(exc))


# }}}
