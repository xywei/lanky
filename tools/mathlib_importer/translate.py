"""Turn one Mathlib theorem, as ``extract.lean`` wrote it, into a Lanky claim in Python.

``translate`` returns the claim's source, or every reason why the language cannot say it.
Nothing here is trusted: Lean proves the claim from the theorem afterwards, or refuses.
"""

from __future__ import annotations

import keyword
import re
from dataclasses import dataclass, field
from fractions import Fraction

#: Mathlib's name of a function Lanky has, and Lanky's.
TODAY = {"Real.exp": "exp", "Real.log": "log", "Real.sqrt": "sqrt"}
TODAY |= {"Complex.exp": "exp", "Complex.log": "log"}
TODAY |= {"Complex.re": "real", "Complex.im": "imag"}
TODAY |= {"abs": "abs", "Norm.norm": "abs", "Max.max": "max", "Min.min": "min"}
#: What the experiment on definitions adds.
ADDED = {"Real.sin": "sin", "Real.cos": "cos", "Real.pi": "pi"}
ADDED |= {"Complex.sin": "sin", "Complex.cos": "cos"}

SORTS = {"Real": "Real", "Nat": "Nat", "Int": "Int", "Complex": "Complex"}
SORTS |= {"Nat->Real": "Fn[Nat, Real]", "Nat->Complex": "Fn[Nat, Complex]"}
SORTS |= {"Int->Real": "Fn[Int, Real]"}
CASTS = {"Nat.cast", "Int.cast", "Rat.cast", "Complex.ofReal", "id"}
RELATIONS = {"Eq": "==", "Ne": "!=", "LT.lt": "<", "LE.le": "<=", "GT.gt": ">", "GE.ge": ">="}
BINARY = {
    "HAdd.hAdd": ("+", 4),
    "HSub.hSub": ("-", 4),
    "HMul.hMul": ("*", 5),
    "HDiv.hDiv": ("/", 5),
}
INTERVALS = {
    "Set.Icc": (">=", "<="),
    "Set.Ioo": (">", "<"),
    "Set.Ico": (">=", "<"),
    "Set.Ioc": (">", "<="),
    "Set.Ici": (">=", None),
    "Set.Ioi": (">", None),
    "Set.Iic": (None, "<="),
    "Set.Iio": (None, "<"),
}

#: Parts of a larger gap that are no gap of their own: a sort, or a default.
QUIET = {"Real", "Nat", "Int", "Complex", "Type", "SummationFilter.unconditional"}

#: What is missing, in plain words, by the Mathlib names that need it. The first match counts.
MISSING = [
    (r"^(HasDeriv|HasStrictDeriv|deriv|derivWithin|iteratedDeriv|HasFDeriv|HasStrictFDeriv|fderiv"
     r"|HasGradient|iteratedFDeriv|logDeriv|UniqueDiff|HasLineDeriv)", "derivative"),
    (r"^(Differentiable|ContDiff|ContMDiff|AnalyticO|AnalyticAt|AnalyticW|HasFPowerSeries"
     r"|MeromorphicO|MeromorphicAt|MeromorphicN)", "differentiable, smooth"),
    (r"^(Continuous|UniformContinuous|ContinuousMap|Lipschitz|LocallyLipschitz)", "continuous"),
    (r"^(Filter\.|nhds|nhdsWithin|Asymptotics\.|ClusterPt|TendstoUniformly|CauchySeq)",
     "limit, growth rate"),
    (r"^(tsum|finsum|finprod|Summable|TendstoLocally|HasProd|Multipliable|tprod|HasSum)",
     "infinite sum as a value"),
    (r"^(intervalIntegral|MeasureTheory|IntervalIntegrable|Measurable|AEMeasurable"
     r"|StronglyMeasurable|AEStronglyMeasurable|ProbabilityTheory|Measure)", "integral, measure"),
    (r"^(ConvexOn|ConcaveOn|StrictConvexOn|StrictConcaveOn|Convex)", "convex, concave"),
    (r"^(Set\.|Set$|Subtype|IsExtr|IsCompact|IsConnected|IsPreconnected|Top\.|Bot\.|Membership|HasSubset|Insert|Singleton|Union|Inter|SDiff|Compl$|Compl\.|setOf|IsOpen|IsClosed"
     r"|closure|interior|IsGreatest|IsLeast|IsMaxOn|IsMinOn|IsLocal|Bdd|sSup|sInf|iSup|iInf|upper"
     r"|Dense|IsLUB|IsGLB)", "set of numbers, supremum"),
    (r"^(Finset\.prod)", "product over a range"),
    (r"^(Finset|Multiset|Fintype|List)", "sum over any finite set"),
    (r"^(Real\.rpow|HPow real)", "real exponent"),
    (r"^(HPow integer)", "exponent that may be negative"),
    (r"^(HPow function)", "power of a function"),
    (r"^Nat\.(factorial|doubleFactorial|choose)", "factorial, binomial"),
    (r"^(Real|Complex)\.(tan|cot)$", "tan, cot"),
    (r"^(Real|Complex)\.(arcsin|arccos|arctan|arg)$", "arcsin, arccos, arctan, angle of a number"),
    (r"^(Real|Complex)\.(sinh|cosh|tanh)$", "sinh, cosh, tanh"),
    (r"^Real\.(arsinh|arcosh|artanh)$", "inverses of sinh, cosh, tanh"),
    (r"^(Real\.logb|Nat\.log|Int\.log|Nat\.clog|Int\.clog)", "log to a base"),
    (r"^Real\.(sinc|posLog|negMulLog|binEntropy|sigmoid)", "sinc, positive part of log, x log x"),
    (r"^(Real\.Angle|QuotientAdd|AddCircle|Real\.Angle\..*|Circle|toReal|AddSubgroup|AddCommGroup)",
     "angle up to full turns"),
    (r"^(WithTop|WithBot|ENat|PNat|UpperHalfPlane|StrongDual|Multiplicative)",
     "abstract space or algebra"),
    (r"^(Filter|SummationFilter)", "limit, growth rate"),
    (r"^(Fin$|Fin\.val|Finsupp)", "sum over any finite set"),
    (r"^(Real\.sqrtTwoAddSeries|Real\.expNear|Real\.Wallis|sineTerm|cotTerm|EulerSine)",
     "a definition made for one proof"),
    (r"^(ite|dite|Decidable)", "if inside a value"),
    (r"^Mathlib\.Meta", "a prover's own word"),
    (r"^Real\.(sin|cos|pi)$", "sine, cosine, pi"),
    (r"^inexact$", "a decimal or a fraction that means what it says"),
    (r"^(Irrational|Transcendental|IsAlgebraic|IsIntegral)", "irrational"),
    (r"^(Real\.toEReal|Real\.toNNReal|NNReal|ENNReal|EReal|NNRat|NNNorm|nnnorm|ENorm)",
     "nonnegative or extended number"),
    (r"^(Rat|sort Rat)", "rational number"),
    (r"^(Int\.floor|Int\.ceil|Nat\.floor|Nat\.ceil|Int\.fract|Nat\.sqrt|Int\.sqrt|round|toIcoMod"
     r"|toIocMod|Int\.natAbs|Int\.toNat|SignType|Real\.sign|Dvd|Even|Odd|IsSquare|Nat\.|Int\.)",
     "whole-number functions (floor, sqrt, sign, even, divides)"),
    (r"^(Polynomial|MvPolynomial|PowerSeries)", "polynomial as an object"),
    (r"^(Complex|sort Complex)", "complex number parts and i"),
    (r"^(Function\.|other|function|lambda|.*(OrderIso|PartialEquiv|PartialHomeomorph|MonoidHom|Embedding)|Equiv|OrderIso|Homeomorph|DFunLike|PartialEquiv|PartialHomeo"
     r"|OpenPartialHomeo|OrderEmbedding|StrictMono|OrderHom|Pi\.|unapplied|sort .*->|variable)",
     "function as an object"),
    (r"^(sort|instance|NormedSpace|Inner|EuclideanSpace|Matrix|Module|SMul|HSMul|Star|IsSelfAdj"
     r"|cfc|CFC|RCLike|Type|Submodule|Units|Monoid|MonoidHom|IsUnit)", "abstract space or algebra"),
    (r"^(Orientation|EuclideanGeometry|InnerProductGeometry|Dist|Metric|circleIntegral|DiffCont"
     r"|dslope|FourierTransform|NumberField|AffineSubspace|Triangle)",
     "geometry, distance, circle integrals, Fourier"),
    (r"^(LE\.le|LT\.lt|GE\.ge|Eq$|Ne$|Iff|Bool\.|id$|abs_pos|Real\.two_pi_pos|Real\.sin_mem)",
     "function as an object"),
]
MISSING = [(re.compile(pattern), words) for pattern, words in MISSING]


def missing_words(name: str) -> str:
    """What the language would need to say ``name``, in plain words."""
    if name.startswith("sort ") and "->" not in name:
        name = name[len("sort "):]
        if name in ("function", "other", "variable", "Type"):
            return "abstract space or algebra"
    for pattern, words in MISSING:
        if pattern.match(name):
            return words
    return f"other: {name}"


@dataclass
class Claim:
    """A claim as Python source, with what the proof needs to know about its parameters."""

    name: str
    source: str
    parameters: list[tuple[str, str]]
    #: For each argument of the theorem: ("value", name, sort) or ("fact", [names], None).
    arguments: list[tuple]
    goal: str
    gaps: set[str] = field(default_factory=set)
    raw: set[str] = field(default_factory=set)


GREEK = dict(zip("αβγδεζηθικλμνξπρστυφχψωΓΔΘΛΞΠΣΦΨΩ",
                 "alpha beta gamma delta eps zeta eta theta iota kappa lam mu nu xi pi_ rho sigma"
                 " tau upsilon phi chi psi omega Gamma Delta Theta Lam Xi Pi Sigma Phi Psi"
                 " Omega".split(), strict=False))
SUBSCRIPTS = str.maketrans("₀₁₂₃₄₅₆₇₈₉ₙₖₘ", "0123456789nkm")
TAKEN = {"exp", "log", "sqrt", "sin", "cos", "pi", "abs", "sum", "max", "min", "all", "any",
         "Real", "Nat", "Int", "Complex", "Fn", "Fin", "real", "imag", "conj", "claim", "has_sum"}


class Translator:
    """Translate one theorem with a table of known functions."""

    def __init__(self, entry: dict, functions: dict[str, str]) -> None:
        self.entry = entry
        self.functions = functions
        self.raw: set[str] = set()
        self.names: dict[str, str] = {}
        #: Whether the statement being said is under "for some" or "for all".
        self.inside = False

    def lack(self, name: str) -> tuple[str, int]:
        """Record a gap and go on, so that every gap of a theorem is counted."""
        self.raw.add(name)
        return "MISSING", 9

    def plain(self, name: str, fallback: str = "x") -> str:
        """A Python name for a Lean one."""
        if name in self.names:
            return self.names[name]
        text = "".join(GREEK.get(c, c) for c in name.translate(SUBSCRIPTS)).replace("'", "_")
        text = re.sub(r"[^A-Za-z0-9_]", "", text).strip("_") or fallback
        if text[0].isdigit() or "inst" in text:
            text = fallback
        if keyword.iskeyword(text) or text in TAKEN:
            text += "_"
        base, k = text, 1
        while text in self.names.values():
            k += 1
            text = f"{base}{k}"
        self.names[name] = text
        return text

    # {{{ values

    def value(self, e: dict, outer: int = 0) -> str:
        """The source of a value, in brackets where ``outer`` binds tighter."""
        text, level = self._value(e)
        return f"({text})" if level < outer else text

    def _value(self, e: dict) -> tuple[str, int]:
        if "n" in e:
            return str(e["n"]), 9
        if "v" in e:
            if e["v"] not in self.names:
                return self.lack("variable")
            return self.names[e["v"]], 9
        if "f" in e:
            if e["f"] not in self.names:
                return self.lack("variable")
            return f"{self.names[e['f']]}[{', '.join(self.value(a) for a in e['a'])}]", 9
        if "c" not in e:
            return self.lack("lambda")
        c, a = e["c"], e["a"]
        if c in BINARY:
            symbol, level = BINARY[c]
            if len(a) != 2:
                return self.lack("unapplied")
            number = strip(a[1])
            if symbol == "*" and number.get("c") == "HDiv.hDiv" and not self.has_subject(number):
                # "y * (5 / 96)" is said as "5 * y / 96"
                top, bottom = number["a"]
                front = "" if top.get("n") == 1 else f"{self.value(top, 5)} * "
                return f"{front}{self.value(a[0], 5)} / {self.value(bottom, 6)}", 5
            if symbol == "/" and not self.has_subject(e):
                self.exact(e)
            if symbol == "*" and strip(a[1]).get("c") == c and "->" not in e["t"]:
                # "n * (2 * pi)" is said as "2 * n * pi"
                parts = factors(e)
                parts.sort(key=lambda part: "n" not in part)
                return " * ".join(self.value(part, level + (k > 0))
                                  for k, part in enumerate(parts)), level
            if "->" in e["t"]:
                self.lack("Function.arithmetic")
            left = self.value(a[0], level)
            return f"{left} {symbol} {self.value(a[1], level + 1)}", level
        if c == "Neg.neg":
            # "-(pi / 2)" is said as "-pi / 2"
            inner = strip(a[0]).get("c")
            plain = 5 if inner in ("HMul.hMul", "HDiv.hDiv") else 6
            return f"-{self.value(a[0], plain)}", 5
        if c == "Inv.inv":
            return f"1 / {self.value(a[0], 6)}", 5
        if c == "HPow.hPow":
            kind = a[1].get("t", "Nat")
            if "->" in e["t"]:
                self.lack("HPow function")
            if kind in ("Real", "Complex", "NNReal"):
                self.lack("HPow real")
            elif kind == "Int":
                self.lack("HPow integer")
            return f"{self.value(a[0], 8)}**{self.value(a[1], 8)}", 7
        if c in CASTS and a:
            return self._value(a[0])
        if c == "OfScientific.ofScientific" and len(a) == 3:
            mantissa, down, places = a
            self.exact(e)
            digits = str(mantissa.get("n"))
            shift = int(places.get("n", 0))
            if down.get("c") == "Bool.true" and shift:
                digits = digits.rjust(shift + 1, "0")
                return f"{digits[:-shift]}.{digits[-shift:]}", 9
            return str(int(digits) * 10**shift), 9
        if c == "Complex.I":
            return "1j", 9
        if c == "DFunLike.coe" and a[0].get("c") == "starRingEnd" and len(a) == 2:
            return f"conj({self.value(a[1])})", 9
        if c in self.functions:
            word = self.functions[c]
            if word == "pi":
                return "pi", 9
            if not a:
                return self.lack("unapplied")
            return f"{word}({', '.join(self.value(x) for x in a)})", 9
        if c == "Finset.sum" and len(a) == 2:
            return self.finite_sum(*a)
        self.lack(c)
        for x in a:
            if "lam" in x:
                self.under(x, lambda body: self.either(body))
            else:
                self.either(x)
        return "MISSING", 9

    def exact(self, e: dict) -> None:
        """Lanky reads ``5 / 9`` and ``3.14`` as Python's rounded number, not as written."""
        value = number_of(e)
        if value is not None and Fraction(float(value)) != value:
            self.lack("inexact")

    def either(self, e: dict) -> None:
        """Walk a part for its gaps only."""
        if not e.get("a", True) and (e["c"] in self.functions or e["c"] in QUIET):
            return
        if e.get("t") == "Prop" or "if" in e or "all" in e:
            self.statement(e)
        elif "lam" in e:
            self.under(e, self.either)
        else:
            self.value(e)

    def under(self, e: dict, then):
        """Run ``then`` on the body of a function with its variable in scope."""
        kept = dict(self.names)
        self.names.pop(e["lam"], None)
        name = self.plain(e["lam"], "k")
        found = name, then(e["b"])
        self.names = kept
        return found

    def finite_sum(self, over: dict, term: dict) -> tuple[str, int]:
        """``sum(term for k in Fin[n])`` for the ranges of whole numbers."""
        if "lam" not in term:
            return self.lack("unapplied")
        c, a = over.get("c"), over.get("a", [])
        if term["d"] == "Nat" and c == "Finset.range":
            name, body = self.under(term, self.value)
            return f"sum({body} for {name} in Fin[{self.value(a[0])}])", 9
        if term["d"] == "Nat" and c in ("Finset.Icc", "Finset.Ico"):
            name, body = self.under(term, self.value)
            last = self.value(a[1]) + (" + 1" if c == "Finset.Icc" else "")
            if last.endswith("- 1 + 1"):
                last = last[: -len(" - 1 + 1")]
            return f"sum({body} for {name} in Fin[{last}] if {name} >= {self.value(a[0], 5)})", 9
        self.under(term, self.either)
        return self.lack("Finset")

    # }}}

    # {{{ statements

    def statement(self, e: dict, outer: int = 0) -> str:
        """The source of a proposition."""
        text, level = self._statement(e)
        return f"({text})" if level < outer else text

    def _statement(self, e: dict) -> tuple[str, int]:
        if "if" in e:
            # "a implies b" has no word of its own; a quantifier's guard says it
            self.statement(e["if"])
            self.statement(e["then"])
            return self.lack("implies inside a statement")
        if "all" in e:
            if e["p"]:
                self.statement(e["dt"])
                self.statement(e["b"])
                return self.lack("implies inside a statement")
            return self.quantified("all", e)
        if "c" not in e:
            self.either(e) if "lam" in e else None
            return self.lack("variable")
        c, a = e["c"], e["a"]
        if c in RELATIONS and len(a) == 2:
            if a[0].get("t") == "Prop":
                return f"{self.statement(a[0], 4)} {RELATIONS[c]} {self.statement(a[1], 4)}", 3
            if "->" in a[0].get("t", ""):
                self.lack("Function.equality")
            left, right, symbol = a[0], a[1], RELATIONS[c]
            # "0 < x" is said as "x > 0"
            about = has_variable if has_variable(e) else self.has_subject
            if symbol in ("<", "<=") and about(right) and not about(left):
                left, right, symbol = right, left, {"<": ">", "<=": ">="}[symbol]
            if self.inside and symbol == "==" and "v" in strip(right) and strip(left).get("a"):
                left, right = right, left
            return f"{self.value(left)} {symbol} {self.value(right)}", 3
        if c == "And":
            return " & ".join(self.statement(x, 5) for x in self.flat("And", e)), 4
        if c == "Or":
            return " | ".join(self.statement(x, 5) for x in self.flat("Or", e)), 4
        if c == "Not":
            return f"~{self.statement(a[0], 9)}", 6
        if c == "Iff":
            return f"{self.statement(a[0], 5)} == {self.statement(a[1], 5)}", 3
        if c == "Exists" and "lam" in a[0]:
            return self.quantified("any", {"all": a[0]["lam"], **a[0]})
        if c == "Membership.mem" and a[0].get("c") in INTERVALS:
            parts = [f"({part})" for part, _ in self.bounds(a[0], a[1])]
            return " & ".join(parts), 4 if len(parts) > 1 else 9
        if c == "HasSum" and "lam" in a[0] and a[0]["d"] == "Nat":
            name, body = self.under(a[0], self.value)
            return f"has_sum(sum({body} for {name} in Nat), {self.value(a[1])})", 9
        if c in ("True", "False"):
            return c, 9
        self.lack(c)
        for x in a:
            self.either(x)
        return "MISSING", 9

    def is_number(self, e: dict) -> bool:
        """Whether a term is a plain number, or minus one."""
        return "n" in e or (e.get("c") == "Neg.neg" and "n" in e["a"][0])

    def has_subject(self, e: dict) -> bool:
        """Whether a value has something to talk about: a variable, or a named function."""
        named = e.get("c") in self.functions
        return "v" in e or "f" in e or named or any(self.has_subject(x) for x in e.get("a", []))

    def flat(self, word: str, e: dict) -> list[dict]:
        """The parts of a chain of ``and`` or ``or``."""
        if e.get("c") == word:
            return [y for x in e["a"] for y in self.flat(word, x)]
        return [e]

    def bounds(self, interval: dict, x: dict) -> list[tuple[str, str]]:
        """``x`` lies in the interval, as one comparison for each end."""
        low, high = INTERVALS[interval["c"]]
        ends = list(interval["a"])
        found = []
        text = self.value(x)
        if low:
            found.append((f"{text} {low} {self.value(ends.pop(0))}", low))
        if high:
            found.append((f"{text} {high} {self.value(ends.pop(0))}", high))
        return found

    def quantified(self, word: str, e: dict) -> tuple[str, int]:
        """``all(... for x in Real)``, with the conditions that follow as a guard."""
        sort = SORTS.get(e["d"])
        if sort is None or sort.startswith("Fn"):
            self.lack(f"sort {e['d']}")
        kept = dict(self.names)
        self.names.pop(e["all"], None)
        name = self.plain(e["all"])
        body, guards = e["b"], []
        while word == "all" and ("if" in body or ("all" in body and body["p"])):
            guards.append(body["if"] if "if" in body else body["dt"])
            body = body["then"] if "if" in body else body["b"]
        if word == "any" and body.get("c") == "And":
            first, *rest = self.flat("And", body)
            if rest and first.get("c") == "Membership.mem":
                guards, body = [first], rest[0]
                for other in rest[1:]:
                    body = {"c": "And", "a": [body, other], "t": "Prop"}
        before, self.inside = self.inside, True
        inside = self.statement(body)
        self.inside = before
        guard = ""
        if guards:
            level = 5 if len(guards) > 1 else 0
            guard = " if " + " & ".join(self.statement(g, level) for g in guards)
        self.names = kept
        return f"{word}({inside} for {name} in {sort}{guard})", 9

    # }}}

    def condition_name(self, text: str, used: set[str]) -> str:
        """A name for a condition that says it: ``x_positive`` for ``x > 0``."""
        shapes = [
            (r"(\w+) > 0", "{0}_positive"),
            (r"(\w+) >= 0", "{0}_nonnegative"),
            (r"(\w+) < 0", "{0}_negative"),
            (r"(\w+) <= 0", "{0}_not_positive"),
            (r"(\w+) != 0", "{0}_nonzero"),
            (r"(\w+) < ([a-z]\w*)", "{0}_below_{1}"),
            (r"(\w+) > ([a-z]\w*)", "{0}_above_{1}"),
            (r"(\w+) <= ([a-z]\w*)", "{0}_at_most_{1}"),
            (r"(\w+) >= ([a-z]\w*)", "{0}_at_least_{1}"),
            (r"(\w+) == .*", "{0}_known"),
            (r"(\w+)\(\w+\) == \1\(\w+\)", "same_{0}"),
            (r"(\w+) (?:<|<=) .*", "{0}_not_too_large"),
            (r"(\w+) (?:>|>=) .*", "{0}_not_too_small"),
            (r"abs\((\w+)\) (?:<|<=) .*", "{0}_small"),
            (r"(\w+) != .*", "{0}_allowed"),
        ]
        for shape, form in shapes:
            if found := re.fullmatch(shape, text):
                name = form.format(*found.groups())
                break
        else:
            name = "given"
        base, k = name, 1
        while name in used:
            k += 1
            name = f"{base}_{k}"
        used.add(name)
        return name

    def run(self) -> Claim:
        """Translate the theorem."""
        parameters: list[tuple[str, str]] = []
        arguments: list[tuple] = []
        used: set[str] = set()
        for binder in self.entry["binders"]:
            if binder["instance"]:
                self.lack(f"instance {binder['type']}")
                continue
            if not binder["prop"]:
                sort = SORTS.get(binder["type"])
                if sort is None:
                    self.lack(f"sort {binder['type']}")
                    sort = "MISSING"
                name = self.plain(binder["name"])
                used.add(name)
                parameters.append((name, sort))
                arguments.append(("at" if binder.get("at") else "value", name, sort))
                continue
            says = binder["says"]
            names = []
            for part in self.flat("And", says):
                if part.get("c") == "Membership.mem" and part["a"][0].get("c") in INTERVALS:
                    texts = [text for text, _ in self.bounds(*part["a"])]
                else:
                    texts = [self.statement(part)]
                for text in texts:
                    name = self.condition_name(text, used)
                    parameters.append((name, text))
                    names.append(name)
            arguments.append(("fact", names, None))
        goal = self.statement(self.entry["goal"])
        name = plain_name(self.entry, self, parameters, goal)
        # the numbers first, then what is assumed of them
        parameters.sort(key=lambda item: item[1] != "MISSING" and item[1] not in SORTS.values())
        return Claim(name, "", parameters, arguments, goal,
                     {missing_words(r) for r in self.raw}, self.raw)


# {{{ plain names

SMALL = {2: "half", 3: "third", 4: "quarter", 6: "sixth"}
SPOKEN = {"sqrt": "square_root", "max": "larger", "min": "smaller"}
JOINED = {"HAdd.hAdd": "plus", "HSub.hSub": "minus", "HMul.hMul": "times", "HDiv.hDiv": "over"}


def words(t: Translator, e: dict) -> str:
    """A few words for a value: ``exp_of_a_sum``."""
    e = strip(e)
    if "n" in e:
        return str(e["n"])
    if "v" in e:
        return t.names.get(e["v"], "x")
    c, a = e.get("c"), [strip(x) for x in e.get("a", [])]
    if c in t.functions:
        word = SPOKEN.get(t.functions[c], t.functions[c])
        if len(a) != 1 or "v" in a[0]:
            return word
        return f"{word}_of_{operand(t, a[0])}"
    if c == "HDiv.hDiv" and a[0].get("c") == "Real.pi" and a[1].get("n") in SMALL:
        return f"{SMALL[a[1]['n']]}_pi"
    if c == "HMul.hMul":
        parts = factors(e)
        if any(part.get("c") == "Real.pi" for part in parts):
            rest = [part for part in parts if part.get("c") != "Real.pi"]
            if [part.get("n") for part in rest] == [2]:
                return "a_full_turn"
            if len(rest) == 2 and rest[0].get("n", rest[1].get("n")) == 2:
                other = rest[1] if "n" in rest[0] else rest[0]
                return f"{words(t, other)}_full_turns"
            if len(rest) == 1 and "v" in rest[0]:
                return f"{words(t, rest[0])}_half_turns"
        if parts[0].get("n") == 2 and len(parts) == 2:
            return f"twice_{words(t, parts[1])}"
    if c == "HPow.hPow" and a[1].get("n") in (2, 3):
        return f"{words(t, a[0])}_" + {2: "squared", 3: "cubed"}[a[1]["n"]]
    if c == "HPow.hPow":
        return f"a_power_of_{words(t, a[0])}"
    if c == "Neg.neg":
        return f"minus_{words(t, a[0])}"
    if c == "Inv.inv":
        return f"one_over_{words(t, a[0])}"
    if c in JOINED and len(a) == 2:
        return f"{words(t, a[0])}_{JOINED[c]}_{words(t, a[1])}"
    if c == "OfScientific.ofScientific":
        return t.value(e).replace(".", "_")
    if c == "Finset.sum":
        return "a_sum"
    if c == "Complex.I":
        return "i"
    return "value"


def number_of(e: dict) -> Fraction | None:
    """The exact value of plain arithmetic on numbers, or ``None``."""
    e = strip(e)
    if "n" in e:
        return Fraction(e["n"])
    c, a = e.get("c"), e.get("a", [])
    if c == "OfScientific.ofScientific":
        shift = a[2].get("n", 0)
        return Fraction(a[0]["n"]) / 10**shift if a[1].get("c") == "Bool.true" else None
    parts = [number_of(x) for x in a]
    if None in parts or not parts:
        return None
    if c == "HDiv.hDiv" and parts[1]:
        return parts[0] / parts[1]
    if c == "HPow.hPow" and parts[1].denominator == 1:
        return parts[0] ** int(parts[1])
    if c == "HMul.hMul":
        return parts[0] * parts[1]
    return -parts[0] if c == "Neg.neg" else None


def factors(e: dict) -> list[dict]:
    """The factors of a product, casts and brackets aside."""
    e = strip(e)
    if e.get("c") == "HMul.hMul":
        return [y for x in e["a"] for y in factors(x)]
    return [e]


def strip(e: dict) -> dict:
    """A term without the casts around it."""
    while e.get("c") in CASTS and e["a"]:
        e = e["a"][0]
    return e


def has_variable(e: dict) -> bool:
    """Whether a value depends on a variable."""
    return "v" in e or "f" in e or any(has_variable(x) for x in e.get("a", []))


def operand(t: Translator, e: dict) -> str:
    """What a function is applied to: ``a_sum``, ``a_product``, ``pi``, ``2``."""
    c, a = e.get("c"), [strip(x) for x in e.get("a", [])]
    turns = "turn" in words(t, e) or "pi" in words(t, e).split("_")
    if c in JOINED and all(map(has_variable, a)) and not turns:
        return {"HAdd.hAdd": "a_sum", "HSub.hSub": "a_difference", "HMul.hMul": "a_product",
                "HDiv.hDiv": "a_quotient"}[c]
    if c == "HDiv.hDiv" and a[1].get("n") == 2 and has_variable(a[0]):
        return f"half_{words(t, a[0])}"
    if c == "HPow.hPow":
        return "a_square" if a[1].get("n") == 2 else "a_power"
    if c == "Inv.inv":
        return "an_inverse"
    return words(t, e)


def related(t: Translator, e: dict) -> str:
    """A few words for a comparison: ``exp_is_positive``, ``log_is_below_y``."""
    c, a = e.get("c"), e.get("a", [])
    if c in ("And", "Or"):
        return related(t, a[0])
    if c == "Exists":
        return "there_is_one"
    if c == "HasSum":
        return f"series_for_{words(t, a[1])}"
    if c == "Membership.mem" and a[0].get("c") in INTERVALS and len(a[0]["a"]) == 2:
        low, high = a[0]["a"]
        return f"{words(t, a[1])}_between_{words(t, low)}_and_{words(t, high)}"
    if c not in RELATIONS or a[0].get("t") == "Prop":
        return "fact"
    left, right = strip(a[0]), strip(a[1])
    word = {"Eq": "is", "Ne": "is_not", "LT.lt": "is_below", "LE.le": "is_at_most"}.get(c, "is")
    if t.has_subject(right) and not t.has_subject(left):
        left, right = right, left
        word = {"LT.lt": "is_above", "LE.le": "is_at_least"}.get(c, word)
    if right.get("n") == 0:
        end = {"is_above": "is_positive", "is_at_least": "is_not_negative",
               "is_below": "is_negative", "is_at_most": "is_not_positive",
               "is": "is_zero", "is_not": "is_not_zero"}[word]
        return f"{words(t, left)}_{end}"
    if c == "Eq":
        said = words(t, right)
        return words(t, left) + (f"_is_{said}" if len(said.split("_")) <= 3 else "")
    return f"{words(t, left)}_{word}_{words(t, right)}"


def longer_names(entry: dict, claim: Claim, functions: dict[str, str]):
    """Other names for a claim whose first name is taken, in the order to try."""
    g = entry["goal"]
    if g.get("c") == "Eq":
        def uses(e: dict) -> list[str]:
            """The functions a value applies."""
            own = [functions[e["c"]]] if e.get("c") in functions and e.get("a") else []
            return own + [word for x in e.get("a", []) for word in uses(x)]

        said = dict.fromkeys(SPOKEN.get(word, word) for word in uses(g["a"][1]))
        if 0 < len(said) <= 2:
            yield f"{claim.name}_by_{'_and_'.join(said)}"
    for name, _ in claim.parameters:
        if name.count("_") and "given" not in name:
            yield f"{claim.name}_if_{name}"


def same_function(t: Translator, e: dict) -> str | None:
    """``exp`` when both sides are one function, each side of its own variable."""
    a = [strip(x) for x in e.get("a", [])]
    if len(a) == 2 and a[0].get("c") == a[1].get("c") and a[0].get("c") in t.functions:
        inner = [strip(x) for side in a for x in side["a"]]
        if len(inner) == 2 and "v" in inner[0] and "v" in inner[1]:
            word = t.functions[a[0]["c"]]
            return SPOKEN.get(word, word)
    return None


def plain_name(entry: dict, t: Translator, parameters: list, goal: str) -> str:
    """A name in plain words, from the shape of the statement."""
    g = entry["goal"]
    c, a = g.get("c"), g.get("a", [])
    facts = [says for b in entry["binders"] if b["prop"] and "a" in (says := b["says"])]
    text = ""
    if c in ("LT.lt", "LE.le") and (word := same_function(t, g)):
        inner = [strip(strip(x)["a"][0]) for x in a]
        for fact in facts:
            if fact.get("c") in ("LT.lt", "LE.le"):
                ends = [strip(x) for x in fact["a"]]
                if ends == inner:
                    text = f"{word}_grows"
                elif ends == inner[::-1]:
                    text = f"{word}_shrinks"
    elif c == "Eq" and any(same_function(t, fact) for fact in facts if fact.get("c") == "Eq"):
        text = next(filter(None, (same_function(t, f) for f in facts))) + "_is_one_to_one"
    elif c == "Iff" and (word := same_function(t, a[0])):
        text = f"comparing_values_of_{word}"
        if a[0]["c"] == "Eq":
            text = f"equal_values_of_{word}"
    elif c == "Iff":
        text = f"when_{related(t, a[0])}"
    elif c == "Exists" and strip(a[0]["b"]).get("c") == "Eq":
        # "every b is log(a) for some a"
        sides = [strip(x) for x in a[0]["b"]["a"]]
        reached = [x for x in sides if x.get("c") in t.functions]
        if reached:
            text = f"{words(t, reached[0])}_reaches_every_number"
    text = text or related(t, g)
    if len(text.split("_")) > 8 and c in ("LT.lt", "LE.le"):
        sides = [strip(x) for x in a if t.has_subject(x)]
        named = [x for x in sides if x.get("c") in t.functions and x.get("a")]
        side = (named or sides or [{}])[0]
        if side.get("c") == "abs" and strip(side["a"][0]).get("c") == "HSub.hSub":
            first = strip(side["a"][0])
            while first.get("c") in ("HSub.hSub", "HAdd.hAdd"):
                first = strip(first["a"][0])
            text = f"{words(t, first)}_approximated"
        else:
            end = "upper" if side == strip(a[0]) else "lower"
            text = f"{end}_bound_on_{words(t, side)}"
    if any(kind == "Complex" for _, kind in parameters):
        text = f"when_complex_{text[5:]}" if text.startswith("when_") else f"complex_{text}"
    text = re.sub(r"[^A-Za-z0-9_]", "", text)
    text = re.sub(r"_+", "_", text).strip("_")
    if not text or text[0].isdigit():
        text = f"number_{text}"
    return f"{text}_value" if text in TAKEN else text


# }}}


def layout(claim: Claim) -> str:
    """The claim as Python source, on one line where it fits in 88 columns."""
    given = ", ".join(f"{name}: {text}" for name, text in claim.parameters)
    line = f"def {claim.name}({given}) -> {claim.goal}:"
    if len(line) > 88:
        line = f"def {claim.name}(\n    {given}\n) -> {claim.goal}:"
        if any(len(part) > 88 for part in line.splitlines()):
            rows = "".join(f"    {name}: {text},\n" for name, text in claim.parameters)
            line = f"def {claim.name}(\n{rows}) -> {claim.goal}:"
        if any(len(part) > 88 for part in line.splitlines()):
            line = line.replace(f" -> {claim.goal}:", f" -> (\n    {claim.goal}\n):")
    return f"@claim\n{line}\n    ...\n"


def translate(entry: dict, functions: dict[str, str]) -> Claim:
    """Translate one theorem; ``claim.gaps`` is empty when the language can say it."""
    claim = Translator(entry, functions).run()
    claim.source = layout(claim)
    return claim
