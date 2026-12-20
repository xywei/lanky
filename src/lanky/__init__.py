"""lanky: a Python-hosted proof language with Lean 4 as the platform.

lanky is shaped like mypy: hints are inert, the body is executable Python, and an
external command does the checking. A claim, ``@claim``, is a typed Python
function whose parameters are its variables and conditions and whose return
annotation is its goal; a named set of conditions several claims share is a
``@condition``, and the claims of a ``with`` block of it hold under it.
Annotations are not parsed, they are *evaluated*, in a scope where unknown
names become symbolic variables, so a dependent hint such as
``Fn[Fin[n + 1], Nat]`` is an ordinary Python expression. The same annotation,
evaluated at concrete values, is a ``bool``, which is why every claim is also a
property test and the file still runs under plain ``python``.

What lanky itself owns is small: terms, the prelude of sorts and index types, a
ledger of facts (each with a status: tested, decided, proved, certified, assumed,
refuted; and the facts it rests on, which bound what it is worth) and four
plugin interfaces (theories, oracles, executors, CLI verbs) discovered through
entry points. Lean is an oracle, sympy is one where it is installed, a
simplifier whose answers the ledger marks as a heuristic's, and the property
tester is one; a polyhedral plugin such as loopty registers its own theory,
its own decision procedure, and its own verbs, and lanky never imports it. A
result lanky cannot establish enters on a source, through ``@claim(cite=...)``, and a
transformation some other tool made enters as a rewrite, through
``@rewrite``: a source, a target, and the obligation between them that an
oracle discharges.

Three commands over one file: ``python file.py`` runs it, ``pytest`` tests the
claims, ``lanky check file.py`` prints the ledger of every claim and who
decided it.

Where a proof helps, the claim's body is the proof, in the Python an
engineer already writes: ``assert x == y, by(f)`` for a step, ``if`` for
cases, ``for n in name.conclusion.domain:`` and ``yield by(...)`` for each
point of the conclusion (see :mod:`lanky.proofs`).
"""

from __future__ import annotations

import lanky.oracles  # noqa: F401 - importing lanky registers the built-in oracles
from lanky import check
from lanky.check import check_path
from lanky.conditions import Condition, ConditionNotMet, Conditions, condition
from lanky.ledger import Fact, Ledger, Status, Support, fact_id
from lanky.plugins import (
    Executor,
    LemmaLibrary,
    Oracle,
    ProvenanceClassifier,
    Registry,
    TacticStrategy,
    Theory,
    Verb,
    registry,
)
from lanky.precision import (
    BF16,
    FP8_E4M3,
    FP8_E5M2,
    FP16,
    FP32,
    FP64,
    INT8,
    NVFP4_E2M1,
    TF32,
    W7A8,
    PrecisionFormat,
    check_precision_budget,
    dot_error_bound,
    dynamic_range_safe,
    select_minimal_precision,
)
from lanky.prelude import Bool, Complex, Fin, Fn, Int, Nat, Prop, Real, Sort
from lanky.rewrites import Rewrite, RewriteTerm, rewrite
from lanky.surface import by
from lanky.terms import (
    Abs,
    Dim,
    Elementary,
    Exists,
    Forall,
    HasSum,
    MixedPartial,
    Scope,
    Sum,
    Undecided,
    Var,
    abs_,
    conj,
    dims,
    evaluate,
    exists,
    exp,
    forall,
    has_sum,
    imag,
    log,
    mixed_partial,
    opaque,
    real,
    render,
    sqrt,
)
from lanky.terms import sum_ as sum  # noqa: A004 - lanky.sum is a reduction term
from lanky.theory import (  # noqa: F401 - axiom/theorem kept for RemovedForm error
    Axiom,
    CitedClaim,
    Claim,
    Theorem,
    axiom,
    claim,
    theorem,
)

__version__ = "0.10.0"

__all__ = [
    "Abs",
    "Axiom",
    "BF16",
    "Bool",
    "CitedClaim",
    "Claim",
    "Complex",
    "Condition",
    "ConditionNotMet",
    "Conditions",
    "Dim",
    "Elementary",
    "Executor",
    "Exists",
    "FP8_E4M3",
    "FP8_E5M2",
    "FP16",
    "FP32",
    "FP64",
    "Fact",
    "Fin",
    "Fn",
    "Forall",
    "HasSum",
    "INT8",
    "Int",
    "Ledger",
    "LemmaLibrary",
    "MixedPartial",
    "NVFP4_E2M1",
    "Nat",
    "Oracle",
    "PrecisionFormat",
    "Prop",
    "ProvenanceClassifier",
    "Real",
    "Registry",
    "Rewrite",
    "RewriteTerm",
    "Scope",
    "Sort",
    "Status",
    "Sum",
    "Support",
    "TF32",
    "TacticStrategy",
    "Theorem",
    "Theory",
    "Undecided",
    "Var",
    "Verb",
    "W7A8",
    "__version__",
    "abs_",
    "by",
    "check",
    "check_path",
    "check_precision_budget",
    "claim",
    "condition",
    "conj",
    "dims",
    "dot_error_bound",
    "dynamic_range_safe",
    "evaluate",
    "exists",
    "exp",
    "fact_id",
    "forall",
    "has_sum",
    "imag",
    "log",
    "mixed_partial",
    "opaque",
    "real",
    "registry",
    "render",
    "rewrite",
    "select_minimal_precision",
    "sqrt",
    "sum",
]
