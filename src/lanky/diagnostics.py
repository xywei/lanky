"""Reverse-mapped proof-failure diagnostics and missing-hypothesis suggestions."""

from __future__ import annotations

from lanky.explain import (
    PROVENANCE_ASSUMPTION,
    PROVENANCE_BRANCH,
    PROVENANCE_KNOWN_LEMMA,
    PROVENANCE_PARAMETER_TYPE,
    PROVENANCE_PRECONDITION,
    CounterexampleInfo,
    FactExplanation,
    HypothesisInfo,
    HypothesisSuggestion,
    LeanStopInfo,
    ParameterInfo,
    explain_fact,
    explain_file,
    select_facts,
    suggest_missing_hypotheses,
)

__all__ = [
    "CounterexampleInfo",
    "FactExplanation",
    "HypothesisInfo",
    "HypothesisSuggestion",
    "LeanStopInfo",
    "PROVENANCE_ASSUMPTION",
    "PROVENANCE_BRANCH",
    "PROVENANCE_KNOWN_LEMMA",
    "PROVENANCE_PARAMETER_TYPE",
    "PROVENANCE_PRECONDITION",
    "ParameterInfo",
    "explain_fact",
    "explain_file",
    "select_facts",
    "suggest_missing_hypotheses",
]
