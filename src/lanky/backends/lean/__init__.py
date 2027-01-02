"""Self-contained Lean 4 backend adapter: printer, tactics, session, cache, and oracle.

Submodules are loaded lazily on attribute access so importing
:mod:`lanky.backends.lean.printer` does not pull in the REPL session or oracle.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_SUBMODULES: dict[str, str] = {
    "cache": "lanky.backends.lean.cache",
    "lower": "lanky.backends.lean.lower",
    "lower_emit": "lanky.backends.lean.lower_emit",
    "oracle": "lanky.backends.lean.oracle",
    "printer": "lanky.backends.lean.printer",
    "replay": "lanky.backends.lean.replay",
    "session": "lanky.backends.lean.session",
    "tactics": "lanky.backends.lean.tactics",
    "witness": "lanky.backends.lean.witness",
}

_EXPORTS: dict[str, tuple[str, str]] = {
    "LeanOracle": ("lanky.backends.lean.oracle", "LeanOracle"),
    "LeanProofWitness": ("lanky.backends.lean.witness", "LeanProofWitness"),
    "LeanSession": ("lanky.backends.lean.session", "LeanSession"),
    "LeanStatement": ("lanky.backends.lean.printer", "LeanStatement"),
    "ProofCache": ("lanky.backends.lean.cache", "ProofCache"),
    "UnsupportedTerm": ("lanky.backends.lean.printer", "UnsupportedTerm"),
    "claim_statement": ("lanky.backends.lean.printer", "claim_statement"),
    "compile_proof": ("lanky.backends.lean.lower", "compile_proof"),
    "cond_bound_obligation": ("lanky.backends.lean._replay_num_certs", "cond_bound_obligation"),
    "decline": ("lanky.backends.lean.oracle", "decline"),
    "dialect": ("lanky.backends.lean.printer", "dialect"),
    "error_budget_obligation": (
        "lanky.backends.lean._replay_num_certs",
        "error_budget_obligation",
    ),
    "export_lean_certificate": ("lanky.backends.lean.replay", "export_lean_certificate"),
    "float_format_obligation": (
        "lanky.backends.lean._replay_num_certs",
        "float_format_obligation",
    ),
    "ftz_bound_obligation": ("lanky.backends.lean._replay_num_certs", "ftz_bound_obligation"),
    "kill_servers": ("lanky.backends.lean.session", "kill_servers"),
    "lower_proof_node_to_lean": ("lanky.backends.lean.lower", "lower_proof_node_to_lean"),
    "print_lean": ("lanky.backends.lean.printer", "print_lean"),
    "render_rank_invariance_lean": (
        "lanky.backends.lean._replay_tcb",
        "render_rank_invariance_lean",
    ),
    "render_schedule_order_lean": (
        "lanky.backends.lean._replay_tcb",
        "render_schedule_order_lean",
    ),
    "render_standalone_lean": ("lanky.backends.lean.replay", "render_standalone_lean"),
    "replay_cancellation_rewrite_in_lean": (
        "lanky.backends.lean._replay_num_certs",
        "replay_cancellation_rewrite_in_lean",
    ),
    "replay_certificate_in_lean": ("lanky.backends.lean.replay", "replay_certificate_in_lean"),
    "replay_certificates_in_lean": ("lanky.backends.lean.replay", "replay_certificates_in_lean"),
    "replay_cond_bound_in_lean": (
        "lanky.backends.lean._replay_num_certs",
        "replay_cond_bound_in_lean",
    ),
    "replay_error_budget_in_lean": (
        "lanky.backends.lean._replay_num_certs",
        "replay_error_budget_in_lean",
    ),
    "replay_float_format_in_lean": (
        "lanky.backends.lean._replay_num_certs",
        "replay_float_format_in_lean",
    ),
    "replay_ftz_bound_in_lean": (
        "lanky.backends.lean._replay_num_certs",
        "replay_ftz_bound_in_lean",
    ),
    "replay_piecewise_synth_in_lean": (
        "lanky.backends.lean._replay_num_certs",
        "replay_piecewise_synth_in_lean",
    ),
    "replay_proof_ir": ("lanky.backends.lean._replay_num_certs", "replay_proof_ir"),
    "replay_rank_invariance_in_lean": (
        "lanky.backends.lean._replay_tcb",
        "replay_rank_invariance_in_lean",
    ),
    "replay_schedule_order_in_lean": (
        "lanky.backends.lean._replay_tcb",
        "replay_schedule_order_in_lean",
    ),
    "statement_of": ("lanky.backends.lean.printer", "statement_of"),
    "tactic_ladder": ("lanky.backends.lean.tactics", "tactic_ladder"),
    "use_certificate": ("lanky.backends.lean.oracle", "use_certificate"),
    "use_tactic": ("lanky.backends.lean.oracle", "use_tactic"),
    "verify_lean_source_and_mint_witness": (
        "lanky.backends.lean.witness",
        "verify_lean_source_and_mint_witness",
    ),
}

__all__ = [*_SUBMODULES, *_EXPORTS]


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        return import_module(_SUBMODULES[name])
    target = _EXPORTS.get(name)
    if target is not None:
        module_name, attr = target
        return getattr(import_module(module_name), attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
