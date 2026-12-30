"""Smoke tests verifying every Python snippet in ``docs/cheatsheet.md`` and core docstrings."""

from __future__ import annotations

import doctest
import importlib
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CHEATSHEET = ROOT / "docs" / "cheatsheet.md"

_PYTHON_BLOCK_RE = re.compile(r"^```python\n(.*?)^```$", flags=re.MULTILINE | re.DOTALL)
_RECIPE_HEADING_RE = re.compile(r"^### \(([a-i])\) (.+)$", flags=re.MULTILINE)


def _extract_cheatsheet_blocks() -> list[tuple[str, str]]:
    """Return ``[(label, source), ...]`` for every fenced Python block in ``docs/cheatsheet.md``."""
    text = CHEATSHEET.read_text(encoding="utf-8")
    headings = list(_RECIPE_HEADING_RE.finditer(text))
    blocks: list[tuple[str, str]] = []
    for idx, match in enumerate(_PYTHON_BLOCK_RE.finditer(text)):
        pos = match.start()
        label = f"block_{idx}"
        for h in headings:
            if h.start() < pos:
                label = f"({h.group(1)}) {h.group(2)}"
            else:
                break
        blocks.append((label, match.group(1)))
    return blocks


_CHEATSHEET_BLOCKS = _extract_cheatsheet_blocks()


def test_cheatsheet_covers_all_recipe_sections() -> None:
    """``docs/cheatsheet.md`` contains recipes ``(a)`` through ``(i)`` and trust tables."""
    text = CHEATSHEET.read_text(encoding="utf-8")
    found = [m.group(1) for m in _RECIPE_HEADING_RE.finditer(text)]
    assert found == ["a", "b", "c", "d", "e", "f", "g", "h", "i"]
    assert len(_CHEATSHEET_BLOCKS) >= 9
    assert "## Quick Decision Table" in text
    assert "## Trust Boundary at a Glance" in text


@pytest.mark.parametrize(
    ("label", "source"),
    _CHEATSHEET_BLOCKS,
    ids=[label for label, _ in _CHEATSHEET_BLOCKS],
)
def test_cheatsheet_python_snippet_executes_cleanly(label: str, source: str) -> None:
    """Every Python recipe in ``docs/cheatsheet.md`` runs standalone with zero errors."""
    ns: dict[str, object] = {}
    exec(compile(source, f"docs/cheatsheet.md::{label}", "exec"), ns, ns)


_EMBEDDED_SKILL_DOCSTRING_TARGETS: tuple[tuple[str, str | None], ...] = (
    ("lanky.prelude", "FinType"),
    ("lanky.prelude", "_FinFamily"),
    ("lanky.ir", None),
    ("lanky.ir.nodes", "Term"),
    ("lanky.proof_ir", None),
    ("lanky.proof_ir.types", "Obligation"),
    ("lanky.proof_ir.types", "Certificate"),
    ("lanky.intervals.core", "Interval"),
    ("lanky.egraph.engine", "EGraph"),
    ("lanky.diagnose.cancellation", "CondBoundCert"),
    ("lanky.diagnose.cancellation", "CancellationAudit"),
    ("lanky.diagnose._piecewise_synth", "synthesize_safe_piecewise"),
    ("lanky.intervals.float_format", "FloatFormatCert"),
    ("lanky.proof_ir.error_budget", "ErrorBudgetCert"),
    ("lanky.proof_ir.rank_invariance", "RankInvarianceObligation"),
    ("lanky.backends.lean._replay_num_certs", "replay_proof_ir"),
)


@pytest.mark.parametrize(
    ("mod_name", "attr"),
    _EMBEDDED_SKILL_DOCSTRING_TARGETS,
    ids=[f"{m}.{a}" if a else m for m, a in _EMBEDDED_SKILL_DOCSTRING_TARGETS],
)
def test_core_docstrings_have_embedded_skill_sections_and_passing_doctests(
    mod_name: str,
    attr: str | None,
) -> None:
    """Core public docstrings include When-to-use/Gotchas, Trust/Evidence, and runnable examples."""
    mod = importlib.import_module(mod_name)
    obj = mod if attr is None else getattr(mod, attr)
    doc = obj.__doc__ or ""
    assert "When to use / Gotchas:" in doc, f"{mod_name}.{attr} missing 'When to use / Gotchas:'"
    assert "Trust / Evidence:" in doc, f"{mod_name}.{attr} missing 'Trust / Evidence:'"

    parser = doctest.DocTestParser()
    runner = doctest.DocTestRunner(verbose=False)
    dt = parser.get_doctest(doc, {}, f"{mod_name}.{attr}", mod_name, 0)
    assert dt.examples, f"{mod_name}.{attr} missing runnable docstring example"
    result = runner.run(dt)
    assert result.failed == 0, f"doctest failed for {mod_name}.{attr}"
