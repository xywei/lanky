"""Regression tests for top-level exports, clean dir(lanky.check), and lazy pytest plugin."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import lanky


def test_lanky_known_lazy_export() -> None:
    """``lanky.known`` is lazily exported at top level alongside ``lanky.hpc``."""
    assert "known" in lanky.__all__
    assert "hpc" in lanky.__all__
    import lanky.known as known_mod

    assert lanky.known is known_mod


def test_lanky_check_dir_is_clean() -> None:
    """``dir(lanky.check)`` exposes only ``__all__``, without stdlib/typing internals."""
    import lanky.check as check_mod

    names = dir(check_mod)
    assert names == sorted(check_mod.__all__)
    for leaked in ("os", "sys", "Any", "Iterator", "traceback", "types"):
        assert leaked not in names


def test_pytest_plugin_does_not_eagerly_import_heavy_deps() -> None:
    """Importing ``lanky.pytest_plugin`` avoids pulling in heavy lanky/numeric deps."""
    src_dir = str(Path(lanky.__file__).resolve().parent.parent)
    env = {**os.environ, "PYTHONPATH": src_dir}
    code = (
        "import sys, lanky.pytest_plugin as pp\n"
        "assert pp.pytest_pycollect_makeitem(None, 'foo', object()) is None\n"
        "for mod in ('lanky.theory', 'lanky.testing', 'lanky.ledger', 'pymbolic', 'numpy'):\n"
        "    assert mod not in sys.modules, f'unexpectedly imported {mod}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
