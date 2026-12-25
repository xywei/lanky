"""Backward-compatible shim for :mod:`lanky.backends.lean.printer`."""

from __future__ import annotations

import sys

from lanky.backends.lean import printer as _printer

sys.modules[__name__] = _printer
