"""Backward-compatible shim for :mod:`lanky.backends.lean.printer`.

Deprecated: import :mod:`lanky.backends.lean.printer` directly. Scheduled for
removal in v0.15.0.
"""

from __future__ import annotations

import sys

from lanky.backends.lean import printer as _printer

sys.modules[__name__] = _printer
