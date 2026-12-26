"""Backward-compatible shim for :mod:`lanky.backends.lean.oracle`.

Deprecated: import :mod:`lanky.backends.lean.oracle` directly. Scheduled for
removal in v0.15.0.
"""

from __future__ import annotations

import sys

from lanky.backends.lean import oracle as _oracle

sys.modules[__name__] = _oracle
