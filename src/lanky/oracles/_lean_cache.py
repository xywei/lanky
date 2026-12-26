"""Backward-compatible shim for :mod:`lanky.backends.lean.cache`.

Deprecated: import :mod:`lanky.backends.lean.cache` directly. Scheduled for
removal in v0.15.0.
"""

from __future__ import annotations

import sys

from lanky.backends.lean import cache as _cache

sys.modules[__name__] = _cache
