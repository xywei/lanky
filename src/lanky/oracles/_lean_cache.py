"""Backward-compatible shim for :mod:`lanky.backends.lean.cache`."""

from __future__ import annotations

import sys

from lanky.backends.lean import cache as _cache

sys.modules[__name__] = _cache
