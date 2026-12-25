"""Backward-compatible shim for :mod:`lanky.backends.lean.oracle`."""

from __future__ import annotations

import sys

from lanky.backends.lean import oracle as _oracle

sys.modules[__name__] = _oracle
