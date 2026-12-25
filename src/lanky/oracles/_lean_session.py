"""Backward-compatible shim for :mod:`lanky.backends.lean.session`."""

from __future__ import annotations

import sys

from lanky.backends.lean import session as _session

sys.modules[__name__] = _session
