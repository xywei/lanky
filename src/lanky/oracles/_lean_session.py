"""Backward-compatible shim for :mod:`lanky.backends.lean.session`.

Deprecated: import :mod:`lanky.backends.lean.session` directly. Scheduled for
removal in v0.15.0.
"""

from __future__ import annotations

import sys

from lanky.backends.lean import session as _session

sys.modules[__name__] = _session
