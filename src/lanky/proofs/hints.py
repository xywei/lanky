"""On-disk hint cache for ``linear_combination`` multipliers found for written-proof steps."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

import pymbolic.primitives as prim

__all__ = ["HintCache", "default_hint_dir", "hint_key", "decode", "encode"]

FORMAT = 2
_MODULES = ("lanky.terms", "pymbolic.primitives")


class Unencodable(ValueError):
    """Raised when a multiplier cannot be serialized into the hint cache."""


def encode(value: Any) -> Any:
    """Encode ``value`` (number, string, tuple, or term node) as JSON-safe data."""
    if value is None:
        return None
    if isinstance(value, bool):
        return {"b": value}
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return {"f": value.hex()}
    if isinstance(value, Fraction):
        return {"q": [value.numerator, value.denominator]}
    if isinstance(value, complex):
        return {"c": [value.real.hex(), value.imag.hex()]}
    if isinstance(value, str):
        return {"s": value}
    if isinstance(value, tuple):
        return {"t": [encode(item) for item in value]}
    if isinstance(value, prim.ExpressionNode):
        from lanky.terms import init_args

        cls = type(value)
        if cls.__module__ not in _MODULES:
            raise Unencodable(f"a {cls.__module__}.{cls.__qualname__} is not kept")
        return {"n": f"{cls.__module__}:{cls.__qualname__}", "a": encode(tuple(init_args(value)))}
    raise Unencodable(f"a {type(value).__name__} is not kept")


def decode(data: Any) -> Any:
    """Decode JSON data produced by :func:`encode`, raising ``ValueError`` otherwise."""
    if data is None or (isinstance(data, int) and not isinstance(data, bool)):
        return data
    if not isinstance(data, dict) or len(data) not in (1, 2):
        raise ValueError("not a kept value")
    if "b" in data:
        return bool(data["b"])
    if "f" in data:
        return float.fromhex(data["f"])
    if "q" in data:
        num, den = data["q"]
        return Fraction(int(num), int(den))
    if "c" in data:
        real, imag = data["c"]
        return complex(float.fromhex(real), float.fromhex(imag))
    if "s" in data:
        if not isinstance(data["s"], str):
            raise ValueError("not a name")
        return data["s"]
    if "t" in data:
        return tuple(decode(item) for item in data["t"])
    if "n" in data:
        module, _, qualname = str(data["n"]).partition(":")
        if module not in _MODULES or not qualname.isidentifier():
            raise ValueError(f"{data['n']} is not a class a hint may name")
        cls = getattr(importlib.import_module(module), qualname, None)
        if not (isinstance(cls, type) and issubclass(cls, prim.ExpressionNode)):
            raise ValueError(f"{data['n']} is not a node of a term")
        arguments = decode(data.get("a", {"t": []}))
        if not isinstance(arguments, tuple):
            raise ValueError("a node's arguments are a tuple")
        return cls(*arguments)
    raise ValueError("not a kept value")


def hint_key(claim: Any, bodies: Sequence[Any], types: Mapping[str, Any]) -> str:
    """Content-addressed SHA-256 key for one step's multipliers."""
    from lanky import __version__
    from lanky.terms import render

    text = json.dumps(
        {
            "format": FORMAT,
            "lanky": __version__,
            "claim": render(claim),
            "facts": [render(body) for body in bodies],
            "types": sorted((str(name), str(sort)) for name, sort in types.items()),
        },
        sort_keys=True,
    )
    return hashlib.sha256(text.encode()).hexdigest()


MISSING = object()


class HintCache:
    """Directory-backed cache of step multipliers."""

    def __init__(self, directory: str | None) -> None:
        self.directory = directory

    def _path(self, key: str) -> str | None:
        return os.path.join(self.directory, key[:2], f"{key}.json") if self.directory else None

    def get(self, key: str) -> Any:
        """Return cached multipliers (tuple or ``None``), or :data:`MISSING`."""
        path = self._path(key)
        if path is None:
            return MISSING
        try:
            with open(path, encoding="utf-8") as handle:
                record = json.load(handle)
            if not isinstance(record, dict) or record.get("key") != key:
                return MISSING
            found = decode(record.get("multipliers"))
        except (OSError, ValueError, TypeError, KeyError):
            return MISSING
        return found if (found is None or isinstance(found, tuple)) else MISSING

    def put(self, key: str, multipliers: Sequence[Any] | None) -> None:
        """Store ``multipliers`` for ``key``, silently skipping unencodable or unwritable data."""
        path = self._path(key)
        if path is None:
            return
        try:
            data = encode(None if multipliers is None else tuple(multipliers))
            if multipliers is not None and not _reads_back(data, multipliers):
                return
            os.makedirs(os.path.dirname(path), exist_ok=True)
            temporary = f"{path}.{os.getpid()}.tmp"
            with open(temporary, "w", encoding="utf-8") as handle:
                json.dump({"key": key, "multipliers": data}, handle)
            os.replace(temporary, path)
        except (OSError, Unencodable, ValueError, TypeError):
            return


def _reads_back(data: Any, multipliers: Sequence[Any]) -> bool:
    from lanky.terms import render

    try:
        again = decode(data)
    except (ValueError, TypeError):
        return False
    if not isinstance(again, tuple) or len(again) != len(multipliers):
        return False
    return all(
        (render(a) if isinstance(a, prim.ExpressionNode) else repr(a))
        == (render(b) if isinstance(b, prim.ExpressionNode) else repr(b))
        for a, b in zip(again, multipliers, strict=True)
    )


def default_hint_dir() -> str | None:
    """Return ``<proof-cache>/hints``, or ``None`` when the proof cache is disabled."""
    from lanky.lean import default_proof_cache_dir

    directory = default_proof_cache_dir()
    return None if directory is None else os.path.join(directory, "hints")
