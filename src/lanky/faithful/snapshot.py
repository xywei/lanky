"""Isolated module-state snapshotting and bounded deep-copying for faithful reruns."""

from __future__ import annotations

import builtins
import collections
import enum
import functools
import gc
import importlib
import inspect
import itertools
import numbers
import os
import re
import site
import sys
import sysconfig
import types
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy
import pymbolic.primitives as prim

from lanky.faithful.runner import _ABSENT, _faithful_attr
from lanky.prelude import LankyType
from lanky.terms import BUILTIN_OVERRIDES, OpaqueFunction, code_reads

__all__ = [
    "COPY_ELEMENTS",
    "COPY_ITEMS",
    "Snapshot",
    "capture",
]


# {{{ the snapshot

#: How many items, the entries of dicts and the items of lists, sets, tuples
#: and object arrays, the snapshot of one claim copies (:func:`capture`). A
#: structure past that is not copied, and the claim's reading is declined.
COPY_ITEMS = 1 << 16

#: How many elements of numpy arrays the snapshot of one claim copies.
COPY_ELEMENTS = 1 << 20

#: The values that need no copy: they cannot change, or they are code, read
#: as they are. A class and a library's module are code, and so is a
#: function of a library, which reads its module as it is (see
#: :class:`_Copier`).
_UNCHANGING: tuple[type, ...] = (
    type(None),
    bool,
    numbers.Number,
    str,
    bytes,
    range,
    slice,
    type(Ellipsis),
    type(NotImplemented),
    types.CodeType,
    numpy.generic,
    numpy.dtype,
    numpy.ufunc,
    re.Pattern,
    enum.Enum,
    prim.ExpressionNode,
    LankyType,
    type,
    types.MethodDescriptorType,
    types.WrapperDescriptorType,
    types.ClassMethodDescriptorType,
    types.GetSetDescriptorType,
    types.MemberDescriptorType,
    property,
    staticmethod,
    classmethod,
)

#: Stands for an attribute a module or a class does not have.
_NO_ATTRIBUTE = object()

#: What Python and the standard decorators put in a class body, which holds
#: no state of the class's (see :meth:`_Copier.cls`).
_CLASS_BOOKKEEPING = frozenset(
    """
    __module__ __qualname__ __doc__ __dict__ __weakref__ __annotations__
    __annotate__ __slots__ __firstlineno__ __static_attributes__
    __orig_bases__ __parameters__ __type_params__ __match_args__
    __dataclass_fields__ __dataclass_params__ __abstractmethods__ _abc_impl
    """.split()
)


def _class_state(item: Any) -> bool:
    """Whether ``item``, from a class body, is state of the class: a method, or changing data."""
    if isinstance(item, staticmethod | classmethod):
        return True
    if isinstance(item, property):
        return True
    return isinstance(item, types.FunctionType) or not _unchanging(item)


#: The mappings copied entry by entry, each into a new one of its type.
_MAPPINGS = (dict, collections.OrderedDict, collections.Counter)

#: The type of a function :func:`functools.lru_cache` wraps.
_CACHED = type(functools.lru_cache(maxsize=None)(lambda: None))


def _unchanging(value: Any) -> bool:
    """Whether ``value`` needs no copy: a number, a text, a term, a lanky type, or code."""
    if isinstance(value, _UNCHANGING) or type(value) is object:
        return True
    module = getattr(type(value), "__module__", "")
    if module == "typing" or module.split(".")[0] == "lanky":
        return True
    sympy = sys.modules.get("sympy")
    return sympy is not None and isinstance(value, sympy.Basic)


@functools.cache
def _library_directories() -> tuple[Path, ...]:
    """Where Python and installed packages live (never treated as user code)."""
    directories = {sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix}
    paths = sysconfig.get_paths()
    directories.update(paths.get(key) for key in ("stdlib", "platstdlib", "purelib", "platlib"))
    try:
        directories.update(site.getsitepackages())
        directories.add(site.getusersitepackages())
    except AttributeError:  # pragma: no cover - a site module without them
        pass
    return tuple(Path(directory).resolve() for directory in directories if directory)


@functools.cache
def _library_prefixes() -> tuple[str, ...]:
    """String prefixes (both raw and resolved) of library dirs for zero-stat fast rejection."""
    prefixes: set[str] = set()
    for p in _library_directories():
        prefixes.add(str(p) + os.sep)
    for raw in (sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix):
        if raw:
            prefixes.add(raw.rstrip(os.sep) + os.sep)
    for val in sysconfig.get_paths().values():
        if val:
            prefixes.add(val.rstrip(os.sep) + os.sep)
    return tuple(prefixes)


@functools.lru_cache(maxsize=1024)
def _users_file(file: str, roots: tuple[Path, ...]) -> bool:
    """Whether ``file`` lies under ``roots`` and not where Python or a package is installed."""
    if ".." not in file and file.startswith(_library_prefixes()):
        return False
    path = Path(file).resolve()
    if any(path.is_relative_to(directory) for directory in _library_directories()):
        return False
    return any(path.is_relative_to(root) for root in roots)


@functools.lru_cache(maxsize=256)
def _roots(file: str) -> tuple[Path, ...]:
    """The source roots of the file a claim was compiled from, or none for one that is no file."""
    if not os.path.isfile(file):
        return ()
    from lanky.check import source_roots

    return source_roots(file)


def _users(globals_: dict[str, Any], roots: tuple[Path, ...]) -> bool:
    """Whether ``globals_`` are those of a module of the user's, copied with the claim's."""
    name, file = globals_.get("__name__"), globals_.get("__file__")
    if not roots or not isinstance(name, str) or not isinstance(file, str):
        return False
    return name.split(".")[0] != "lanky" and _users_file(file, roots)


@dataclass
class _World:
    """The copy of one module's globals: a module of its own, which its copied functions read."""

    source: dict[str, Any]
    module: types.ModuleType
    prefix: str
    reached: set[str] = field(default_factory=set)
    everything: bool = False

    @property
    def target(self) -> dict[str, Any]:
        """The copy of the globals: the copied functions' globals."""
        return self.module.__dict__


def _cache_entries(cache: Any) -> list[tuple[Any, Any]] | None:
    """The entries of a function behind ``functools.lru_cache``, as ``(key, result)``; or
    ``None``.
    """
    held = cache.cache_info().currsize
    listed = gc.get_referents(cache)
    # the function the cache calls: the one it wraps, or for a copy the check
    # made (:meth:`_Copier.cache`), the one that put its entries in
    function = getattr(cache, _CALLS, None) or getattr(cache, "__wrapped__", None)
    # the cache's own reference to its function is listed after any result
    at = max((k for k, item in enumerate(listed) if item is function), default=0)
    table = listed[at - 1] if at else None
    if type(table) is not dict or len(table) != held:
        return None
    if cache.cache_parameters()["maxsize"] is None:
        return list(table.items())
    start = 1 if listed and listed[0] is type(cache) else 0
    span = at - 1 - start
    if not held or span % held or span // held not in (2, 3):
        return None
    stride = span // held
    entries = [(listed[start + k * stride], listed[start + k * stride + 1]) for k in range(held)]
    if sorted(id(key) for key, _ in entries) != sorted(id(key) for key in table):
        return None
    # where the links' type is listed, it is listed after each result, which
    # tells a result from what else a version could list there
    if stride == 3 and any(
        listed[start + k * stride + 2] is not type(table[key]) for k, (key, _) in enumerate(entries)
    ):
        return None
    return entries


#: The attribute of a cache the check made again that holds the function it
#: calls, which is not the one it wraps (see :meth:`_Copier.cache`).
_CALLS = "_lanky_calls"


def _counted(cache: Any, info: Any) -> Any:
    """``cache``, made again by the check, counting its hits and misses on from ``info``'s."""
    kind = type(cache)
    own = kind.cache_info(cache)
    offset = [info.hits - own.hits, info.misses - own.misses]

    def cache_info() -> Any:
        now = kind.cache_info(cache)
        return type(now)(now.hits + offset[0], now.misses + offset[1], now.maxsize, now.currsize)

    def cache_clear() -> None:
        kind.cache_clear(cache)
        offset[0] = offset[1] = 0

    # attributes of the object's own, which come before the methods of its type
    cache.cache_info = cache_info
    cache.cache_clear = cache_clear
    return cache


@functools.cache
def _cache_mark() -> Any:
    """What ``functools.lru_cache`` puts in a key between the positional and keyword arguments."""
    probe = functools.lru_cache(maxsize=None)(lambda **kwargs: None)
    probe(x=0)
    entries = _faithful_attr("_cache_entries", _cache_entries)(probe)
    if not entries or not isinstance(entries[0][0], tuple) or len(entries[0][0]) != 3:
        return None
    return entries[0][0][0]


def _cache_key(args: tuple[Any, ...], kwargs: dict[str, Any], typed: bool) -> Any:
    """The key ``functools.lru_cache`` keeps a call's result under, as CPython makes it."""
    if not typed and not kwargs:
        if len(args) == 1 and type(args[0]) in (int, str):
            return args[0]
        return args
    key = args
    if kwargs:
        key += (_cache_mark(), *itertools.chain.from_iterable(kwargs.items()))
    if typed:
        key += tuple(type(arg) for arg in (*args, *kwargs.values()))
    return key


def _cache_call(key: Any, typed: bool) -> tuple[tuple[Any, ...], dict[str, Any]] | None:
    """The call a cache's ``key`` was made of, its arguments and keywords; or ``None``."""
    if not isinstance(key, tuple):
        call: tuple[tuple[Any, ...], dict[str, Any]] = ((key,), {})
    else:
        mark = _cache_mark()
        at = next((k for k, item in enumerate(key) if item is mark), None)
        if at is None:
            if typed and len(key) % 2:
                return None
            call = (key[: len(key) // 2] if typed else key, {})
        else:
            args, rest = key[:at], key[at + 1 :]
            if typed:
                if (len(rest) - len(args)) % 3:
                    return None
                rest = rest[: 2 * ((len(rest) - len(args)) // 3)]
            names = rest[0::2]
            if len(rest) % 2 or not all(type(name) is str for name in names):
                return None
            call = (args, dict(zip(names, rest[1::2], strict=True)))
    made = _cache_key(*call, typed)
    if made is key:
        return call
    if (
        type(made) is not tuple
        or type(key) is not tuple
        or len(made) != len(key)
        or any(new is not old for new, old in zip(made, key, strict=True))
    ):
        return None
    return call


def _package_code(globals_: dict[str, Any]) -> bool:
    """An installed or editable Python package whose reached globals can be copied."""
    name, file = globals_.get("__name__"), globals_.get("__file__")
    return (
        isinstance(name, str) and name.split(".")[0] not in sys.stdlib_module_names
        and name.split(".")[0] != "lanky"
        and isinstance(file, str) and file.endswith((".py", ".pyc"))
    )


@functools.cache
def _reading_functions() -> frozenset[Any]:
    """Language operations whose context (symbolic or concrete) must be the active reading."""
    from lanky.cas import from_sympy
    from lanky.terms import conj, exp, imag, log, real, sqrt

    return frozenset((*BUILTIN_OVERRIDES.values(), conj, exp, imag, log, real, sqrt, from_sympy))


def _module_lookup(value: Any) -> bool:
    return value is sys.modules or value is importlib.import_module or value is builtins.__import__


class _Copier:
    """One copy of the part of the user's modules that a claim's annotations reach."""

    def __init__(
        self, copied: Callable[[dict[str, Any]], bool], kept: frozenset[int] = frozenset()
    ) -> None:
        self.copied = copied
        self.aliases: dict[int, dict] = {}
        self.kept = set(kept)
        self.worlds: dict[int, _World] = {}
        self.memo: dict[int, Any] = {}
        # the originals the memo is keyed by, kept alive so that no other
        # object takes an id of theirs while the copy is made
        self.originals: list[Any] = []
        self.left: list[Any] = []
        # Only the initial capture discovers packages. Subsequent draws copy its saved worlds.
        self.packages = False
        self.lookups: set[str] = set()
        self.library_modules: set[str] = set()
        self.items = 0
        self.elements = 0
        self.shared: list[str] = []
        self.codes: set[Any] = set()
        self.mutated = False

    # {{{ modules and names

    def world(self, globals_: Any, prefix: str | None = None) -> _World | None:
        """The copy of the module whose globals are ``globals_``, if it is copied."""
        if not isinstance(globals_, dict):
            return None
        globals_ = self.aliases.get(id(globals_), globals_)
        key = id(globals_)
        if key in self.worlds:
            return self.worlds[key]
        if not self.copied(globals_):
            if not (self.packages and _package_code(globals_)):
                return None
            self.library_modules.add(globals_["__name__"])
        name = globals_.get("__name__")
        name = name if isinstance(name, str) else "module"
        module = types.ModuleType(name)
        module.__dict__.update(globals_)
        world = _World(globals_, module, f"{name}." if prefix is None else prefix)
        self.worlds[key] = world
        self.originals.append(globals_)
        return world

    def reach(self, code: Any, world: _World, skip: frozenset[str] = frozenset()) -> None:
        """Copy into ``world`` each name of it that ``code`` reads, and what they reach."""
        reads = code_reads(code)
        if reads.dynamic:
            self.everything(world)
        chained = {chain[0] for chain in reads.chains}
        for name in reads.names:
            if name not in skip:
                if name == "__import__" and name not in world.source:
                    self.dynamic_lookup(builtins.__import__, f"{world.prefix}{name}")
                self.name(world, name, bare=name in reads.bare or name not in chained)
        for root, *attributes in reads.chains:
            if root not in skip and root in world.source:
                self.chain(world.source[root], attributes, world.prefix + root)
        for name in reads.imports:
            self.imported(world, name)

    def imported(self, world: _World, name: str) -> None:
        """Share a module of the user's that code imports where it runs: the import is not
        copied.
        """
        package = world.source.get("__package__")
        candidates = [name.lstrip(".")]
        if isinstance(package, str) and package:
            candidates.append(f"{package}.{name.lstrip('.')}")
        if self.packages and not any(candidate in sys.modules for candidate in candidates):
            root = name.lstrip(".").split(".")[0]
            if root and root != "lanky" and root not in sys.stdlib_module_names:
                self.shared.append(
                    f"{world.prefix}{name}, a module imported by a helper that was not loaded "
                    "when the claim was read"
                )
                return
        for candidate in candidates:
            module = sys.modules.get(candidate)
            if isinstance(module, types.ModuleType) and self.world(module.__dict__) is not None:
                if id(module) not in self.kept:
                    self.share(
                        module,
                        f"{world.prefix}{name}",
                        "a module of the user's that a function imports as it runs, "
                        "which reads the module as it is",
                    )

    def name(self, world: _World, name: str, bare: bool = True) -> None:
        """Copy one name of ``world``'s module, if it has it."""
        if name not in world.source:
            return
        value = world.source[name]
        if name in world.reached:
            if bare and isinstance(value, types.ModuleType):
                self.module(value, bare=True)
            return
        world.reached.add(name)
        world.target[name] = self.copy(value, world.prefix + name, bare=bare)

    def everything(self, world: _World) -> None:
        """Copy every name of ``world``'s module: code reads them by names it does not spell."""
        if world.everything:
            return
        world.everything = True
        if world.module.__name__ in self.library_modules and not self.spend(
            world.module, world.module.__name__, items=len(world.source)
        ):
            return
        for name in list(world.source):
            if not (name.startswith("__") and name.endswith("__")):
                self.name(world, name)

    def module(self, value: types.ModuleType, bare: bool) -> Any:
        """A module as the copy has it, following the reached names in Python packages."""
        world = self.world(value.__dict__)
        if world is None:
            return value
        if bare:
            self.everything(world)
        return world.module

    def chain(self, value: Any, attributes: Sequence[str], path: str) -> None:
        """Follow what code reads off a module or a class by name, ``helpers.TABLE`` say."""
        for attribute in attributes:
            if isinstance(value, types.ModuleType):
                world = self.world(value.__dict__)
                if world is not None:
                    if attribute not in world.source:
                        return
                    self.name(world, attribute, bare=False)
                    value, path = world.source[attribute], f"{path}.{attribute}"
                    continue
                held = value.__dict__.get(attribute, _NO_ATTRIBUTE)
                holder = f"the module {value.__name__}, which the check does not copy"
            elif isinstance(value, type):
                held = inspect.getattr_static(value, attribute, _NO_ATTRIBUTE)
                holder = f"the class {value.__qualname__}, and the check copies no class"
            else:
                return
            if held is _NO_ATTRIBUTE:
                return
            if isinstance(held, staticmethod | classmethod):
                held = held.__func__
            path = f"{path}.{attribute}"
            if isinstance(held, types.ModuleType | type):
                value = held
                continue
            if self.copy(held, path) is not held:
                self.share(held, path, f"read off {holder}")
            return

    # }}}

    # {{{ values

    def dynamic_lookup(self, value: Any, path: str) -> Any:
        self.lookups.add(path)
        return self.share(value, path, "a dynamic module lookup which can read live module state")

    def copy(self, value: Any, path: str, bare: bool = True) -> Any:
        """``value`` as the copy has it: copied, made again around copies, or as it is."""
        if _module_lookup(value):
            return self.dynamic_lookup(value, path)
        if isinstance(value, OpaqueFunction) and value.evaluator is not None:
            evaluator = self.copy(value.evaluator, f"{path}.evaluate")
            if evaluator is value.evaluator:
                return value
            self.mutated = True
            return value._with_frozen_evaluator(evaluator)
        if isinstance(value, types.ModuleType):
            return self.module(value, bare)
        if isinstance(value, type):
            return self.cls(value, path)
        if _unchanging(value):
            return value
        key = id(value)
        if key in self.memo:
            return self.memo[key]
        if key in self.kept:
            return value
        try:
            return self._copy(value, path)
        except Exception as exc:  # noqa: BLE001 - what cannot be copied is shared, saying why
            why = f"which could not be copied ({type(exc).__name__}: {exc})"
            return self.share(value, path, why)

    def cls(self, value: type, path: str) -> type:
        """A class as the copy has it: itself, shared where it is the user's and holds state."""
        if id(value) in self.memo:
            return value
        self.remember(value, value)
        for klass in value.__mro__:
            if not self.users_class(klass):
                continue
            held = [
                name
                for name, item in vars(klass).items()
                if name not in _CLASS_BOOKKEEPING and _class_state(item)
            ]
            if held:
                what = f"{len(held)} attributes" if len(held) > 1 else held[0]
                self.share(
                    value,
                    path,
                    f"a class of the user's that holds {what}, which the check does not copy, "
                    "and its instances and methods read as they are",
                )
                break
        return value

    def users_class(self, klass: type) -> bool:
        """Whether ``klass`` was defined in a copied module, the claim's or one beside it."""
        name = getattr(klass, "__module__", None)
        if not isinstance(name, str) or name in self.library_modules:
            return False
        module = sys.modules.get(name)
        if isinstance(module, types.ModuleType) and self.copied(module.__dict__):
            return True
        return any(
            world.source.get("__name__") == name and self.copied(world.source)
            for world in self.worlds.values()
        )

    def remember(self, original: Any, copy: Any) -> Any:
        """Record ``copy`` as the copy of ``original``, and return it."""
        self.memo[id(original)] = copy
        self.originals.append(original)
        return copy

    def share(self, value: Any, path: str, why: str) -> Any:
        """Leave ``value`` as it is, and say why it is not copied."""
        self.memo[id(value)] = value
        self.kept.add(id(value))
        self.left.append(value)
        self.shared.append(f"{path}, {why}")
        return value

    def spend(self, value: Any, path: str, items: int = 0, elements: int = 0) -> bool:
        """Count ``value``'s items and elements against the budget; share it past it."""
        copy_items = _faithful_attr("COPY_ITEMS", COPY_ITEMS)
        copy_elements = _faithful_attr("COPY_ELEMENTS", COPY_ELEMENTS)
        if self.items + items > copy_items:
            what = f"a {type(value).__name__} of {items} items"
            self.share(value, path, f"{what}, past the {copy_items} the check copies")
            return False
        if self.elements + elements > copy_elements:
            what = f"an array of {elements} elements"
            self.share(value, path, f"{what}, past the {copy_elements} the check copies")
            return False
        self.items += items
        self.elements += elements
        return True

    def _copy(self, value: Any, path: str) -> Any:
        """A copy of ``value``, which is neither unchanging nor copied yet (see :meth:`copy`)."""
        kind = type(value)
        inner = f"{path}[...]"
        if isinstance(value, types.FunctionType):
            return self.function(value, path)
        if kind in _MAPPINGS or kind is collections.defaultdict:
            if not self.spend(value, path, items=len(value)):
                return value
            self.mutated = True
            out = self.remember(value, kind())
            if kind is collections.defaultdict:
                out.default_factory = self.copy(value.default_factory, f"{path}.default_factory")
            for key, item in value.items():
                out[self.copy(key, inner)] = self.copy(item, inner)
            return out
        if kind in (list, set, collections.deque, bytearray):
            if not self.spend(value, path, items=len(value)):
                return value
            self.mutated = True
            if kind is bytearray:
                return self.remember(value, bytearray(value))
            if kind is collections.deque:
                out = self.remember(value, collections.deque(maxlen=value.maxlen))
            else:
                out = self.remember(value, kind())
            (out.update if kind is set else out.extend)(self.copy(item, inner) for item in value)
            return out
        if isinstance(value, tuple | frozenset):
            if not self.spend(value, path, items=len(value)):
                return value
            items = [self.copy(item, inner) for item in value]
            if all(new is old for new, old in zip(items, value, strict=True)):
                return self.remember(value, value)
            self.mutated = True
            if kind is tuple or kind is frozenset:
                return self.remember(value, kind(items))
            if isinstance(value, tuple) and hasattr(kind, "_make"):
                return self.remember(value, kind._make(items))
            return self.share(value, path, f"a {kind.__qualname__} that holds what needs a copy")
        if isinstance(value, numpy.ndarray):
            self.mutated = True
            return self.array(value, path)
        if isinstance(value, functools.partial) and kind is functools.partial:
            self.mutated = True
            out = functools.partial(
                self.copy(value.func, f"{path}.func"),
                *self.copy(value.args, f"{path}.args"),
                **self.copy(value.keywords, f"{path}.keywords"),
            )
            return self.remember(value, out)
        if isinstance(value, _CACHED):
            wrapped = self.copy(value.__wrapped__, path)
            if wrapped is value.__wrapped__:
                return value
            self.mutated = True
            return self.cache(value, wrapped, path)
        if isinstance(value, types.MethodType):
            owner = self.copy(value.__self__, path)
            function = self.copy(value.__func__, path)
            if owner is value.__self__ and function is value.__func__:
                return value
            self.mutated = True
            return self.remember(value, types.MethodType(function, owner))
        if isinstance(value, types.BuiltinMethodType | types.MethodWrapperType):
            owner = getattr(value, "__self__", None)
            if owner is None or isinstance(owner, types.ModuleType | type):
                return value
            copied = self.copy(owner, path)
            if copied is owner:
                return value
            self.mutated = True
            return self.remember(value, getattr(copied, value.__name__))
        return self.share(
            value,
            path,
            f"an object of type {kind.__qualname__}, whose state the check does not copy",
        )

    def cache(self, value: Any, wrapped: Any, path: str) -> Any:
        """A function behind ``functools.lru_cache`` made again around ``wrapped``, entries and
        all.
        """
        info = value.cache_info()
        held = info.currsize
        parameters = value.cache_parameters()
        if not held:
            out = self.remember(value, functools.lru_cache(**parameters)(wrapped))
            self.cache_attributes(value, out, path)
            return _counted(out, info)
        entries = _faithful_attr("_cache_entries", _cache_entries)(value)
        calls = [] if entries is not None else None
        for key, result in entries or ():
            call = _cache_call(key, parameters["typed"])
            if call is None:
                calls = None
                break
            calls.append((call, result))
        if calls is None:
            return self.share(
                value,
                path,
                f"a function behind functools.lru_cache whose cache holds {held} entries, "
                "which the check could not read",
            )
        answers: list[Any] = []

        def answer(*args: Any, **kwargs: Any) -> Any:
            return answers.pop() if answers else wrapped(*args, **kwargs)

        out = self.remember(value, functools.lru_cache(**parameters)(answer))
        functools.update_wrapper(out, wrapped)
        self.cache_attributes(value, out, path)
        setattr(out, _CALLS, answer)
        for (args, kwargs), result in calls:
            # the rerun calls the copy with copies of what the original was
            # called with, a function of the user's say, so its keys are made
            # of the copies
            where = f"an entry of the cache of {path}"
            args = self.copy(args, where)
            kwargs = {name: self.copy(item, where) for name, item in kwargs.items()}
            answers.append(self.copy(result, where))
            out(*args, **kwargs)
        if answers or out.cache_info().currsize != held:
            raise RuntimeError("the entries of the cache did not go in as they were")
        return _counted(out, info)

    def cache_attributes(self, value: Any, out: Any, path: str) -> None:
        """Give ``out``, made again from the cache ``value``, copies of what was set on
        ``value``.
        """
        own = {"__wrapped__", _CALLS, "cache_info", "cache_clear"}
        for name, item in vars(value).items():
            if name in own:
                continue
            if name in functools.WRAPPER_ASSIGNMENTS and item is getattr(
                value.__wrapped__, name, _ABSENT
            ):
                continue
            setattr(out, name, self.copy(item, f"{path}.{name}"))

    def array(self, value: numpy.ndarray, path: str) -> Any:
        """A numpy array as the copy has it: copied, a view made again over the copy it views."""
        base = value
        while isinstance(base.base, numpy.ndarray):
            base = base.base
        if base is value:
            objects = value.dtype == object
            if not self.spend(value, path, items=value.size if objects else 0, elements=value.size):
                return value
            if not objects:
                return self.remember(value, value.copy())
            out = self.remember(value, numpy.empty_like(value))
            for index, item in numpy.ndenumerate(value):
                out[index] = self.copy(item, f"{path}[...]")
            return out
        if (
            value.dtype == object
            or base.dtype == object
            or type(value) is not numpy.ndarray
            or not base.flags.c_contiguous
        ):
            return self.share(
                value, path, "a view of another array, which the check cannot make again"
            )
        copied = self.copy(base, f"the array {path} views")
        if copied is base:
            return self.share(value, path, "a view of an array the check does not copy")
        offset = value.__array_interface__["data"][0] - base.__array_interface__["data"][0]
        view = numpy.ndarray(
            value.shape, value.dtype, buffer=copied, offset=offset, strides=value.strides
        )
        if not value.flags.writeable:
            view.flags.writeable = False
        return self.remember(value, view)

    def function(self, value: types.FunctionType, path: str) -> Any:
        """A function as the copy has it."""
        if value in _reading_functions():
            return value
        world = self.world(value.__globals__)
        closure = value.__closure__ or ()
        if world is None and not any(self._closes_over_ours(cell) for cell in closure):
            return value
        self.mutated = True
        code = value.__code__
        cells: list[Any] = []
        pending: list[tuple[str, Any, Any]] = []
        for variable, cell in zip(code.co_freevars, closure, strict=True):
            if id(cell) in self.memo:
                cells.append(self.memo[id(cell)])
                continue
            new = self.remember(cell, types.CellType())
            cells.append(new)
            pending.append((variable, cell, new))
        globals_ = world.target if world is not None else value.__globals__
        if world is not None:
            self.codes.add(code)
        out = types.FunctionType(code, globals_, value.__name__, None, tuple(cells) or None)
        self.remember(value, out)
        out.__qualname__ = value.__qualname__
        out.__module__ = value.__module__
        out.__doc__ = value.__doc__
        try:
            out.__annotations__ = value.__annotations__
        except Exception:  # noqa: BLE001 - annotations that do not evaluate are left out
            pass
        out.__defaults__ = self.copy(value.__defaults__, f"a default of {value.__qualname__}")
        out.__kwdefaults__ = self.copy(value.__kwdefaults__, f"a default of {value.__qualname__}")
        out.__dict__.update(self.copy(value.__dict__, f"an attribute of {value.__qualname__}"))
        reads = code_reads(code)
        chained = {chain[0] for chain in reads.free_chains}
        for variable, cell, new in pending:
            try:
                contents = cell.cell_contents
            except ValueError:  # an empty cell stays empty
                continue
            bare = variable in reads.free_bare or variable not in chained
            new.cell_contents = self.copy(
                contents, f"{variable}, which {value.__qualname__} closes over", bare=bare
            )
        for variable, *attributes in reads.free_chains:
            if variable in code.co_freevars:
                cell = closure[code.co_freevars.index(variable)]
                try:
                    contents = cell.cell_contents
                except ValueError:
                    continue
                self.chain(contents, attributes, variable)
        if world is not None:
            self.reach(code, world)
        return out

    def _closes_over_ours(self, cell: Any) -> bool:
        """Whether ``cell`` holds a function of a copied module."""
        try:
            contents = cell.cell_contents
        except ValueError:
            return False
        return (
            isinstance(contents, types.FunctionType)
            and self.world(contents.__globals__) is not None
        )

    # }}}


@dataclass(frozen=True, eq=False)
class Snapshot:
    """The user's modules as a claim's annotations reach them, copied when lanky read the claim."""

    namespace: dict[str, Any]
    shared: tuple[str, ...] = ()
    codes: tuple[Any, ...] = ()
    watched: frozenset[Any] = frozenset()
    roots: tuple[Path, ...] = ()
    library_modules: frozenset[str] = frozenset()
    lookups: tuple[str, ...] = ()
    skip: frozenset[str] = frozenset()
    worlds: frozenset[int] = frozenset()
    kept: frozenset[int] = frozenset()
    held: tuple[Any, ...] = ()
    local_functions: tuple[Any, ...] = ()
    aliases: dict[int, dict] = field(default_factory=dict, repr=False)
    immutable: bool = False

    def __reduce__(self) -> Any:
        # A spawned worker has different object addresses. Save the actual world
        # of every captured module and closure, retaining shared cells and tables.
        modules = [value for value in self.held if isinstance(value, types.ModuleType)
                   and id(value.__dict__) in self.worlds]
        worlds = [module.__dict__ for module in modules]
        where = {id(world): i for i, world in enumerate(worlds)}
        functions = [(fn, where[id(fn.__globals__)]) for fn in self.local_functions]
        kept = [value for value in self.held if id(value) in self.kept]
        state = {name: value for name, value in vars(self).items()
                 if name not in ("worlds", "kept", "local_functions", "aliases")}
        return _restored_snapshot, (state, worlds, modules, functions, kept)

    def fresh(self) -> dict[str, Any]:
        """A copy for one draw: the module's globals, with what is reached copied again."""
        return self.fresh_copy()[0]

    def fresh_copy(self) -> tuple[dict[str, Any], tuple[str, ...]]:
        """Return a fresh copy of the module globals for one draw and any newly shared items."""
        if self.immutable:
            return dict(self.namespace), ()
        copier = _Copier(lambda globals_: id(globals_) in self.worlds, self.kept)
        copier.library_modules.update(self.library_modules)
        copier.aliases = self.aliases
        world = copier.world(self.namespace, "")
        if world is None:
            return dict(self.namespace), ()
        for code in self.codes:
            copier.reach(code, world, self.skip)
        return world.target, tuple(dict.fromkeys(copier.shared))


def _restored_snapshot(
    state: dict, worlds: list[dict], modules: list[Any], functions: list, kept: list
) -> Snapshot:
    # cloudpickle reconstructs a module and a function's globals by value.
    # Route both aliases to their single original dictionary for every fresh draw.
    aliases = {id(module.__dict__): world for module, world in zip(modules, worlds, strict=True)}
    aliases.update({id(fn.__globals__): worlds[i] for fn, i in functions})
    return Snapshot(
        **state, worlds=frozenset(map(id, worlds)), kept=frozenset(map(id, kept)),
        local_functions=tuple(fn for fn, _ in functions), aliases=aliases,
    )


def _annotation_codes(fn: Any) -> tuple[Any, ...]:
    """The annotations of ``fn`` that are sources, compiled as lanky compiles them to read them."""
    try:
        raw = inspect.get_annotations(fn, eval_str=False)
    except Exception:  # noqa: BLE001 - the reading says what is wrong with them
        return ()
    codes = []
    for annotation in raw.values():
        if isinstance(annotation, str):
            try:
                codes.append(compile(annotation.lstrip(" \t"), "<string>", "eval"))
            except (SyntaxError, ValueError):
                continue
    return tuple(codes)


def capture(fn: Any, bound: Iterable[str] = ()) -> Snapshot:
    """The :class:`Snapshot` of what ``fn``'s annotations reach, as it is now."""
    live = getattr(fn, "__globals__", None)
    if not isinstance(live, dict):
        return Snapshot({})
    try:
        code = getattr(fn, "__code__", None)
        roots = _roots(code.co_filename) if code is not None else ()
        copier = _Copier(lambda globals_: globals_ is live or _users(globals_, roots))
        copier.packages = True
        world = copier.world(live, "")
        assert world is not None
        codes = _annotation_codes(fn)
        skip = frozenset(inspect.signature(fn).parameters).union(bound)
        for annotation in codes:
            copier.reach(annotation, world, skip)
    except Exception as exc:  # noqa: BLE001 - a snapshot that could not be taken says why
        return Snapshot(
            dict(live),
            shared=(f"the module, which could not be copied ({type(exc).__name__}: {exc})",),
        )
    worlds = tuple(copier.worlds.values())
    world_ids = frozenset(id(each.target) for each in worlds)
    immutable = (
        not copier.mutated
        and not copier.shared
        and not copier.kept
        and len(worlds) == 1
        and not worlds[0].everything
    )
    return Snapshot(
        world.target,
        shared=tuple(dict.fromkeys(copier.shared)),
        codes=codes,
        skip=skip,
        worlds=world_ids,
        local_functions=tuple(
            fn for fn in copier.memo.values()
            if isinstance(fn, types.FunctionType) and id(fn.__globals__) in world_ids
        ),
        library_modules=frozenset(copier.library_modules),
        lookups=tuple(sorted(copier.lookups)),
        kept=frozenset(copier.kept),
        held=(*(each.module for each in worlds), *copier.left),
        watched=frozenset(copier.codes),
        roots=roots,
        immutable=immutable,
    )


# }}}
