"""The source files a check reads, and whether they still say what it read.

Python keeps the compiled form of a module in ``__pycache__`` and takes it when the
file's size and time, in whole seconds, are the same. An edit within a second that
keeps the length, ``n + 1`` to ``n + 2``, is then not seen, and the check would answer
for the old text. So a check compiles the user's files from their text each time.

A check takes time, and a file can be edited while it runs. :func:`unchanged` reads the
files again at the end and refuses the answer where one of them differs.
"""

from __future__ import annotations

import contextlib
import hashlib
import linecache
import os
import sys
from collections.abc import Iterator
from importlib.machinery import ModuleSpec, PathFinder, SourceFileLoader
from pathlib import Path
from typing import Any

from lanky.ir.errors import PlainMistake

__all__ = ["SourceChanged", "SourceLoader", "unchanged"]


class SourceChanged(PlainMistake):
    """A file a check read is no longer the file it read."""


class SourceLoader(SourceFileLoader):
    """Compiles a module from its text, and remembers which text that was."""

    #: The digest of the text last compiled.
    digest: bytes | None = None

    def get_code(self, fullname: str) -> Any:
        """The module's code, compiled now: no ``.pyc`` is read or written."""
        path = self.get_filename(fullname)
        text = self.get_data(path)
        self.digest = hashlib.sha256(text).digest()
        # a proof's asserts are looked up in the text, which this process may
        # hold from an earlier check
        linecache.cache.pop(path, None)
        for loaded in _LOADING:
            loaded.append(self)
        return self.source_to_code(text, path)

    def has_changed(self) -> bool:
        """Whether the file is gone, or holds another text than the one compiled."""
        if self.digest is None:
            return False
        try:
            return hashlib.sha256(self.get_data(self.path)).digest() != self.digest
        except OSError:
            return True


#: For each :func:`unchanged` in force, the loaders that compiled a file within it.
_LOADING: list[list[SourceLoader]] = []


def _beside(file: str, roots: tuple[Path, ...]) -> bool:
    """Whether ``file`` is the user's: under ``roots``, itself or by the name it has there.

    A link beside the checked file is the user's too, wherever it leads.
    """
    from lanky.faithful.snapshot import _library_prefixes, _users_file

    if _users_file(file, roots):
        return True
    named = os.path.abspath(file)
    return not named.startswith(_library_prefixes()) and any(
        Path(named).is_relative_to(root) for root in roots
    )


class _FromText:
    """Finds the user's modules as Python does, and has :class:`SourceLoader` load them."""

    def __init__(self, roots: tuple[Path, ...]) -> None:
        self.roots = roots

    def find_spec(self, name: str, path: Any = None, target: Any = None) -> ModuleSpec | None:
        """The spec of a user's module; ``None`` leaves any other to Python."""
        if name.partition(".")[0] == "lanky":
            return None
        spec = PathFinder.find_spec(name, path, target)
        loader = spec.loader if spec is not None else None
        if type(loader) is not SourceFileLoader or not _beside(loader.path, self.roots):
            return None
        spec.loader = SourceLoader(loader.name, loader.path)
        return spec


@contextlib.contextmanager
def unchanged(path: str | os.PathLike[str]) -> Iterator[None]:
    """Compile the user's files from their text, and refuse the block if one changes.

    The user's files are ``path`` and the modules it imports from beside it.

    Raises:
        SourceChanged: At the start, where this process imported one of those modules
            in an earlier check and its file has changed since. At the end, where a
            file changed while the block ran.
    """
    from lanky.check import source_roots
    from lanky.faithful.snapshot import _library_prefixes

    # asked before the finder is in place: the first answer imports a module itself
    _library_prefixes()
    roots = source_roots(path)
    for module in list(sys.modules.values()):
        loader = getattr(getattr(module, "__spec__", None), "loader", None)
        if (
            isinstance(loader, SourceLoader)
            and _beside(loader.path, roots)
            and loader.has_changed()
        ):
            raise SourceChanged(
                f"{loader.path} has changed since this process imported it, so "
                f"{os.path.basename(path)} was not checked. Check it in a new process"
            )
    finder = _FromText(roots)
    loaded: list[SourceLoader] = []
    # just before Python's own, so that an import hook put in front stays in front
    place = sys.meta_path.index(PathFinder) if PathFinder in sys.meta_path else len(sys.meta_path)
    sys.meta_path.insert(place, finder)
    _LOADING.append(loaded)
    try:
        yield
    finally:
        with contextlib.suppress(ValueError):
            sys.meta_path.remove(finder)
        # by identity: two lists of loaders can be equal
        _LOADING[:] = [kept for kept in _LOADING if kept is not loaded]
    for loader in loaded:
        if loader.has_changed():
            raise SourceChanged(
                f"{loader.path} changed while {os.path.basename(path)} was checked, so "
                "there is no answer for it. Check it again"
            )
