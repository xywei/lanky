"""Mathlib mode: pinned Lake project setup and discovery for ``LANKY_LEAN_MATHLIB``."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

__all__ = [
    "ARCHIVES",
    "ARCHIVE_VARIABLE",
    "ENVIRONMENT_VARIABLE",
    "MATHLIB_REVISION",
    "PROJECT_FILES",
    "TEMPLATE",
    "TOOLCHAIN",
    "archive_directory",
    "build_key",
    "fetch_cache",
    "main",
    "problem",
    "project_directory",
    "revision",
    "write_project",
]

#: The environment variable that turns Mathlib mode on, by naming the project.
ENVIRONMENT_VARIABLE = "LANKY_LEAN_MATHLIB"

#: The directory the pinned project's files are shipped in, beside this package.
TEMPLATE = Path(__file__).resolve().parent.parent / "mathlib-project"

#: The files that make up the pinned project.
PROJECT_FILES = ("lakefile.toml", "lean-toolchain", "lake-manifest.json")

#: The Mathlib release the project requires, which is the tag of the Lean
#: release it is built for.
MATHLIB_REVISION = "v4.29.1"

#: The Lean toolchain the project, and so the REPL, runs on.
TOOLCHAIN = f"leanprover/lean4:{MATHLIB_REVISION}"

#: The variable Mathlib's cache tool reads for where to keep what it downloads.
ARCHIVE_VARIABLE = "MATHLIB_CACHE_DIR"

#: Where in a project the cache tool keeps what it downloads, when
#: :data:`ARCHIVE_VARIABLE` does not name a place (see :func:`archive_directory`).
ARCHIVES = Path(".lake") / "mathlib-cache"


def project_directory() -> str | None:
    """Return ``LANKY_LEAN_MATHLIB`` if set and non-empty, else ``None``."""
    return os.environ.get(ENVIRONMENT_VARIABLE) or None


def problem(directory: str | os.PathLike[str]) -> str | None:
    """Return why ``directory`` is not a ready Mathlib Lake project, or ``None``."""
    path = Path(directory).expanduser()
    fix = f"run `python -m lanky.mathlib {directory}` to set it up"
    if not path.is_dir():
        return f"{ENVIRONMENT_VARIABLE} names {directory}, which is not a directory; {fix}"
    if not (path / "lean-toolchain").is_file():
        return f"{directory} has no lean-toolchain, so it is not a Lake project; {fix}"
    if not (path / ".lake" / "packages" / "mathlib").is_dir():
        return f"{directory} has no Mathlib under .lake/packages; {fix}"
    return None


def toolchain(directory: str | os.PathLike[str]) -> str | None:
    """Return the Lean version tag from ``directory/lean-toolchain``, or ``None``."""
    path = Path(directory).expanduser() / "lean-toolchain"
    try:
        text = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return text.rsplit(":", 1)[-1] or None


def revision(directory: str | os.PathLike[str]) -> str | None:
    """Return the Mathlib ``tag (commit)`` pinned by ``lake-manifest.json``, or ``None``."""
    manifest = Path(directory).expanduser() / "lake-manifest.json"
    try:
        packages = json.loads(manifest.read_text(encoding="utf-8")).get("packages", ())
    except (OSError, ValueError, AttributeError):
        return None
    for package in packages:
        if isinstance(package, dict) and package.get("name") == "mathlib":
            tag, commit = package.get("inputRev"), package.get("rev")
            if tag and commit:
                return f"{tag} ({commit})"
            return tag or commit
    return None


def build_key(directory: str | os.PathLike[str]) -> str | None:
    """Return what Lean's answers in this project depend on, or ``None`` if it is not pinned.

    That is the toolchain, the Mathlib revision and the build. Lake's trace of ``Mathlib``
    changes when a module under it is changed and built again, a lemma of it included.
    """
    path = Path(directory).expanduser()
    version, commit = toolchain(path), revision(path)
    if not version or not commit:
        return None
    try:
        named = (path / "lean-toolchain").read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if ":" in named and not named.startswith("leanprover/lean4:"):
        version = named  # another Lean can carry the same version number
    key = f"{version}+mathlib@{commit}"
    library = path / ".lake" / "packages" / "mathlib" / ".lake" / "build" / "lib"
    for trace in (library / "lean" / "Mathlib.trace", library / "Mathlib.trace"):
        try:
            return f"{key}+build@{hashlib.sha256(trace.read_bytes()).hexdigest()[:16]}"
        except OSError:
            continue
    return key


def write_project(directory: str | os.PathLike[str]) -> Path:
    """Copy the pinned Lake template files into ``directory``, creating it if needed."""
    path = Path(directory).expanduser()
    path.mkdir(parents=True, exist_ok=True)
    for name in PROJECT_FILES:
        shutil.copyfile(TEMPLATE / name, path / name)
    return path


def _absolute(path: str | os.PathLike[str]) -> Path:
    return Path(os.path.abspath(Path(path).expanduser()))


def archive_directory(directory: str | os.PathLike[str]) -> Path:
    """Return the absolute cache-archive directory (``MATHLIB_CACHE_DIR`` or project-local)."""
    chosen = os.environ.get(ARCHIVE_VARIABLE)
    if chosen:
        return _absolute(chosen)
    return _absolute(directory) / ARCHIVES


def fetch_cache(directory: str | os.PathLike[str], lake: str = "lake") -> int:
    """Run ``lake exe cache get`` in ``directory`` and return its exit code."""
    environment = dict(os.environ)
    environment[ARCHIVE_VARIABLE] = str(archive_directory(directory))
    try:
        return subprocess.run(
            [lake, "exe", "cache", "get"],
            cwd=_absolute(directory),
            env=environment,
            check=False,
        ).returncode
    except FileNotFoundError:
        print(f"{lake} is not on PATH: install elan and the {TOOLCHAIN} toolchain first")
        return 127


def _size(path: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += (Path(root) / name).stat().st_size
            except OSError:
                continue
    return total


def _archives_line(directory: Path) -> str:
    archives = archive_directory(directory)
    size = f"{_size(archives) / 1e6:.0f} MB"
    if archives.resolve().is_relative_to(directory.resolve()):
        return (
            f"Mathlib's packed downloads ({size}) are in {archives}, inside the "
            "project: deleting the project deletes them"
        )
    return (
        f"Mathlib's packed downloads ({size}) are in {archives}, which "
        f"{ARCHIVE_VARIABLE} names, outside the project: delete them there when done"
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entry point ``python -m lanky.mathlib DIR``: write project files and fetch cache."""
    parser = argparse.ArgumentParser(
        prog="python -m lanky.mathlib",
        description=(
            "Set up the Lake project lanky's Lean oracle imports Mathlib from: "
            f"Mathlib {MATHLIB_REVISION} on {TOOLCHAIN}, pinned."
        ),
    )
    parser.add_argument("directory", help="where to put the project (created if missing)")
    parser.add_argument(
        "--no-fetch",
        action="store_true",
        help="only write the project files; do not run `lake exe cache get`",
    )
    parser.add_argument("--lake", default="lake", help="the lake executable to run")
    args = parser.parse_args(argv)
    # absolute before anything runs in the project, and in the line to export
    path = write_project(_absolute(args.directory))
    print(f"wrote the pinned Mathlib project ({MATHLIB_REVISION}) to {path}", flush=True)
    if args.no_fetch:
        return 0
    code = fetch_cache(path, args.lake)
    if code != 0:
        print(f"`lake exe cache get` exited with {code}")
        return code
    reason = problem(path)
    if reason is not None:
        print(reason)
        return 1
    print(_archives_line(path))
    print(f"ready: export {ENVIRONMENT_VARIABLE}={path}")
    return 0
