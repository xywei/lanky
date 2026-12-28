"""Families over ``Nat``/``Int`` for native runs, populated by solving defining hypotheses."""

from __future__ import annotations

import heapq
import random
from collections import defaultdict, deque
from collections.abc import Iterator, Mapping
from fractions import Fraction
from typing import Any

from lanky.proofs.native import ExactInt, _Budget, _domain_range, _Spent, exact
from lanky.terms import Comparison, LogicalAnd

__all__ = [
    "EXTENT",
    "FILLED_CANDIDATES",
    "FILLED_DRAWS",
    "Grid",
    "filled_draws",
    "over_the_naturals",
]

EXTENT = 14
FILLED_DRAWS = 8
FILLED_CANDIDATES = 50_000


class _Unknown(BaseException):  # noqa: N818 - internal signal bypassing evaluator handlers
    def __init__(self, cell: tuple[Grid, tuple[int, ...]]) -> None:
        super().__init__(cell[1])
        self.cell = cell


class Unfillable(Exception):  # noqa: N818 - internal signal caught in filled_draws
    """Raised when a family or hypothesis cannot be populated by cell-wise solving."""


class _Row:
    def __init__(self, grid: Grid, given: tuple[Any, ...]) -> None:
        self.grid = grid
        self.given = given

    def __getitem__(self, index: Any) -> Any:
        more = index if isinstance(index, tuple) else (index,)
        return self.grid[(*self.given, *more)]

    def __call__(self, *indices: Any) -> Any:
        return self[indices]

    def __repr__(self) -> str:
        return f"{self.grid.name}[{', '.join(map(str, self.given))}]"


class Grid:
    """Lazy finite grid approximating a family over ``Nat``/``Int`` during native proof runs."""

    def __init__(
        self,
        name: str,
        axes: tuple[range, ...],
        entries: Any,
        rng: random.Random,
        context: Mapping[str, Any],
    ) -> None:
        self.name = name
        self.axes = axes
        self.entries = entries
        self.cells: dict[tuple[int, ...], Any] = {}
        self.probe: dict[tuple[int, ...], Any] = {}
        self.lazy = False
        self.rng = rng
        self.context = context

    def draw(self) -> Any:
        """Sample a single entry value from ``self.entries``."""
        from lanky.testing import sample_value

        return exact(sample_value(self.entries, self.rng, dict(self.context)))

    def _key(self, indices: tuple[Any, ...]) -> tuple[int, ...]:
        from lanky.terms import Undecided

        key = tuple(int(index) for index in indices)
        for index, axis in zip(key, self.axes, strict=True):
            if index not in axis:
                raise Undecided(
                    f"{self.name} is read at {', '.join(map(str, key))}, past the cells "
                    "the native run fills"
                )
        return key

    def value(self, indices: tuple[Any, ...]) -> Any:
        """Return the value at ``indices``, drawing lazily once filled or raising ``_Unknown``."""
        key = self._key(indices)
        if key in self.probe:
            return self.probe[key]
        if key in self.cells:
            return self.cells[key]
        if self.lazy:
            self.cells[key] = self.draw()
            return self.cells[key]
        raise _Unknown((self, key))

    def __getitem__(self, index: Any) -> Any:
        indices = index if isinstance(index, tuple) else (index,)
        if len(indices) < len(self.axes):
            return _Row(self, indices)
        if len(indices) > len(self.axes):
            raise TypeError(
                f"{self.name} is applied at {len(indices)} indices and has {len(self.axes)}"
            )
        return self.value(indices)

    def __call__(self, *indices: Any) -> Any:
        return self[indices]

    def __repr__(self) -> str:
        return f"<{self.name}, filled over {len(self.cells)} cells>"


def over_the_naturals(sort: Any) -> bool:
    """Whether ``sort`` is a family indexed by ``Nat`` or ``Int``."""
    from lanky.prelude import FnType, Sort

    return isinstance(sort, FnType) and any(
        isinstance(domain, Sort) and domain.name in ("Nat", "Int") for domain in sort.indices
    )


def _axes(sort: Any, context: Mapping[str, Any]) -> tuple[range, ...]:
    from lanky.prelude import Refined

    if sort._chain(through_refinements=False) != sort._chain(through_refinements=True):
        raise Unfillable(f"a row of {sort} is refined")
    axes: list[range] = []
    for domain in sort.indices:
        if isinstance(domain, Refined):
            raise Unfillable(f"{sort} has a refined index")
        try:
            _base, _props, values = _domain_range(domain, context, EXTENT, -EXTENT, EXTENT)
        except TypeError as exc:
            raise Unfillable(f"{sort} has an index over {domain}") from exc
        axes.append(values)
    return tuple(axes)


def _points(
    binders: tuple[tuple[Any, Any], ...], scope: dict[str, Any], budget: _Budget
) -> Iterator[dict]:
    if not binders:
        yield scope
        return
    (var, domain), rest = binders[0], binders[1:]
    try:
        _base, props, values = _domain_range(domain, scope, EXTENT, -EXTENT, EXTENT)
    except TypeError as exc:
        raise Unfillable(f"a hypothesis quantifies over {domain}") from exc
    for value in values:
        budget.spend()
        point = {**scope, var.name: ExactInt(value)}
        if props and not all(_holds(prop, point) for prop in props):
            continue
        yield from _points(rest, point, budget)


def _holds(prop: Any, scope: Mapping[str, Any]) -> bool:
    from lanky.terms import evaluate

    try:
        return evaluate(prop, dict(scope)) is True
    except _Unknown as exc:
        raise Unfillable("a guard reads a family being filled") from exc
    except Exception:  # noqa: BLE001 - unreadable guard skips point
        return False


def _instances(
    prop: Any, scope: dict[str, Any], budget: _Budget
) -> Iterator[tuple[Any, dict[str, Any]]]:
    from lanky.terms import Forall

    if isinstance(prop, LogicalAnd):
        for child in prop.children:
            yield from _instances(child, scope, budget)
    elif isinstance(prop, Forall):
        for point in _points(prop.binders, scope, budget):
            if prop.guard is not None and not _holds(prop.guard, point):
                continue
            yield from _instances(prop.body, point, budget)
    else:
        yield prop, scope


_NO_ANSWER = object()


class _Filling:
    def __init__(self, instances: list[tuple[Any, dict[str, Any]]], order: dict[Grid, int]):
        self.instances = instances
        self.order = order
        self.done = [False] * len(instances)
        self.waiting: dict[tuple[Grid, tuple[int, ...]], list[int]] = defaultdict(list)
        self.heap: list[tuple[int, tuple[int, ...], int]] = []
        self.grids = {index: grid for grid, index in order.items()}
        self.queue: deque[int] = deque(range(len(instances)))

    def run(self) -> bool:
        while True:
            while self.queue:
                k = self.queue.popleft()
                if not self.done[k] and not self._examine(k):
                    return False
            cell = self._next_open_cell()
            if cell is None:
                return True
            grid, key = cell
            self._set(grid, key, grid.draw())

    def _next_open_cell(self) -> tuple[Grid, tuple[int, ...]] | None:
        while self.heap:
            index, key, _ = heapq.heappop(self.heap)
            grid = self.grids[index]
            if key not in grid.cells and any(
                not self.done[k] for k in self.waiting.get((grid, key), ())
            ):
                return grid, key
        return None

    def _wait(self, cell: tuple[Grid, tuple[int, ...]], k: int) -> None:
        if cell not in self.waiting:
            grid, key = cell
            heapq.heappush(self.heap, (self.order[grid], key, len(self.heap)))
        self.waiting[cell].append(k)

    def _set(self, grid: Grid, key: tuple[int, ...], value: Any) -> None:
        grid.cells[key] = value
        self.queue.extend(self.waiting.pop((grid, key), ()))

    def _unknown_cells(self, k: int) -> tuple[list[tuple[Grid, tuple[int, ...]]], Any]:
        from lanky.terms import Undecided, evaluate

        prop, scope = self.instances[k]
        found: list[tuple[Grid, tuple[int, ...]]] = []
        try:
            while True:
                try:
                    return found, evaluate(prop, scope)
                except _Unknown as unknown:
                    grid, key = unknown.cell
                    found.append(unknown.cell)
                    grid.probe[key] = 1
                except Undecided:
                    raise
                except Exception:  # noqa: BLE001 - point has no answer at these values
                    return found, _NO_ANSWER
        finally:
            for grid, key in found:
                grid.probe.pop(key, None)

    def _examine(self, k: int) -> bool:
        from lanky.terms import Undecided

        try:
            found, truth = self._unknown_cells(k)
        except Undecided:
            self.done[k] = True
            return True
        if not found:
            self.done[k] = True
            return truth is True
        if len(found) == 1:
            solved = self._solve(k, found[0])
            if solved is not None:
                grid, key = found[0]
                if not _in_sort(solved, grid):
                    return False
                self._set(grid, key, solved)
                self.queue.append(k)
                return True
        for cell in found:
            self._wait(cell, k)
        return True

    def _solve(self, k: int, cell: tuple[Grid, tuple[int, ...]]) -> Any:
        from lanky.terms import evaluate

        prop, scope = self.instances[k]
        if not isinstance(prop, Comparison) or prop.operator != "==":
            return None
        grid, key = cell

        def at(x: Any, term: Any) -> Any:
            grid.probe[key] = x
            try:
                return evaluate(term, scope)
            finally:
                grid.probe.pop(key, None)

        try:
            probes = (ExactInt(1), ExactInt(2), ExactInt(3))
            f1, f2, f3 = (at(x, prop.left) - at(x, prop.right) for x in probes)
            slope = f2 - f1
            if (f3 - f2 == slope) is not True or (slope == 0) is not False:
                return None
            value = 1 - f1 / slope
            if isinstance(value, Fraction) and value.denominator == 1:
                value = ExactInt(value.numerator)
            holds = at(value, prop)
        except Exception:  # noqa: BLE001 - unsolvable equation is checked later
            return None
        return value if holds is True else None


def _in_sort(value: Any, grid: Grid) -> bool:
    from lanky.testing import in_sort

    try:
        return in_sort(value, grid.entries, dict(grid.context)) is True
    except Exception:  # noqa: BLE001 - uncheckable sort is rejected
        return False


def _fill(
    families: list[tuple[str, Any]],
    defining: list[Any],
    context: dict[str, Any],
    rng: random.Random,
) -> dict[str, Grid] | None:
    grids = {
        name: Grid(name, _axes(sort, context), sort.entries, rng, context)
        for name, sort in families
    }
    scope = {**context, **grids}
    budget = _Budget(FILLED_CANDIDATES)
    try:
        instances = [found for prop in defining for found in _instances(prop, scope, budget)]
    except _Spent:
        return None
    filling = _Filling(instances, {grid: idx for idx, grid in enumerate(grids.values())})
    if not filling.run():
        return None
    for grid in grids.values():
        grid.lazy = True
    return grids


def filled_draws(theorem: Any, samples: int = FILLED_DRAWS, seed: int = 0) -> list[dict]:
    """Return draws for ``theorem`` with ``Nat``/``Int``-indexed families filled from hypotheses."""
    from lanky.terms import exact_reading, free_names
    from lanky.testing import valid_draws

    families = [(name, sort) for name, sort in theorem.variables if over_the_naturals(sort)]
    if not families:
        return []
    names = {name for name, _ in families}
    others = [(name, sort) for name, sort in theorem.variables if name not in names]
    props = [prop for _name, prop in theorem.hypotheses]
    plain = [prop for prop in props if not free_names(prop) & names]
    defining = [prop for prop in props if free_names(prop) & names]
    rng = random.Random(seed)
    out: list[dict] = []
    try:
        with exact_reading():
            for context in valid_draws(others, plain, samples * 4, seed):
                grids = _fill(families, defining, dict(context), rng)
                if grids is not None:
                    out.append({**context, **grids})
                if len(out) >= samples:
                    break
    except (Unfillable, Exception):  # noqa: BLE001 - unfillable statement runs no proof
        return []
    return out
