"""Bounded reconstruction of named equality steps for an external proposal.

The caller supplies the actual rewrite semantics. A path is a recipe to check,
and confers no ledger status. No equality engine is required to replay it.
"""

from collections import deque
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Derivation[State, Rule]:
    result: State
    steps: tuple[Rule, ...]


def derive[State, Rule, Key: Hashable](
    source: State,
    target: Key,
    rules: Sequence[Rule],
    *,
    key: Callable[[State], Key],
    apply: Callable[[State, Rule], State | None],
    depth: int = 3,
    attempts: int = 64,
) -> Derivation[State, Rule] | None:
    """Find a shortest directed path to a structural key in caller rule order.

    Include all facts relevant to future applicability in the key. Each call
    to apply spends one attempt, even a refusal (None) or a cycle. Unexpected
    exceptions propagate. Neither failure nor exhaustion establishes inequality.
    States must be persistent so that siblings can share their parent.
    """
    if depth < 0 or attempts < 0:
        raise ValueError("depth and attempts must be nonnegative")
    first = key(source)
    start = Derivation(source, ())
    if first == target:
        return start
    seen = {first}
    queue = deque([start])
    while queue:
        path = queue.popleft()
        if len(path.steps) >= depth:
            continue
        for rule in rules:
            if not attempts:
                return None
            attempts -= 1
            result = apply(path.result, rule)
            if result is None:
                continue
            identity = key(result)
            if identity in seen:
                continue
            seen.add(identity)
            child = Derivation(result, (*path.steps, rule))
            if identity == target:
                return child
            queue.append(child)
    return None
