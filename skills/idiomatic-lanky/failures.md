# Read a failed check

Find the message, then do what the right column says. `lanky explain FILE` prints the same failures with the source line and both sides of the goal worked out.

## The claim is false

```console
$ lanky check heat.py
no_new_maximum is false: it breaks at left = 1, u = -7/3, right = 2 and r = 4/3.
```

Put the numbers into the formula yourself. Then decide which of these it is:

- The formula is wrong. Fix it.
- The problem has a condition that you left out. Add it with a name, and say where it comes from.
- The claim is false. Then that is the answer. Report it with the numbers.

Lanky may end the line with a repair, as in `Add n > 0: then it is true at all 200 points tried here.` It found a condition that makes the counterexample go away. Only you can say whether the problem has that condition.

## A step of the proof is false

```console
$ lanky check --no-lean offsets.py
offsets_not_negative is not proved: a step of its proof is false (offsets.py:20). At r = 1, n = 3: the left side is 3, the right side 0.
```

The step at that line does not hold at those numbers. The claim may still be true. Fix the step.

## A step of the proof does not follow

```console
$ lanky check offsets.py
offsets_not_negative holds: Lean proved it, but not by the proof written here: a step of its proof does not follow (offsets.py:20).
```

The step is true at the numbers tried, and the facts in its `by(...)` do not give it. Here the case `r > 0` named `step[r - 1]` and forgot the claim at `r - 1`. The check exits 1, even where Lean proved the claim in another way. `lanky check --table offsets.py` says what each fact gives, what is left over, and often the fact that is missing. This needs Lean.

## A step is left open

```console
$ lanky check --no-lean offsets.py
offsets_not_negative is not proved: its proof is left open at offsets.py:20.
```

The line has `by(...)` with the three dots. Below this the check prints what the line is to show and the facts you can name there. Put those facts in place of the dots. The line it offers to start from is a guess: here it leaves out the claim at the row before. If you cannot close the step, leave the dots and report the goal as printed.

## Nothing settled it

| The line says | Why | What to do |
| --- | --- | --- |
| `is not settled (heat.py:6): m is not defined.` | A name in the claim is no parameter. | Fix the spelling, or make it a parameter. |
| `is not settled: nothing here could prove it or try it.` | No value could be tried. Often `0 < x & x < 1` without parentheses, which Python reads as `0 < (x & x) < 1`. | Write `(0 < x) & (x < 1)`. Else ask `lanky check --table` for the reason. |
| `is not proved: no input tried here meets its conditions.` | The conditions contradict each other, or no draw was lucky. | Find one set of values that meets them, by hand. If there is none, the claim says nothing. |
| `is not settled: it rests on gauss, which is not proved here.` | The claim uses another one. | Prove that one first. |

These four exit 0. Do not read them as a pass.

With Lean, the third may become `says nothing: no input meets its conditions.`, and the check exits 1: Lean showed that the conditions contradict each other. Fix the conditions.

## The file does not load

| The message says | What to do |
| --- | --- |
| `Python read this def before Lanky could.` | Put `from __future__ import annotations` at the top. |
| `the truth value of the symbolic proposition ... is undefined` | The annotation has `and`, `or`, `not` or `a if b else c`. Use `&`, `\|`, `~`, or a condition in the `if` of a `for`. |
| `the claim calls itself in its own proof` | Put the variable in the `for` of the conclusion, and name the claim at an earlier point: `name.conclusion[n - 1]`. |
