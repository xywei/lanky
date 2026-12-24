"""From Mathlib's theorems to raw Lanky claims, each proved by Lean from its theorem.

    lake env lean extract.lean                       # writes theorems.jsonl
    python importer.py write theorems.jsonl OUT      # writes OUT/check_*.lean and the counts
    python importer.py read OUT                      # reads what Lean said, writes the report
    python importer.py raw OUT                       # writes raw_claims.py and raw_claims.json

``--today`` keeps to the functions Lanky has now. Without it sine, cosine and pi are
added here, inside this tool only, to see what they would bring.
"""

from __future__ import annotations

import argparse
import ast
import collections
import itertools
import json
import math
import re
from pathlib import Path

import translate as tr

import lanky
import lanky.lean as lean
import lanky.terms as terms
from lanky.lean import UnsupportedTerm, claim_statement


def teach_sin_cos_pi() -> dict:
    """Let this process, and no other, say ``sin``, ``cos`` and ``pi``."""
    terms.ELEMENTARY_FUNCTIONS = (*terms.ELEMENTARY_FUNCTIONS, "sin", "cos", "pi")
    lean._ELEMENTARY |= {"sin": ("Real.sin", "Complex.sin"), "cos": ("Real.cos", "Complex.cos")}
    plain = lean._render_elementary

    def render(expr, outer, types):
        if expr.function == "pi":
            return lean.global_name("Real.pi")
        return plain(expr, outer, types)

    value = terms.elementary_value
    terms.elementary_value = lambda f, x: math.pi if f == "pi" else value(f, x)
    lean._render_elementary = render
    return {"sin": terms._elementary("sin"), "cos": terms._elementary("cos"),
            "pi": terms.Elementary("pi", 0)}


def namespace(extra: dict) -> dict:
    """The names a generated page imports."""
    words = "Complex Fin Fn Int Nat Real claim exp has_sum log sqrt conj real imag".split()
    return {word: getattr(lanky, word) for word in words} | extra | {"__name__": "from_mathlib"}


def read_claim(source: str, extra: dict):
    """The claim as Lanky reads it from its Python source."""
    scope = namespace(extra)
    # as in a file that starts with ``from __future__ import annotations``
    code = compile("from __future__ import annotations\n" + source, "<generated>", "exec")
    before = set(scope)
    exec(code, scope)
    (name,) = set(scope) - before - {"__builtins__", "annotations"}
    return scope[name]


#: Inputs to try a claim at: some of each sign, zero, and the ends of common ranges.
POINTS = {
    "Real": [-7.3, -3.0, -1.0, -0.4, 0.0, 0.3, 1.0, 1.9, 3.1, 8.2],
    "Int": [-3, -1, 0, 1, 2],
    "Nat": [0, 1, 2, 3],
    "Complex": [0j, 1 + 0.5j, -2 + 1j, -1 + 0j],
}


def no_value_at(source: str, extra: dict) -> dict | None:
    """An input the claim allows and Python has no value at, or ``None``.

    Mathlib gives ``log(0)``, ``sqrt(-1)`` and ``1 / 0`` the value 0, so it can say
    ``log(0) == 0``. A reader of Python would call that wrong.
    """
    term = read_claim(source, extra).fact().term
    binders = term.binders if type(term) is terms.Forall else ()
    body, guard = (term.body, term.guard) if binders else (term, None)
    kinds = [str(sort) for _, sort in binders]
    if any(kind not in POINTS for kind in kinds) or " for " in source:
        return None
    for point in itertools.product(*(POINTS[kind] for kind in kinds)):
        at = {var.name: x for (var, _), x in zip(binders, point, strict=True)}
        try:
            if guard is None or terms.evaluate(guard, at):
                terms.evaluate(body, at)
        except (terms.UndefinedValue, ZeroDivisionError):
            return at
    return None


def script(theorem: str, claim: tr.Claim) -> str:
    """The proof: the theorem at the claim's own parameters, and small changes of form."""
    lines = []
    naturals = [n for kind, n, sort in claim.arguments if kind != "fact" and sort == "Nat"]
    for name in naturals:
        lines.append(f"obtain ⟨{name}, rfl⟩ := Int.eq_ofNat_of_zero_le ‹0 ≤ {name}›")
    if naturals:
        lines.append("try simp only [Int.toNat_natCast] at *")
    call, after = f"@_root_.{theorem}", ""
    for kind, name, sort in claim.arguments:
        if kind == "fact":
            ways = "exact {0} | exact_mod_cast {0} | simpa using {0} | linarith"
            sides = [f"(by first | {ways.format(n)})" for n in name]
            call += " " + (sides[0] if len(sides) == 1 else f"⟨{', '.join(sides)}⟩")
        elif kind == "at":
            after = f"{after} {name}"
        elif sort.startswith("Fn[Nat"):
            call += f" (fun k : ℕ => {name} (k : ℤ))"
        else:
            call += f" {name}"
    if after:
        call = f"congrFun ({call}){after}"
    lines.append(f"have key := {call}")
    lines.append("first")
    ways = [
        "exact key", "exact propext key", "exact_mod_cast key", "exact_mod_cast propext key",
        "exact key.symm", "exact propext (eq_comm.trans key)",
        "simpa using key", "simpa only [ge_iff_le, gt_iff_lt, one_div] using key",
        "(simp only [eq_iff_iff]; simpa using key)",
        "(simp only [eq_iff_iff]; simpa [eq_comm] using key)",
        "(convert key using 3 <;> push_cast <;> ring)",
        "(convert key using 2 <;> push_cast <;> ring)",
        "(simp only [eq_iff_iff]; convert key using 3 <;> push_cast <;> ring_nf)",
        "(simp only [eq_iff_iff]; convert key using 4 <;> push_cast <;> ring_nf)",
        "(push_cast at key ⊢; linarith)", "(norm_num at key ⊢; linarith)",
        "(norm_num at key ⊢; exact key)", "(ring_nf at key ⊢; exact key)",
        "(field_simp at key ⊢; linarith)",
        "(simp only [or_assoc, and_assoc]; exact propext key)",
        "(norm_cast at key ⊢; ring_nf at key ⊢; exact_mod_cast key)",
        "(convert key using 1 <;> push_cast <;> ring_nf)",
        # "x == pi + 2 * k * pi" from "pi + k * (2 * pi) = x"
        ("(rw [eq_iff_iff, key]; constructor <;> rintro ⟨k, h⟩ <;> refine ⟨k, ?_⟩ <;> "
         "first | (rw [← h]; push_cast; ring) | (rw [h]; push_cast; ring))"),
        "(obtain ⟨a, h⟩ := key; exact ⟨a, h.symm⟩)",
        # a sum over 0 .. n - 1 is over whole numbers in Mathlib, over integers in Lanky
        ("(have ends : ∀ (m : ℕ) (g : ℤ → ℝ), ∑ i ∈ Finset.Ico (0 : ℤ) m, g i "
         "= ∑ i ∈ Finset.range m, g i := by { intro m g; symm; "
         "refine Finset.sum_nbij' (fun i => (i : ℤ)) Int.toNat ?_ ?_ ?_ ?_ ?_ <;> intro i h <;> "
         "first | rfl | (simp only [Finset.mem_range, Finset.mem_Ico] at h ⊢; omega) }; "
         "simp only [ends]; norm_cast at key ⊢ <;> "
         "simp only [Int.toNat_natCast] at key ⊢ <;> first | exact key | simpa using key)"),
    ]
    lines += [f"  | ({way}; done)" for way in ways]
    return "\n".join(lines)


def write(theorems: Path, out: Path, today: bool, all_files: bool) -> None:
    """Translate every theorem, and write Lean files that check the ones that fit."""
    out.mkdir(parents=True, exist_ok=True)
    functions = dict(tr.TODAY) if today else tr.TODAY | tr.ADDED
    extra = {} if today else teach_sin_cos_pi()
    records, checks, used, said = [], [], collections.Counter(), {}
    entries = [json.loads(line) for line in theorems.read_text().splitlines()]
    # a theorem about real numbers names the claim, its complex twin repeats it
    entries.sort(key=lambda e: (e["theorem"].startswith("Complex"),
                                any(b["type"] == "Nat" for b in e["binders"]),
                                len(e["theorem"]), e["theorem"]))
    for entry in entries:
        if not entry["home"] and not all_files:
            continue
        record = {k: entry.get(k) for k in ("theorem", "module", "home", "text", "doc")}
        records.append(record)
        if "error" in entry:
            record |= {"stage": "gap", "gaps": ["unreadable"], "raw": []}
            continue
        claim = tr.translate(entry, functions)
        record |= {"gaps": sorted(claim.gaps), "raw": sorted(claim.raw)}
        if claim.gaps:
            record["stage"] = "gap"
            continue
        # the same claim again, or for whole numbers n >= 0 what holds for every integer
        kinds = [text.replace("Nat", "Int") for _, text in claim.parameters]
        same = json.dumps([sorted(kinds), claim.goal])
        if same in said:
            record["repeats"] = said[same]
        said.setdefault(same, entry["theorem"])
        if used[claim.name] and "repeats" not in record:
            # say what it is written in, or what is assumed, before falling back on a number
            free = (n for n in tr.longer_names(entry, claim, functions) if not used[n])
            claim.name = next(free, claim.name)
        used[claim.name] += 1
        if used[claim.name] > 1:
            claim.name += f"_{used[claim.name]}"
        claim.source = tr.layout(claim)
        record["source"] = claim.source
        record["name"] = claim.name
        try:
            fact = read_claim(claim.source, extra).fact()
            statement = claim_statement(fact, True)
        except (UnsupportedTerm, Exception) as refusal:  # noqa: BLE001
            record |= {"stage": "refused", "why": f"{type(refusal).__name__}: {refusal}"}
            continue
        record |= {"stage": "stated", "lean": statement.proposition,
                   "side": [c.proposition for c in statement.side_conditions]}
        left, _, right = statement.goal.partition(" = ")
        if left == right:
            # a real number seen as a complex one: Lanky has no such step, so nothing is left
            record["stage"] = "says nothing"
            continue
        proof = script(entry["theorem"], claim)
        record["proof"] = proof
        number = len(records) - 1
        body = "\n".join("  " + row for row in proof.splitlines())
        head = f"theorem T{number} {statement.parameters} : {statement.goal} := by"
        # the check names the theorem, so a claim proved without it still shows its source
        checks.append(f"set_option autoImplicit false in\nset_option maxHeartbeats 400000 in\n"
                      f"{head}\n{body}\n#print axioms T{number}\n")
    (out / "records.json").write_text(json.dumps(records, indent=1, ensure_ascii=False))
    for old in out.glob("check_*.lean"):
        old.unlink()
    size = 150
    for k in range(0, len(checks), size):
        text = "import Mathlib\n\n" + "\n".join(checks[k : k + size])
        (out / f"check_{k // size}.lean").write_text(text)
    print(collections.Counter(r["stage"] for r in records), len(records))


def read(out: Path) -> None:
    """Add Lean's verdicts to the records and print the counts."""
    records = json.loads((out / "records.json").read_text())
    good = {"propext", "Classical.choice", "Quot.sound"}
    seen: dict[int, bool] = {}
    for log in out.glob("check_*.log"):
        text = re.sub(r"\s+", " ", log.read_text())
        for number, axioms in re.findall(r"'T(\d+)' depends on axioms: \[([^\]]*)\]", text):
            seen[int(number)] = set(axioms.split(", ")) <= good
        for number in re.findall(r"'T(\d+)' does not depend on any axioms", text):
            seen[int(number)] = True
        # an error anywhere in a proof refuses it, whatever Lean kept of it
        owner = 0
        for row, line in enumerate(log.with_suffix(".lean").read_text().splitlines(), 1):
            if found := re.match(r"theorem T(\d+)", line):
                owner = int(found[1])
            if row in {int(n) for n in re.findall(r"\.lean:(\d+):\d+: error", text)}:
                seen[owner] = False
    for number, record in enumerate(records):
        if record["stage"] in ("stated", "accepted", "not proved"):
            record["stage"] = "accepted" if seen.get(number) else "not proved"
    (out / "records.json").write_text(json.dumps(records, indent=1, ensure_ascii=False))
    report(records)


def _says(source: str) -> str:
    """What a claim says, whatever its name, its variables' names and the sides of ``==``."""
    (written,) = ast.parse(source).body
    names = {a.arg: f"v{k}" for k, a in enumerate(written.args.args)}
    for node in ast.walk(written.returns):
        if isinstance(node, ast.comprehension):
            names.setdefault(node.target.id, f"v{len(names)}")

    class Plain(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.Name:
            return ast.Name(names.get(node.id, node.id), node.ctx)

        def visit_Compare(self, node: ast.Compare) -> ast.Compare:
            self.generic_visit(node)
            if len(node.ops) == 1 and isinstance(node.ops[0], ast.Eq | ast.NotEq):
                left, right = sorted((node.left, *node.comparators), key=ast.dump)
                return ast.Compare(left, node.ops, [right])
            return node

    parts = [*(a.annotation for a in written.args.args), written.returns]
    return " ".join(ast.dump(Plain().visit(part)) for part in parts)


def complex_twins(once: list[dict]) -> list[dict]:
    """The claims about complex numbers that are also there for real ones, word for word."""
    real = {_says(r["source"]) for r in once if "Complex" not in r["source"]}
    return [r for r in once if "Complex" in r["source"]
            and _says(r["source"].replace("Complex", "Real")) in real]


def report(records: list[dict]) -> None:
    """The counts, and what is missing by how many theorems it blocks."""
    total = len(records)
    stages = collections.Counter(r["stage"] for r in records)
    print(f"looked at {total}")
    fits = sum(n for stage, n in stages.items() if stage in ("accepted", "not proved"))
    once = [r for r in records if r["stage"] == "accepted" and "repeats" not in r]
    print(f"accepted, no exact repeats: {len(once)} ({len(once) / total:.1%})")
    left = len(once) - len(complex_twins(once))
    print(f"and no complex version of a real claim: {left} ({left / total:.1%})")
    print(f"fits {fits} ({fits / total:.1%}), accepted {stages['accepted']}"
          f" ({stages['accepted'] / total:.1%})", dict(stages))
    blocks = collections.Counter(g for r in records for g in r["gaps"])
    alone = collections.Counter(r["gaps"][0] for r in records if len(r["gaps"]) == 1)
    print(f"\n{'missing':58} blocks  alone")
    for gap, n in blocks.most_common(45):
        print(f"{gap:58} {n:6} {alone[gap]:6}")
    print("\nin the best order to add, the share that would fit")
    have: set[str] = set()
    waiting = [set(r["gaps"]) for r in records if r["gaps"]]
    for _ in range(12):
        left = [g - have for g in waiting]
        gain = collections.Counter(next(iter(g)) for g in left if len(g) == 1)
        if not gain:
            break
        best, n = gain.most_common(1)[0]
        have.add(best)
        fits += n
        print(f"  + {best:55} +{n:4}  {fits / total:.1%}")


#: What the raw output says about itself.
RAW = """\
Raw output of importer.py, for whoever picks and names facts. This is not a page to read.

Claims from Mathlib's theorems, with no edit by hand. A program made
the names. Some say less than the claim: a condition may be missing from the name. Read the
claim, not the name, and give a fact a name by hand before it goes into ``lanky.known``.
"""


def raw(out: Path) -> None:
    """Write the accepted claims, each once, as one Python file, with the proofs beside it.

    A person has to choose from it and to name what is kept.

    A claim with no value in Python at an input it allows is left out.
    """
    records = json.loads((out / "records.json").read_text())
    once = [r for r in records if r["stage"] == "accepted" and "repeats" not in r]
    extra = teach_sin_cos_pi()
    kept = [r for r in once if no_value_at(r["source"], extra) is None]
    print(f"{len(once) - len(kept)} of {len(once)} have no value in Python at an input they allow")
    body = "\n\n".join(r["source"].strip() for r in kept)
    words = "Complex Fn Fin Int Nat Real conj cos exp has_sum imag log pi real sin sqrt".split()
    used = sorted(w for w in words if re.search(rf"\b{w}\b", body))
    (out / "raw_claims.py").write_text(
        f'"""{RAW}"""\n\n'
        "from __future__ import annotations\n\n"
        f"from lanky import {', '.join(['claim', *used])}\n\n\n" + body.replace("\n\n@", "\n\n\n@")
        + "\n")
    proofs = {r["name"]: {"theorem": r["theorem"], "proof": r["proof"]} for r in kept}
    (out / "raw_claims.json").write_text(json.dumps(proofs, indent=1, ensure_ascii=False) + "\n")
    print(f"{len(kept)} claims")


def main() -> None:
    """Run one step."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["write", "read", "raw"])
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--today", action="store_true")
    parser.add_argument("--all", action="store_true", help="every file, not only the home files")
    options = parser.parse_args()
    if options.step == "write":
        write(*options.paths, today=options.today, all_files=options.all)
    elif options.step == "read":
        read(*options.paths)
    else:
        raw(*options.paths)


if __name__ == "__main__":
    main()
