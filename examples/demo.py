"""Demonstration of the regex_engine API.

Run from the repository root:

    python examples/demo.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import regex_engine
from regex_engine import RegexError, compile


def main() -> None:
    print("== Basic matching ==")
    date = compile(r"(\d{4})-(\d{2})-(\d{2})")
    m = date.search("The release date is 2026-12-08, mark it down.")
    print(f"match:   {m.group()!r} at {m.span()}")
    print(f"groups:  year={m.group(1)} month={m.group(2)} day={m.group(3)}")

    print()
    print("== finditer with groups ==")
    log_line = compile(r"(\w+)=(\S+)")
    for hit in log_line.finditer("user=alice action=login status=ok"):
        print(f"  {hit.group(1)} -> {hit.group(2)}")

    print()
    print("== Greedy vs lazy ==")
    text = "<a><b><c>"
    print(f"greedy <.*>  on {text!r}: {compile('<.*>').search(text).group()!r}")
    print(f"lazy   <.*?> on {text!r}: {compile('<.*?>').search(text).group()!r}")

    print()
    print("== Alternation priority and captures ==")
    m = compile("(cat|dog)s?").search("two dogs and a cat")
    print(f"match: {m.group()!r}, group 1: {m.group(1)!r}")
    m = compile("(a)|(b)").match("b")
    print(f"(a)|(b) on 'b': groups={m.groups()}, span(1)={m.span(1)}")

    print()
    print("== fullmatch and anchors ==")
    ident = compile(r"^[A-Za-z_]\w*$")
    for candidate in ("valid_name", "9lives", "has space"):
        print(f"  {candidate!r}: {'ok' if ident.fullmatch(candidate) else 'rejected'}")

    print()
    print("== No catastrophic backtracking ==")
    evil = compile("(a+)+$")
    text = "a" * 5000 + "b"
    start = time.perf_counter()
    result = evil.search(text)
    elapsed_ms = (time.perf_counter() - start) * 1000
    print(f"(a+)+$ on 5000 a's + 'b': result={result}, took {elapsed_ms:.2f} ms")

    print()
    print("== Error reporting ==")
    for bad in ("(abc", "a{3,2}", "*oops"):
        try:
            compile(bad)
        except RegexError as err:
            print(f"  {bad!r}: {err}")

    print()
    print(f"regex_engine {regex_engine.__version__} demo complete.")


if __name__ == "__main__":
    main()
