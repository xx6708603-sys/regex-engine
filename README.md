# regex-engine

A linear-time regular expression engine in pure Python: Thompson NFA
construction plus Pike VM simulation, with capture groups and
Perl/Python-style leftmost-first semantics.

Backtracking engines (including Python's built-in `re`) can take
exponential time on patterns like `(a+)+$` matched against a long run
of `a`s followed by `b` — the classic "catastrophic backtracking"
blowup behind many ReDoS incidents. This engine simulates every NFA
thread in lockstep instead, so matching always finishes in
`O(len(text) * program_size)` time, while still reporting the same
matches and captures a backtracking engine would.

- **Zero dependencies**, Python 3.11+, MIT licensed.
- **Guaranteed linear time** — no backtracking, no exponential blowups.
- **Capture groups** with backtracking-compatible semantics, including
  nested groups, alternation branches, greedy/lazy quantifiers, and
  empty iterations of nullable repeats.
- **Familiar API** mirroring `re`: `compile`, `Pattern.match/search/
  fullmatch/finditer/findall`, `Match.group/groups/span`.
- **Precise errors**: malformed patterns raise `RegexError` with the
  pattern position.

## Installation

```bash
pip install regex-engine
```

Or from a checkout of this repository:

```bash
pip install .
```

No third-party packages are required. To run the tests or the demo
without installing, the package also works straight from the source
tree (`PYTHONPATH=src`).

## Quick start

```python
import regex_engine
from regex_engine import compile

date = compile(r"(\d{4})-(\d{2})-(\d{2})")
m = date.search("The release date is 2026-12-08, mark it down.")
print(m.group())    # '2026-12-08'
print(m.groups())   # ('2026', '12', '08')
print(m.span(1))    # (20, 24)

for hit in compile(r"(\w+)=(\S+)").finditer("user=alice status=ok"):
    print(hit.group(1), "->", hit.group(2))
```

## Example output

Real output of `python examples/demo.py` (the timing figure varies by
machine):

```text
== Basic matching ==
match:   '2026-12-08' at (20, 30)
groups:  year=2026 month=12 day=08

== finditer with groups ==
  user -> alice
  action -> login
  status -> ok

== Greedy vs lazy ==
greedy <.*>  on '<a><b><c>': '<a><b><c>'
lazy   <.*?> on '<a><b><c>': '<a>'

== Alternation priority and captures ==
match: 'dogs', group 1: 'dog'
(a)|(b) on 'b': groups=(None, 'b'), span(1)=(-1, -1)

== fullmatch and anchors ==
  'valid_name': ok
  '9lives': rejected
  'has space': rejected

== No catastrophic backtracking ==
(a+)+$ on 5000 a's + 'b': result=None, took 41.47 ms

== Error reporting ==
  '(abc': unclosed parenthesis at position 0
  'a{3,2}': invalid quantifier range {3,2}: minimum exceeds maximum at position 1
  '*oops': dangling quantifier '*' with nothing to repeat at position 0

regex_engine 0.1.0 demo complete.
```

## Syntax

| Syntax | Meaning |
| --- | --- |
| `abc` | Literal characters |
| `.` | Any character except newline |
| `[abc]` | Character class: any of `a`, `b`, `c` |
| `[^abc]` | Negated class: any character except `a`, `b`, `c` |
| `[a-z]` | Character range (ranges and single characters mix freely) |
| `[\d.]` | Escapes work inside classes; `]` first and `-` at an edge are literal |
| `\d` `\w` `\s` | Digit / word (`[A-Za-z0-9_]` plus Unicode alphanumerics) / whitespace |
| `\D` `\W` `\S` | Negated categories |
| `\n` `\t` `\r` `\f` `\v` `\a` | Control-character escapes |
| `\\` `\.` `\*` … | Any other escaped character stands for itself |
| `x*` | Zero or more (greedy) |
| `x+` | One or more (greedy) |
| `x?` | Zero or one (greedy) |
| `x{m}` `x{m,}` `x{m,n}` | Bounded repeats (`{m,n}` requires `m <= n`) |
| `x*?` `x+?` `x??` `x{m,n}?` | Lazy variants: prefer as few repetitions as possible |
| `(...)` | Capturing group (numbered left to right by opening parenthesis) |
| `(?:...)` | Non-capturing group |
| `a\|b` | Alternation; earlier branches are preferred |
| `^` | Start of string |
| `$` | End of string, or just before a trailing newline (as in Python's `re`) |

Notes and deliberate limitations:

- **No backreferences** (`\1`), **no look-around** (`(?=...)`), and
  **no word boundaries** (`\b`): these cannot be evaluated in
  guaranteed linear time by a Thompson NFA, so the parser rejects
  them with a `RegexError` instead of silently changing semantics.
- Quantifier counts are capped at 10,000 and the compiled program at
  100,000 instructions, so pathological patterns fail fast with a
  clear error rather than consuming unbounded memory.
- A `{` that does not start a quantifier (for example `a{b}`) is a
  literal, matching Python's behaviour.

## API

```python
import regex_engine

pattern = regex_engine.compile(r"(\w+)@(\w+)")   # -> Pattern
pattern.pattern          # the source pattern string
pattern.groups           # number of capturing groups

pattern.match(text)      # match anchored at the start (prefix allowed)
pattern.search(text)     # leftmost match anywhere
pattern.fullmatch(text)  # match must cover the whole string
pattern.finditer(text)   # iterator over non-overlapping matches
pattern.findall(text)    # list of strings / group tuples

m = pattern.search("mail me at alice@example")
m.group()                # whole match; m.group(1) for a group
m.group(1, 2)            # tuple of groups
m.groups()               # all groups; non-participating groups are None
m.groups(default="")     # ... or a default of your choice
m.span()                 # (start, end); m.span(1) for a group
m.start(), m.end()       # span endpoints
m[1]                     # same as m.group(1)
m.re, m.string           # the Pattern and the searched text
```

All matching methods accept an optional `pos` argument giving the
index to start from. `finditer` follows Python's empty-match
semantics: an empty match is yielded, then the scan retries at the
same position with empty matches forbidden there, so `|a` on `"a"`
yields `(0, 0)`, `(0, 1)`, `(1, 1)`.

Malformed patterns raise `regex_engine.RegexError` (also available as
`regex_engine.error`, mirroring `re.error`) with `.msg`, `.pos`, and
`.pattern` attributes:

```python
>>> regex_engine.compile("(abc")
RegexError: unclosed parenthesis at position 0
```

## Design

The engine is a three-stage pipeline, one module per stage:

1. **`parser.py`** — a recursive-descent parser producing an AST
   (`Literal`, `CharClass`, `Concat`, `Alt`, `Repeat`, `Group`, …).
   All syntax errors are detected here, with positions.
2. **`nfa.py`** — Thompson construction compiling the AST to a flat
   instruction program: `char`, `any`, `class`, `split`, `jmp`,
   `save` (capture slot), `assert_start`, `assert_end`, `fail`, and
   `match`. Bounded repeats `{m,n}` are expanded by replication.
3. **`engine.py`** — a Pike VM (Russ Cox, *Regular Expression
   Matching: the Virtual Machine Approach*) simulating all NFA
   threads in lockstep, one input character per step.

Why this is linear: at each input position, a per-step visited set
ensures each program counter enters the thread list at most once, so a
step costs `O(program_size)` and the whole match
`O(len(text) * program_size)`. Threads never rewind the input, so
there is nothing to blow up exponentially.

Why the semantics match backtracking engines: threads are kept in
priority order — the order a backtracker would try them. Greedy splits
prefer the loop body, lazy splits prefer the exit, alternation prefers
earlier branches. Each thread carries its own tuple of capture slots;
`save` instructions copy-and-update it. When a thread reaches `match`,
its captures are recorded and all lower-priority threads are
discarded, while higher-priority threads keep running and may replace
the recorded match with a preferred one. That is exactly
leftmost-first semantics.

Two subtleties get explicit treatment:

- **Empty iterations.** For a repeat whose body can match the empty
  string — `(a?)*b` — a backtracker runs one final empty iteration
  before leaving the loop, so the capture reflects it (`""` on
  `"ab"`), and that empty iteration outranks consuming iterations of
  the same loop at the same position (`(a?|b)*` on `"b"` matches
  `""`). The compiler appends an optional *empty-only* copy of the
  body after such loops (consuming instructions become `fail`, the
  epsilon structure and saves are kept), and the VM re-expands a
  star-loop split's exit branch when an empty iteration loops back to
  it. Together these reproduce the backtracking result, including
  nested cases like `((a?)*)*b`.
- **Search** injects a fresh start thread at each position (lowest
  priority) until a match is found, which yields the leftmost match
  in a single pass — no restart-per-position quadratic behaviour.

## Testing

The test suite uses only the standard library:

```bash
python -m unittest discover -s tests -v
```

It covers every syntax feature (classes, escapes, all quantifier
forms including `{m,n}` and lazy variants, groups, alternation,
anchors), capture correctness (nested groups, untaken alternation
branches, repeated and empty iterations), `finditer` empty-match
behaviour, error cases with positions, empty patterns and strings,
and linear-time behaviour on catastrophic patterns such as
`(a+)+$`, `(a|aa)+$`, and `([a-zA-Z]+)*$` against inputs of several
thousand characters. All 98 tests pass:

```text
Ran 98 tests in 0.143s

OK
```

## License

MIT — see [LICENSE](LICENSE). Copyright (c) 2026 Di Shao.
