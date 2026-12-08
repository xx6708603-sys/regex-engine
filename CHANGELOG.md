# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-08

### Added

- Thompson NFA construction compiling patterns to a flat instruction
  program (`char`, `any`, `class`, `split`, `jmp`, `save`,
  `assert_start`, `assert_end`, `fail`, `match`).
- Pike VM simulation with per-thread capture slots, giving
  Perl/Python-style leftmost-first match semantics (greedy and lazy
  quantifiers, alternation priority) in guaranteed
  `O(len(text) * program_size)` time — no backtracking, so patterns
  such as `(a+)+$` cannot blow up exponentially.
- Empty-iteration guard semantics for unbounded repeats of nullable
  bodies: a final empty iteration still applies its captures and
  outranks competing consuming iterations, matching backtracking
  engines on cases like `(a?)*b`, `(a?|b)*`, and `(?:|b)+`.
- Pattern syntax: literals, `.`, character classes (`[abc]`,
  `[^abc]`, `[a-z]`, escapes inside classes), escapes (`\d \w \s
  \D \W \S`, `\n \t \r \f \v \a`, escaped literals), quantifiers
  (`*`, `+`, `?`, `{m}`, `{m,}`, `{m,n}`, each optionally lazy),
  capturing and non-capturing groups, alternation, and the `^` / `$`
  anchors (`$` also matches just before a trailing newline, as in
  Python's `re`).
- Public API mirroring `re`: `compile()` returning a `Pattern` with
  `match`, `search`, `fullmatch`, `finditer`, and `findall`; `Match`
  objects with `group`, `groups`, `span`, `start`, `end`, and
  indexing. `finditer` reproduces Python's empty-match semantics (an
  empty match is followed by a retry at the same position with empty
  matches forbidden there).
- `RegexError` exceptions carrying the pattern position for malformed
  patterns: unclosed parentheses, dangling or repeated quantifiers,
  invalid quantifier ranges, unterminated character classes, invalid
  class ranges, and trailing backslashes. Backreferences, look-around,
  and word boundaries are rejected explicitly because they cannot run
  in guaranteed linear time.
- Zero runtime dependencies; Python 3.11+.
- Test suite of 98 `unittest` cases covering syntax, captures,
  anchors, errors, empty patterns/strings, and linear-time behaviour
  on catastrophic-backtracking patterns, plus a runnable demo in
  `examples/demo.py`.
