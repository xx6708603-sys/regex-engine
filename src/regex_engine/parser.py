"""Recursive-descent parser turning a pattern string into an AST.

Supported syntax
----------------
- Literal characters (any character without special meaning)
- ``.``            any character except newline
- ``[abc]``        character class, ``[^abc]`` negated class,
  ``[a-z]`` ranges; escapes such as ``[\\d.]`` work inside classes
- Escapes: ``\\d \\w \\s \\D \\W \\S``, ``\\n \\t \\r \\f \\v \\a``,
  and escaped literals such as ``\\\\``, ``\\.``, ``\\*``
- Quantifiers: ``*``, ``+``, ``?``, ``{m}``, ``{m,}``, ``{m,n}``,
  each optionally lazy (``*?``, ``+?``, ``??``, ``{m,n}?``)
- Groups: ``(...)`` capturing, ``(?:...)`` non-capturing
- Alternation: ``a|b``
- Anchors: ``^`` (start of string), ``$`` (end of string)

Backreferences (``\\1``), look-around, and word boundaries (``\\b``)
are intentionally unsupported: they cannot be evaluated in guaranteed
linear time by a Thompson NFA, so the parser rejects them with a
:class:`~regex_engine.errors.RegexError` carrying the position.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .errors import RegexError

# ---------------------------------------------------------------------------
# AST nodes
# ---------------------------------------------------------------------------


@dataclass
class Empty:
    """Matches the empty string."""


@dataclass
class Literal:
    char: str


@dataclass
class Dot:
    """Matches any single character except ``"\\n"``."""


@dataclass
class CharClass:
    """A ``[...]`` class or a category escape such as ``\\d``.

    ``items`` holds tuples of one of these shapes:

    - ``("char", c)``           a single character
    - ``("range", lo, hi)``     an inclusive character range
    - ``("cat", kind, neg)``    a category: ``kind`` in ``"dws"``,
      ``neg`` True for ``\\D``/``\\W``/``\\S``
    """

    items: list = field(default_factory=list)
    negated: bool = False

    def matches(self, ch: str) -> bool:
        hit = False
        for item in self.items:
            kind = item[0]
            if kind == "char":
                if ch == item[1]:
                    hit = True
                    break
            elif kind == "range":
                if item[1] <= ch <= item[2]:
                    hit = True
                    break
            else:  # "cat"
                if _category_matches(item[1], ch) != item[2]:
                    hit = True
                    break
        return hit != self.negated


def _category_matches(kind: str, ch: str) -> bool:
    if kind == "d":
        return ch.isdecimal()
    if kind == "w":
        return ch == "_" or ch.isalnum()
    return ch.isspace()  # "s"


@dataclass
class Concat:
    parts: list


@dataclass
class Alt:
    branches: list


@dataclass
class Repeat:
    child: object
    minimum: int
    maximum: int | None  # None means unbounded
    greedy: bool = True


@dataclass
class Group:
    index: int | None  # None for non-capturing groups
    child: object


@dataclass
class AnchorStart:
    pass


@dataclass
class AnchorEnd:
    pass


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

_SIMPLE_ESCAPES = {
    "n": "\n",
    "t": "\t",
    "r": "\r",
    "f": "\f",
    "v": "\v",
    "a": "\a",
}

_MAX_REPEAT = 10_000


class Parser:
    """Parse ``pattern`` into ``(ast, group_count)``."""

    def __init__(self, pattern: str):
        if not isinstance(pattern, str):
            raise TypeError("pattern must be a string")
        self.pattern = pattern
        self.pos = 0
        self.group_count = 0

    # -- helpers -----------------------------------------------------------

    def _error(self, msg: str, pos: int | None = None) -> RegexError:
        return RegexError(msg, self.pos if pos is None else pos, self.pattern)

    def _peek(self, offset: int = 0) -> str:
        i = self.pos + offset
        return self.pattern[i] if i < len(self.pattern) else ""

    def _advance(self) -> str:
        ch = self.pattern[self.pos]
        self.pos += 1
        return ch

    # -- entry point -------------------------------------------------------

    def parse(self):
        node = self._parse_alt()
        if self.pos < len(self.pattern):
            ch = self._peek()
            if ch == ")":
                raise self._error("unmatched ')'")
            raise self._error(f"unexpected character {ch!r}")
        return node, self.group_count

    # -- grammar -----------------------------------------------------------

    def _parse_alt(self):
        branches = [self._parse_concat()]
        while self._peek() == "|":
            self._advance()
            branches.append(self._parse_concat())
        if len(branches) == 1:
            return branches[0]
        return Alt(branches)

    def _parse_concat(self):
        parts = []
        while self.pos < len(self.pattern) and self._peek() not in "|)":
            parts.append(self._parse_repeat())
        if not parts:
            return Empty()
        if len(parts) == 1:
            return parts[0]
        return Concat(parts)

    def _brace_quantifier_ahead(self) -> bool:
        """True when the text at ``self.pos`` looks like a ``{...}``
        quantifier (valid or malformed), as opposed to a literal ``{``."""
        if self._peek() != "{":
            return False
        nxt = self._peek(1)
        return nxt.isdigit() or nxt == ","

    def _parse_repeat(self):
        atom = self._parse_atom()
        quantified = False
        while True:
            ch = self._peek()
            if ch in ("*", "+", "?"):
                if quantified:
                    raise self._error("multiple repeat")
                qpos = self.pos
                self._advance()
                if ch == "*":
                    minimum, maximum = 0, None
                elif ch == "+":
                    minimum, maximum = 1, None
                else:
                    minimum, maximum = 0, 1
                greedy = True
                if self._peek() == "?":
                    self._advance()
                    greedy = False
                atom = Repeat(atom, minimum, maximum, greedy)
                quantified = True
                _ = qpos
            elif self._brace_quantifier_ahead():
                if quantified:
                    raise self._error("multiple repeat")
                minimum, maximum = self._parse_brace_quantifier()
                greedy = True
                if self._peek() == "?":
                    self._advance()
                    greedy = False
                atom = Repeat(atom, minimum, maximum, greedy)
                quantified = True
            else:
                return atom

    def _parse_brace_quantifier(self) -> tuple[int, int | None]:
        start = self.pos
        self._advance()  # consume '{'
        lo_digits = self._read_digits()
        if self._peek() == "}":
            self._advance()
            if not lo_digits:
                raise self._error("missing repeat count in quantifier", start)
            value = int(lo_digits)
            self._check_repeat_size(value, start)
            return value, value
        if self._peek() != ",":
            raise self._error("malformed quantifier, expected ',' or '}'", start)
        self._advance()  # consume ','
        hi_digits = self._read_digits()
        if self._peek() != "}":
            raise self._error("malformed quantifier, expected '}'", start)
        self._advance()  # consume '}'
        if not lo_digits and not hi_digits:
            raise self._error("missing repeat count in quantifier", start)
        minimum = int(lo_digits) if lo_digits else 0
        maximum = int(hi_digits) if hi_digits else None
        self._check_repeat_size(minimum, start)
        if maximum is not None:
            self._check_repeat_size(maximum, start)
            if maximum < minimum:
                raise self._error(
                    f"invalid quantifier range {{{minimum},{maximum}}}: "
                    "minimum exceeds maximum",
                    start,
                )
        return minimum, maximum

    def _check_repeat_size(self, value: int, pos: int) -> None:
        if value > _MAX_REPEAT:
            raise self._error(
                f"repeat count {value} exceeds the maximum of {_MAX_REPEAT}", pos
            )

    def _read_digits(self) -> str:
        start = self.pos
        while self._peek().isdigit():
            self._advance()
        return self.pattern[start : self.pos]

    def _parse_atom(self):
        if self.pos >= len(self.pattern):
            raise self._error("unexpected end of pattern")
        ch = self._peek()
        if ch in ("*", "+", "?"):
            raise self._error(f"dangling quantifier {ch!r} with nothing to repeat")
        if ch == "{" and self._brace_quantifier_ahead():
            raise self._error("dangling quantifier with nothing to repeat")
        if ch == "(":
            return self._parse_group()
        if ch == "[":
            return self._parse_class()
        if ch == ".":
            self._advance()
            return Dot()
        if ch == "^":
            self._advance()
            return AnchorStart()
        if ch == "$":
            self._advance()
            return AnchorEnd()
        if ch == "\\":
            return self._parse_escape(in_class=False)
        # Anything else (including '{', '}', ']' outside a class) is literal.
        self._advance()
        return Literal(ch)

    def _parse_group(self):
        start = self.pos
        self._advance()  # consume '('
        index: int | None = None
        if self._peek() == "?":
            if self._peek(1) == ":":
                self._advance()
                self._advance()
            else:
                raise self._error(
                    "unsupported group syntax (only '(...)' and '(?:...)' "
                    "are supported)",
                    start,
                )
        else:
            self.group_count += 1
            index = self.group_count
        child = self._parse_alt()
        if self._peek() != ")":
            raise self._error("unclosed parenthesis", start)
        self._advance()  # consume ')'
        return Group(index, child)

    def _parse_escape(self, in_class: bool):
        start = self.pos
        self._advance()  # consume '\'
        if self.pos >= len(self.pattern):
            raise self._error("trailing backslash at end of pattern", start)
        ch = self._advance()
        if ch in "dws":
            return CharClass([("cat", ch, False)])
        if ch in "DWS":
            return CharClass([("cat", ch.lower(), True)])
        if ch in _SIMPLE_ESCAPES:
            return Literal(_SIMPLE_ESCAPES[ch])
        if ch in "123456789":
            raise self._error(
                f"backreference '\\{ch}' is not supported "
                "(backreferences cannot run in guaranteed linear time)",
                start,
            )
        if ch == "0":
            return Literal("\0")
        if ch in "bBAzZ":
            raise self._error(
                f"escape '\\{ch}' is not supported "
                "(word boundaries and \\A/\\z anchors are not implemented)",
                start,
            )
        # Any other escaped character stands for itself: \\ \. \* \[ \- ...
        return Literal(ch)

    # -- character classes ---------------------------------------------------

    def _parse_class_char(self):
        """Return ``("char", c)`` or ``("cat", kind, negated)``."""
        if self._peek() == "\\":
            node = self._parse_escape(in_class=True)
            if isinstance(node, CharClass):
                return node.items[0]
            return ("char", node.char)
        return ("char", self._advance())

    def _parse_class(self) -> CharClass:
        start = self.pos
        self._advance()  # consume '['
        negated = False
        if self._peek() == "^":
            negated = True
            self._advance()
        items: list = []
        first = True
        while True:
            if self.pos >= len(self.pattern):
                raise self._error("unterminated character class", start)
            if self._peek() == "]" and not first:
                self._advance()
                break
            first = False
            lo = self._parse_class_char()
            if lo[0] == "cat":
                if (
                    self._peek() == "-"
                    and self._peek(1) not in ("", "]")
                ):
                    raise self._error(
                        "bad character range: a category escape cannot "
                        "be a range endpoint"
                    )
                items.append(lo)
                continue
            # Possible range: 'a-z' ('-' is literal when last in class).
            if self._peek() == "-" and self._peek(1) not in ("", "]"):
                self._advance()  # consume '-'
                hi_pos = self.pos
                hi = self._parse_class_char()
                if hi[0] == "cat":
                    raise self._error(
                        "bad character range: a category escape cannot "
                        "be a range endpoint",
                        hi_pos,
                    )
                if hi[1] < lo[1]:
                    raise self._error(
                        f"invalid character range {lo[1]!r}-{hi[1]!r}: "
                        "range start exceeds range end",
                        hi_pos,
                    )
                items.append(("range", lo[1], hi[1]))
            else:
                items.append(lo)
        return CharClass(items, negated)
