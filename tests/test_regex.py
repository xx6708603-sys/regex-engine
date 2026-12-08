"""Unit tests for regex_engine.

Run with either of:

    python -m unittest discover -s tests -v
    python -m pytest tests/          (if pytest is installed)

The suite covers every syntax feature, capture-group semantics
(including nested groups, alternation branches, and empty iterations
of nullable repeats), finditer behaviour, malformed-pattern errors
with positions, and the linear-time guarantee on patterns that are
catastrophic for backtracking engines.
"""

import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import regex_engine
from regex_engine import RegexError, compile


class TestLiteralsAndDot(unittest.TestCase):
    def test_literal_match(self):
        self.assertEqual(compile("abc").match("abc").group(), "abc")

    def test_literal_prefix_match(self):
        m = compile("abc").match("abcdef")
        self.assertEqual(m.span(), (0, 3))

    def test_literal_no_match(self):
        self.assertIsNone(compile("abc").match("abd"))

    def test_match_is_anchored_at_start(self):
        self.assertIsNone(compile("bc").match("abc"))
        self.assertEqual(compile("bc").search("abc").span(), (1, 3))

    def test_dot_matches_any_except_newline(self):
        self.assertEqual(compile("a.c").match("abc").group(), "abc")
        self.assertEqual(compile("a.c").match("a c").group(), "a c")
        self.assertIsNone(compile("a.c").match("a\nc"))

    def test_dot_needs_a_character(self):
        self.assertIsNone(compile(".").match(""))

    def test_literal_braces_and_brackets(self):
        # '{' not starting a quantifier, '}' and ']' are literals.
        self.assertEqual(compile("a{b}").match("a{b}").group(), "a{b}")
        self.assertEqual(compile("]").match("]").group(), "]")


class TestCharacterClasses(unittest.TestCase):
    def test_simple_class(self):
        p = compile("[abc]+")
        self.assertEqual(p.fullmatch("cab").group(), "cab")
        self.assertIsNone(p.fullmatch("cabd"))

    def test_negated_class(self):
        p = compile("[^0-9]+")
        self.assertEqual(p.fullmatch("abc").group(), "abc")
        self.assertIsNone(p.fullmatch("ab1"))

    def test_range(self):
        self.assertEqual(compile("[a-z]+").fullmatch("hello").group(), "hello")
        self.assertEqual(compile("[0-9a-f]+").fullmatch("09af").group(), "09af")
        self.assertIsNone(compile("[a-z]+").fullmatch("Hello"))

    def test_class_with_escapes(self):
        self.assertEqual(compile(r"[\d.]+").fullmatch("3.14").group(), "3.14")
        self.assertEqual(compile(r"[\w-]+").fullmatch("a-b_1").group(), "a-b_1")

    def test_negated_category_inside_class(self):
        self.assertEqual(compile(r"[\D]+").fullmatch("abc").group(), "abc")
        self.assertIsNone(compile(r"[\D]+").fullmatch("ab1"))

    def test_bracket_as_first_character_is_literal(self):
        self.assertEqual(compile("[]a]+").fullmatch("]a]").group(), "]a]")

    def test_hyphen_at_edges_is_literal(self):
        self.assertEqual(compile("[a-]+").fullmatch("a-a").group(), "a-a")
        self.assertEqual(compile("[-a]+").fullmatch("-a-").group(), "-a-")

    def test_caret_not_first_is_literal(self):
        self.assertEqual(compile("[a^]+").fullmatch("a^a").group(), "a^a")


class TestEscapes(unittest.TestCase):
    def test_digit(self):
        self.assertEqual(compile(r"\d+").search("ab123cd").group(), "123")
        self.assertIsNone(compile(r"\d").match("a"))

    def test_non_digit(self):
        self.assertEqual(compile(r"\D+").search("12ab34").group(), "ab")

    def test_word(self):
        self.assertEqual(compile(r"\w+").search("  hi_1 !").group(), "hi_1")

    def test_non_word(self):
        self.assertEqual(compile(r"\W+").search("ab  cd").group(), "  ")

    def test_space(self):
        self.assertEqual(compile(r"a\s+b").match("a \t b").group(), "a \t b")

    def test_non_space(self):
        self.assertEqual(compile(r"\S+").search("  word  ").group(), "word")

    def test_escaped_literals(self):
        self.assertEqual(compile(r"a\.c").match("a.c").group(), "a.c")
        self.assertIsNone(compile(r"a\.c").match("abc"))
        self.assertEqual(compile(r"\\").match("\\").group(), "\\")
        self.assertEqual(compile(r"\*\+").match("*+").group(), "*+")
        self.assertEqual(compile(r"\(x\)").match("(x)").group(), "(x)")

    def test_control_escapes(self):
        self.assertEqual(compile(r"a\nb").match("a\nb").group(), "a\nb")
        self.assertEqual(compile(r"a\tb").match("a\tb").group(), "a\tb")


class TestQuantifiers(unittest.TestCase):
    def test_star(self):
        p = compile("ab*c")
        self.assertEqual(p.fullmatch("ac").group(), "ac")
        self.assertEqual(p.fullmatch("abbbc").group(), "abbbc")

    def test_star_is_greedy(self):
        self.assertEqual(compile("a*").match("aaa").span(), (0, 3))

    def test_plus(self):
        self.assertIsNone(compile("a+").match(""))
        self.assertEqual(compile("a+").match("aaa").span(), (0, 3))

    def test_question(self):
        p = compile("colou?r")
        self.assertEqual(p.fullmatch("color").group(), "color")
        self.assertEqual(p.fullmatch("colour").group(), "colour")

    def test_exact_count(self):
        self.assertEqual(compile("a{3}").fullmatch("aaa").group(), "aaa")
        self.assertIsNone(compile("a{3}").fullmatch("aa"))
        self.assertIsNone(compile("a{3}").fullmatch("aaaa"))

    def test_min_count(self):
        self.assertEqual(compile("a{2,}").fullmatch("aaaa").group(), "aaaa")
        self.assertIsNone(compile("a{2,}").fullmatch("a"))

    def test_range_count(self):
        p = compile("a{2,3}")
        self.assertIsNone(p.fullmatch("a"))
        self.assertEqual(p.fullmatch("aa").group(), "aa")
        self.assertEqual(p.fullmatch("aaa").group(), "aaa")
        self.assertIsNone(p.fullmatch("aaaa"))

    def test_range_count_is_greedy(self):
        self.assertEqual(compile("a{1,3}").match("aaa").span(), (0, 3))

    def test_zero_count(self):
        self.assertEqual(compile("a{0}b").fullmatch("b").group(), "b")
        self.assertEqual(compile("a{0,0}b").fullmatch("b").group(), "b")

    def test_quantifier_on_group(self):
        self.assertEqual(compile("(ab){2,3}").fullmatch("ababab").group(), "ababab")
        self.assertIsNone(compile("(ab){2,3}").fullmatch("ab"))

    def test_lazy_star(self):
        self.assertEqual(compile("<.*?>").search("<a><b>").group(), "<a>")
        self.assertEqual(compile("<.*>").search("<a><b>").group(), "<a><b>")

    def test_lazy_plus_and_range(self):
        self.assertEqual(compile("a+?").match("aaa").span(), (0, 1))
        self.assertEqual(compile("a{1,3}?").match("aaa").span(), (0, 1))

    def test_greedy_backtracks_via_simulation(self):
        # Greedy a* must give back one 'a' so the trailing 'a' can match.
        self.assertEqual(compile("a*a").fullmatch("aaa").group(), "aaa")


class TestAlternation(unittest.TestCase):
    def test_alternation(self):
        p = compile("cat|dog")
        self.assertEqual(p.fullmatch("cat").group(), "cat")
        self.assertEqual(p.fullmatch("dog").group(), "dog")
        self.assertIsNone(p.fullmatch("cow"))

    def test_alternation_prefers_first_branch(self):
        self.assertEqual(compile("a|ab").match("ab").group(), "a")
        self.assertEqual(compile("ab|a").match("ab").group(), "ab")

    def test_alternation_in_group(self):
        self.assertEqual(compile("(cat|dog)s").fullmatch("dogs").group(), "dogs")

    def test_empty_alternatives(self):
        self.assertEqual(compile("a|").match("b").group(), "")
        self.assertEqual(compile("|a").match("a").group(), "")
        self.assertEqual(compile("(|a)b").match("b").group(), "b")


class TestAnchors(unittest.TestCase):
    def test_start_anchor(self):
        self.assertEqual(compile("^abc").search("abc").span(), (0, 3))
        self.assertIsNone(compile("^abc").search("xabc"))

    def test_end_anchor(self):
        self.assertEqual(compile("abc$").search("xabc").span(), (1, 4))
        self.assertIsNone(compile("abc$").search("abcx"))

    def test_both_anchors(self):
        self.assertEqual(compile("^abc$").fullmatch("abc").group(), "abc")
        self.assertIsNone(compile("^abc$").search("xabc"))

    def test_dollar_before_trailing_newline(self):
        # Like Python's re: $ also matches just before a final newline.
        self.assertEqual(compile("a$").search("a\n").span(), (0, 1))
        self.assertIsNone(compile("a$").fullmatch("a\n"))

    def test_anchor_only_patterns(self):
        self.assertEqual(compile("^$").fullmatch("").span(), (0, 0))
        self.assertIsNone(compile("^$").search("a"))
        self.assertEqual(compile("^").search("abc").span(), (0, 0))
        self.assertEqual(compile("$").search("abc").span(), (3, 3))


class TestCaptureGroups(unittest.TestCase):
    def test_simple_groups(self):
        m = compile(r"(\d{4})-(\d{2})-(\d{2})").search("on 2026-12-08 ok")
        self.assertEqual(m.group(), "2026-12-08")
        self.assertEqual(m.groups(), ("2026", "12", "08"))
        self.assertEqual(m.group(1), "2026")
        self.assertEqual(m.span(2), (8, 10))
        self.assertEqual(m.span(3), (11, 13))
        self.assertEqual(m[3], "08")

    def test_group_zero_is_whole_match(self):
        m = compile("(a)(b)").match("ab")
        self.assertEqual(m.group(0), "ab")
        self.assertEqual(m.group(1, 2), ("a", "b"))

    def test_nested_groups(self):
        m = compile("((a)(b))").match("ab")
        self.assertEqual(m.groups(), ("ab", "a", "b"))
        self.assertEqual(m.span(1), (0, 2))

    def test_non_capturing_group(self):
        p = compile("(?:ab)+")
        self.assertEqual(p.groups, 0)
        self.assertEqual(p.fullmatch("abab").group(), "abab")
        m = compile("(?:(a)|b)+").fullmatch("ba")
        self.assertEqual(m.groups(), ("a",))

    def test_alternation_branch_not_taken_is_none(self):
        m = compile("(a)|(b)").match("b")
        self.assertEqual(m.groups(), (None, "b"))
        self.assertEqual(m.span(1), (-1, -1))
        self.assertEqual(m.start(1), -1)

    def test_groups_default(self):
        m = compile("(a)|(b)").match("b")
        self.assertEqual(m.groups(default=""), ("", "b"))

    def test_repeated_group_keeps_last_iteration(self):
        m = compile("(ab)+").fullmatch("ababab")
        self.assertEqual(m.group(1), "ab")
        self.assertEqual(m.span(1), (4, 6))

    def test_optional_group(self):
        m = compile("(a)(b)?").match("a")
        self.assertEqual(m.groups(), ("a", None))

    def test_group_in_alternation_with_repeat(self):
        m = compile("(a|b)*abb").fullmatch("ababb")
        self.assertEqual(m.group(1), "b")

    def test_empty_iteration_captures(self):
        # A final empty iteration of a nullable repeat still applies
        # its captures, matching backtracking-engine semantics.
        self.assertEqual(compile("(a?)*b").match("ab").group(1), "")
        self.assertEqual(compile("(a*)+b").match("aab").group(1), "")
        self.assertEqual(compile("(a?)*b").match("b").group(1), "")

    def test_nested_empty_iterations(self):
        m = compile("((a?)*)*b").match("ab")
        self.assertEqual(m.groups(), ("", ""))

    def test_empty_group(self):
        m = compile("()").match("a")
        self.assertEqual(m.groups(), ("",))
        self.assertEqual(m.span(1), (0, 0))

    def test_group_index_errors(self):
        m = compile("(a)").match("a")
        with self.assertRaises(IndexError):
            m.group(2)
        with self.assertRaises(IndexError):
            m.span(-1)

    def test_match_attributes(self):
        p = compile("(a+)")
        m = p.match("aaa")
        self.assertIs(m.re, p)
        self.assertEqual(m.string, "aaa")
        self.assertEqual(m.start(), 0)
        self.assertEqual(m.end(), 3)
        self.assertIn("span=(0, 3)", repr(m))

    def test_pattern_attributes(self):
        p = compile("(a)(?:b)(c)")
        self.assertEqual(p.pattern, "(a)(?:b)(c)")
        self.assertEqual(p.groups, 2)


class TestSearchAndFinditer(unittest.TestCase):
    def test_search_leftmost(self):
        self.assertEqual(compile("a+").search("baaab").span(), (1, 4))

    def test_search_no_match(self):
        self.assertIsNone(compile("z+").search("abc"))

    def test_finditer(self):
        found = [m.group() for m in compile(r"\d+").finditer("a12 b345 c6")]
        self.assertEqual(found, ["12", "345", "6"])

    def test_finditer_spans(self):
        spans = [m.span() for m in compile("ab").finditer("ababab")]
        self.assertEqual(spans, [(0, 2), (2, 4), (4, 6)])

    def test_finditer_with_groups(self):
        found = [m.groups() for m in compile(r"(\w+)@(\w+)").finditer("a@b c@d")]
        self.assertEqual(found, [("a", "b"), ("c", "d")])

    def test_finditer_empty_matches(self):
        spans = [m.span() for m in compile("x*").finditer("abx")]
        self.assertEqual(spans, [(0, 0), (1, 1), (2, 3), (3, 3)])

    def test_finditer_empty_then_nonempty_same_position(self):
        # Python re semantics: an empty match is followed by a retry at
        # the same position with empty matches forbidden there.
        spans = [m.span() for m in compile("|a").finditer("a")]
        self.assertEqual(spans, [(0, 0), (0, 1), (1, 1)])

    def test_finditer_terminates_on_empty_pattern(self):
        spans = [m.span() for m in compile("").finditer("ab")]
        self.assertEqual(spans, [(0, 0), (1, 1), (2, 2)])

    def test_findall(self):
        self.assertEqual(compile(r"\d+").findall("a1 b22"), ["1", "22"])
        self.assertEqual(compile(r"(\d+)").findall("a1 b22"), ["1", "22"])
        self.assertEqual(
            compile(r"(\w+)@(\w+)").findall("a@b c@d"), [("a", "b"), ("c", "d")]
        )

    def test_fullmatch(self):
        self.assertEqual(compile("a+").fullmatch("aaa").group(), "aaa")
        self.assertIsNone(compile("a+").fullmatch("aaab"))


class TestEmptyPatternAndString(unittest.TestCase):
    def test_empty_pattern(self):
        p = compile("")
        self.assertEqual(p.match("abc").span(), (0, 0))
        self.assertEqual(p.search("abc").span(), (0, 0))
        self.assertEqual(p.fullmatch("").span(), (0, 0))
        self.assertIsNone(p.fullmatch("a"))

    def test_empty_string(self):
        self.assertEqual(compile("a*").fullmatch("").group(), "")
        self.assertIsNone(compile("a+").fullmatch(""))
        self.assertEqual(compile("a?").match("").group(), "")

    def test_empty_match_in_search(self):
        self.assertEqual(compile("a*").search("b").span(), (0, 0))


class TestLinearTime(unittest.TestCase):
    """Patterns that hang backtracking engines must finish instantly.

    Each case asserts both the correct result and a generous wall-clock
    bound; a backtracking implementation would need exponential time
    (far beyond the bound) on these inputs.
    """

    TIME_LIMIT = 2.0

    def assert_fast(self, pattern, text, expected):
        start = time.perf_counter()
        result = compile(pattern).search(text)
        elapsed = time.perf_counter() - start
        self.assertLess(
            elapsed,
            self.TIME_LIMIT,
            f"{pattern!r} on {len(text)} chars took {elapsed:.3f}s",
        )
        if expected is None:
            self.assertIsNone(result)
        else:
            self.assertEqual(result.span(), expected)

    def test_nested_plus_catastrophe(self):
        self.assert_fast("(a+)+$", "a" * 2000 + "b", None)

    def test_alternation_catastrophe(self):
        self.assert_fast("(a|aa)+$", "a" * 2000 + "b", None)

    def test_nested_star_catastrophe(self):
        self.assert_fast("(a*)*$", "a" * 2000 + "b", (2001, 2001))

    def test_word_catastrophe(self):
        self.assert_fast(r"([a-zA-Z]+)*$", "abc" * 500 + "!", (1501, 1501))

    def test_catastrophe_still_matches(self):
        self.assert_fast("(a+)+$", "a" * 2000, (0, 2000))

    def test_scaling_is_roughly_linear(self):
        # Doubling the input must not come close to squaring the time.
        # (Loose bound to stay robust on shared CI machines.)
        def timed(n):
            start = time.perf_counter()
            compile("(a+)+$").search("a" * n + "b")
            return time.perf_counter() - start

        small = max(timed(500), 1e-4)
        large = timed(4000)
        self.assertLess(large / small, 40)


class TestErrors(unittest.TestCase):
    def assert_regex_error(self, pattern, pos=None):
        with self.assertRaises(RegexError) as ctx:
            compile(pattern)
        if pos is not None:
            self.assertEqual(ctx.exception.pos, pos)
        return ctx.exception

    def test_unclosed_parenthesis(self):
        err = self.assert_regex_error("(abc", pos=0)
        self.assertIn("unclosed parenthesis", str(err))
        self.assert_regex_error("a(bc", pos=1)

    def test_unmatched_close_parenthesis(self):
        self.assert_regex_error("abc)", pos=3)

    def test_dangling_quantifiers(self):
        self.assert_regex_error("*a", pos=0)
        self.assert_regex_error("+a", pos=0)
        self.assert_regex_error("?a", pos=0)
        self.assert_regex_error("(*a)", pos=1)
        self.assert_regex_error("a|*", pos=2)
        self.assert_regex_error("{2}a", pos=0)

    def test_invalid_quantifier_range(self):
        err = self.assert_regex_error("a{3,2}", pos=1)
        self.assertIn("minimum exceeds maximum", str(err))

    def test_malformed_quantifier(self):
        self.assert_regex_error("a{2")
        self.assert_regex_error("a{,}")
        self.assert_regex_error("a{2,1}")

    def test_multiple_repeat(self):
        self.assert_regex_error("a**")
        self.assert_regex_error("a*+")
        self.assert_regex_error("a{2}{3}")

    def test_unterminated_class(self):
        self.assert_regex_error("[abc", pos=0)
        self.assert_regex_error("a[bc", pos=1)

    def test_invalid_class_range(self):
        self.assert_regex_error("[z-a]")

    def test_trailing_backslash(self):
        self.assert_regex_error("abc\\", pos=3)

    def test_backreference_rejected(self):
        err = self.assert_regex_error(r"(a)\1")
        self.assertIn("backreference", str(err))

    def test_unsupported_group_syntax(self):
        self.assert_regex_error("(?=a)b")
        self.assert_regex_error("(?P<x>a)")

    def test_word_boundary_rejected(self):
        self.assert_regex_error(r"\bword\b")

    def test_error_carries_pattern(self):
        err = self.assert_regex_error("(abc")
        self.assertEqual(err.pattern, "(abc")
        self.assertIn("position 0", str(err))

    def test_error_alias(self):
        self.assertIs(regex_engine.error, RegexError)

    def test_non_string_pattern(self):
        with self.assertRaises(TypeError):
            compile(123)

    def test_non_string_text(self):
        with self.assertRaises(TypeError):
            compile("a").search(123)


class TestModuleApi(unittest.TestCase):
    def test_exports(self):
        for name in ("compile", "Pattern", "Match", "RegexError"):
            self.assertTrue(hasattr(regex_engine, name), name)

    def test_version(self):
        self.assertEqual(regex_engine.__version__, "0.1.0")

    def test_compile_returns_pattern(self):
        self.assertIsInstance(compile("a"), regex_engine.Pattern)


if __name__ == "__main__":
    unittest.main()
