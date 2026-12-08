"""Pike VM simulation of the Thompson NFA, with capture groups.

The Pike VM (Russ Cox, "Regular Expression Matching: the Virtual
Machine Approach") simulates every NFA thread in lockstep, one input
character at a time. Threads are kept in priority order -- the order a
backtracking engine would try them -- so match and capture semantics
match Perl/Python-style leftmost-first rules (greedy quantifiers prefer
more input, alternation prefers earlier branches), while the running
time stays ``O(len(text) * program_size)``:

- each step touches each program counter at most once per thread list
  (a per-step visited set deduplicates threads), and
- no thread ever rewinds the input.

Capture groups are tracked per thread: every thread carries its own
tuple of capture slots, ``save`` instructions copy-and-update it, and
when a thread reaches ``match`` its slots describe the winning
captures. Threads with lower priority than a matching thread are
discarded; higher-priority threads keep running, so a preferred
(longer, for greedy patterns) match can still replace it.
"""

from __future__ import annotations

from .nfa import Compiler
from .parser import Parser


class _ThreadList:
    __slots__ = ("threads", "visited", "reexpanded")

    def __init__(self):
        self.threads: list[tuple[int, tuple]] = []
        self.visited: set[int] = set()
        # Star-loop splits whose exit branch has already been
        # re-expanded after an empty iteration in this step.
        self.reexpanded: set[int] = set()


class Match:
    """A successful match. Mirrors the useful parts of ``re.Match``."""

    __slots__ = ("_pattern", "_string", "_slots")

    def __init__(self, pattern: "Pattern", string: str, slots: tuple):
        self._pattern = pattern
        self._string = string
        self._slots = slots

    @property
    def re(self) -> "Pattern":
        return self._pattern

    @property
    def string(self) -> str:
        return self._string

    def _check_index(self, index: int) -> None:
        if not isinstance(index, int):
            raise TypeError("group index must be an integer")
        if index < 0 or index > self._pattern.groups:
            raise IndexError(f"no such group: {index}")

    def span(self, group: int = 0) -> tuple[int, int]:
        """Return ``(start, end)`` of ``group``, or ``(-1, -1)`` if the
        group did not participate in the match."""
        self._check_index(group)
        start = self._slots[2 * group]
        end = self._slots[2 * group + 1]
        if start < 0 or end < 0:
            return (-1, -1)
        return (start, end)

    def start(self, group: int = 0) -> int:
        return self.span(group)[0]

    def end(self, group: int = 0) -> int:
        return self.span(group)[1]

    def group(self, *args):
        """Return the text of one group (default: the whole match), or a
        tuple when several group indexes are given. Groups that did not
        participate return ``None``."""
        if not args:
            args = (0,)
        results = []
        for index in args:
            start, end = self.span(index)
            results.append(None if start < 0 else self._string[start:end])
        if len(results) == 1:
            return results[0]
        return tuple(results)

    def groups(self, default=None) -> tuple:
        """Return all capturing groups as a tuple; non-participating
        groups are replaced by ``default``."""
        out = []
        for index in range(1, self._pattern.groups + 1):
            value = self.group(index)
            out.append(default if value is None else value)
        return tuple(out)

    def __getitem__(self, index: int):
        return self.group(index)

    def __repr__(self) -> str:
        start, end = self.span()
        return (
            f"<regex_engine.Match object; span=({start}, {end}), "
            f"match={self.group()!r}>"
        )


class Pattern:
    """A compiled regular expression. Create one with :func:`compile`."""

    __slots__ = ("pattern", "groups", "_prog", "_empty_slots", "_loop_heads")

    def __init__(self, pattern: str):
        node, group_count = Parser(pattern).parse()
        self.pattern = pattern
        self.groups = group_count
        compiler = Compiler(pattern)
        self._prog = compiler.compile(node)
        self._loop_heads = compiler.loop_heads
        self._empty_slots = tuple([-1] * (2 * (group_count + 1)))

    # -- public API ----------------------------------------------------------

    def match(self, string: str, pos: int = 0) -> Match | None:
        """Match at position ``pos`` (default 0); the match need not
        reach the end of the string. Return ``None`` on failure."""
        return self._run(string, mode="match", start_offset=pos)

    def fullmatch(self, string: str, pos: int = 0) -> Match | None:
        """Match only if the pattern covers the whole string from
        ``pos`` to the end."""
        return self._run(string, mode="fullmatch", start_offset=pos)

    def search(self, string: str, pos: int = 0) -> Match | None:
        """Scan for the leftmost match anywhere at or after ``pos``."""
        return self._run(string, mode="search", start_offset=pos)

    def finditer(self, string: str, pos: int = 0):
        """Yield successive non-overlapping matches, left to right.

        Empty matches are handled the way Python's ``re.finditer``
        handles them: an empty match is yielded, then the scan retries
        at the same position with empty matches there forbidden, so a
        non-empty match starting at that position is yielded next
        (``|a`` on ``"a"`` yields ``(0, 0)`` then ``(0, 1)``). Every
        step either advances the cursor or forbids one empty match, so
        the generator always terminates.
        """
        n = len(string)
        cursor = pos
        forbid_empty_at: int | None = None
        while cursor <= n:
            found = self._run(
                string,
                mode="search",
                start_offset=cursor,
                forbid_empty_at=forbid_empty_at,
            )
            if found is None:
                return
            yield found
            start, end = found.span()
            if end == start:
                cursor = start
                forbid_empty_at = start
            else:
                cursor = end
                forbid_empty_at = None

    def findall(self, string: str, pos: int = 0) -> list:
        """Return all non-overlapping matches: whole-match strings when
        the pattern has no groups, group tuples otherwise (a single
        group yields a list of that group's strings)."""
        results = []
        for found in self.finditer(string, pos):
            if self.groups == 0:
                results.append(found.group())
            elif self.groups == 1:
                value = found.group(1)
                results.append("" if value is None else value)
            else:
                results.append(
                    tuple("" if v is None else v for v in found.groups())
                )
        return results

    def __repr__(self) -> str:
        return f"regex_engine.compile({self.pattern!r})"

    # -- Pike VM ---------------------------------------------------------------

    def _add_thread(self, tlist: _ThreadList, pc: int, pos: int, caps: tuple,
                    text: str) -> None:
        """Epsilon-closure: follow jmp/split/save/assert instructions
        from ``pc``, appending consuming/match threads to ``tlist`` in
        priority order. The visited set bounds this to O(program size)
        per step and breaks epsilon loops such as ``(a*)*``."""
        prog = self._prog
        n = len(text)
        stack = [(pc, caps)]
        while stack:
            pc, caps = stack.pop()
            if pc in tlist.visited:
                # Revisiting a star-loop split within one step means the
                # loop body just matched the empty string. Backtracking
                # engines apply an empty-iteration guard here: the
                # repeat exits instead of looping again, and that exit
                # outranks consuming paths of the same iteration that
                # are still unexplored. Reproduce it by expanding the
                # split's exit branch now, with the current captures.
                # Each split re-expands at most once per step, so the
                # closure stays O(program size).
                exit_target = self._loop_heads.get(pc)
                if exit_target is not None and pc not in tlist.reexpanded:
                    tlist.reexpanded.add(pc)
                    stack.append((exit_target, caps))
                continue
            tlist.visited.add(pc)
            inst = prog[pc]
            op = inst[0]
            if op == "jmp":
                stack.append((inst[1], caps))
            elif op == "split":
                # Push the less-preferred branch first so the preferred
                # branch is popped (and thus listed) first.
                stack.append((inst[2], caps))
                stack.append((inst[1], caps))
            elif op == "save":
                updated = list(caps)
                updated[inst[1]] = pos
                stack.append((pc + 1, tuple(updated)))
            elif op == "assert_start":
                if pos == 0:
                    stack.append((pc + 1, caps))
            elif op == "assert_end":
                # Like Python's ``$``: end of string, or just before a
                # trailing newline.
                if pos == n or (pos == n - 1 and text[pos] == "\n"):
                    stack.append((pc + 1, caps))
            elif op == "fail":
                pass  # dead end: this epsilon path simply vanishes
            else:  # "char", "any", "class", "match"
                tlist.threads.append((pc, caps))

    @staticmethod
    def _consumes(inst: list, ch: str) -> bool:
        op = inst[0]
        if op == "char":
            return ch == inst[1]
        if op == "any":
            return ch != "\n"
        return inst[1].matches(ch)  # "class"

    def _run(
        self,
        text: str,
        mode: str,
        start_offset: int,
        forbid_empty_at: int | None = None,
    ) -> Match | None:
        if not isinstance(text, str):
            raise TypeError("expected a string")
        n = len(text)
        if start_offset < 0:
            start_offset = 0
        prog = self._prog
        clist = _ThreadList()
        matched: tuple | None = None
        pos = start_offset
        while True:
            # Inject a fresh start thread. For search this happens at
            # every position until a match is found (leftmost wins);
            # the new thread has the lowest priority in the list.
            if mode == "search":
                if matched is None:
                    self._add_thread(clist, 0, pos, self._empty_slots, text)
            elif pos == start_offset:
                self._add_thread(clist, 0, pos, self._empty_slots, text)

            nlist = _ThreadList()
            for pc, caps in clist.threads:
                inst = prog[pc]
                if inst[0] == "match":
                    if mode == "fullmatch" and pos != n:
                        continue
                    if (
                        forbid_empty_at is not None
                        and pos == forbid_empty_at
                        and caps[0] == pos
                    ):
                        # An empty match at the forbidden position (used
                        # by finditer): skip it and let lower-priority
                        # threads look for a non-empty match here.
                        continue
                    matched = caps
                    break  # discard all lower-priority threads
                if pos < n and self._consumes(inst, text[pos]):
                    self._add_thread(nlist, pc + 1, pos + 1, caps, text)

            if pos == n:
                break
            clist = nlist
            pos += 1
            if not clist.threads and (matched is not None or mode != "search"):
                break

        if matched is None:
            return None
        return Match(self, text, matched)


def compile(pattern: str) -> Pattern:  # noqa: A001 - mirrors re.compile
    """Compile ``pattern`` into a :class:`Pattern`.

    Raises :class:`~regex_engine.errors.RegexError` (with the pattern
    position) for malformed or unsupported patterns.
    """
    return Pattern(pattern)
