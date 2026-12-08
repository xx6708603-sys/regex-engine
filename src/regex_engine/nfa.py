"""Thompson NFA construction: compile an AST into a flat instruction list.

Instructions (each a list whose first element is the opcode):

- ``["char", c]``        consume one specific character
- ``["any"]``            consume any character except newline
- ``["class", cls]``     consume one character matched by a CharClass
- ``["split", x, y]``    epsilon-branch to ``x`` (preferred) or ``y``
- ``["jmp", x]``         epsilon-jump to ``x``
- ``["save", slot]``     record the current position into capture ``slot``
- ``["assert_start"]``   epsilon-step, passable only at position 0
- ``["assert_end"]``     epsilon-step, passable only at end of string
  (or just before a trailing newline, mirroring Python's ``$``)
- ``["fail"]``           dead end: no thread passes (used by the
  empty-iteration compilation described below)
- ``["match"]``          accept

Empty iterations of unbounded repeats
--------------------------------------
For a repeat whose body can match the empty string -- ``(a?)*b`` --
backtracking engines run one final empty iteration before leaving the
loop, so the capture reflects that empty iteration (group ``""`` on
``"ab"``). A plain Thompson loop loses that iteration: the Pike VM's
per-step visited set cuts the epsilon loop back to the loop head.

To preserve the semantics, an unbounded repeat of a nullable body is
compiled as a normal loop followed by one optional *empty-only* copy
of the body: consuming instructions become ``fail``, while splits,
jumps, saves, and assertions are kept. The empty-only copy reproduces
exactly the capture effects of a final empty iteration (repeated empty
iterations are idempotent: every save writes the current position), at
the correct priority -- after consuming iterations, before a plain
loop exit. Finite repeats ``{m,n}`` need no such treatment because
their expanded copies do not loop back.

The construction is the classic Thompson construction, so the program
size is linear in the pattern size (``{m,n}`` repeats are expanded by
replication, bounded by a program-size limit). Combined with the Pike
VM simulation in :mod:`regex_engine.engine`, matching runs in
``O(len(text) * program_size)`` time: there is no backtracking, hence
no catastrophic-backtracking blowups.
"""

from __future__ import annotations

from . import parser as ast
from .errors import RegexError

_MAX_PROGRAM_SIZE = 100_000


class Compiler:
    def __init__(self, pattern: str):
        self.pattern = pattern
        self.prog: list[list] = []
        # Star-loop split pc -> its exit target. The Pike VM uses this
        # to apply empty-iteration guard semantics (see engine.py).
        self.loop_heads: dict[int, int] = {}

    def _emit(self, inst: list) -> int:
        if len(self.prog) >= _MAX_PROGRAM_SIZE:
            raise RegexError(
                "compiled program exceeds the maximum size "
                f"of {_MAX_PROGRAM_SIZE} instructions",
                pattern=self.pattern,
            )
        self.prog.append(inst)
        return len(self.prog) - 1

    def compile(self, node) -> list[list]:
        self._emit(["save", 0])
        self._compile_node(node)
        self._emit(["save", 1])
        self._emit(["match"])
        return self.prog

    # -- node compilation ----------------------------------------------------

    def _compile_node(self, node) -> None:
        if isinstance(node, ast.Empty):
            return
        if isinstance(node, ast.Literal):
            self._emit(["char", node.char])
        elif isinstance(node, ast.Dot):
            self._emit(["any"])
        elif isinstance(node, ast.CharClass):
            self._emit(["class", node])
        elif isinstance(node, ast.AnchorStart):
            self._emit(["assert_start"])
        elif isinstance(node, ast.AnchorEnd):
            self._emit(["assert_end"])
        elif isinstance(node, ast.Concat):
            for part in node.parts:
                self._compile_node(part)
        elif isinstance(node, ast.Alt):
            self._compile_alt(node)
        elif isinstance(node, ast.Group):
            if node.index is not None:
                self._emit(["save", 2 * node.index])
                self._compile_node(node.child)
                self._emit(["save", 2 * node.index + 1])
            else:
                self._compile_node(node.child)
        elif isinstance(node, ast.Repeat):
            self._compile_repeat(node)
        else:  # pragma: no cover - defensive
            raise TypeError(f"unknown AST node: {node!r}")

    def _compile_alt(self, node: ast.Alt) -> None:
        jmp_holes: list[int] = []
        branches = node.branches
        for i, branch in enumerate(branches):
            if i == len(branches) - 1:
                self._compile_node(branch)
            else:
                split_idx = self._emit(["split", 0, 0])
                self.prog[split_idx][1] = split_idx + 1  # prefer this branch
                self._compile_node(branch)
                jmp_idx = self._emit(["jmp", 0])
                jmp_holes.append(jmp_idx)
                self.prog[split_idx][2] = len(self.prog)  # next branch
        end = len(self.prog)
        for jmp_idx in jmp_holes:
            self.prog[jmp_idx][1] = end

    def _compile_repeat(self, node: ast.Repeat) -> None:
        minimum, maximum = node.minimum, node.maximum
        for _ in range(minimum):
            self._compile_node(node.child)
        if maximum is None:
            # ``x{m,}`` == ``x^m`` followed by ``x*``; the mandatory
            # copies above already consumed ``m``, so a star suffices.
            self._compile_star(node.child, node.greedy)
        else:
            optional = maximum - minimum
            split_holes: list[tuple[int, int]] = []
            for _ in range(optional):
                split_idx = self._emit(["split", 0, 0])
                body_start = split_idx + 1
                self._compile_node(node.child)
                # The "skip" target is patched after all optional copies,
                # which nests them: (x (x ...)?)?  -- each split can jump
                # past every remaining optional copy.
                split_holes.append((split_idx, body_start))
            end = len(self.prog)
            for split_idx, body_start in split_holes:
                if node.greedy:
                    self.prog[split_idx][1] = body_start
                    self.prog[split_idx][2] = end
                else:
                    self.prog[split_idx][1] = end
                    self.prog[split_idx][2] = body_start

    def _compile_star(self, child, greedy: bool) -> None:
        split_idx = self._emit(["split", 0, 0])
        body_start = split_idx + 1
        self._compile_node(child)
        self._emit(["jmp", split_idx])
        loop_exit = len(self.prog)
        if _nullable(child):
            # One optional empty-only iteration after the loop, so a
            # final empty iteration still applies its captures (see the
            # module docstring). Its priority mirrors the repeat's
            # greediness: greedy prefers the empty iteration over a
            # plain exit, lazy prefers the plain exit.
            quest_idx = self._emit(["split", 0, 0])
            empty_start = quest_idx + 1
            self._compile_empty_only(child)
            end = len(self.prog)
            if greedy:
                self.prog[quest_idx][1] = empty_start
                self.prog[quest_idx][2] = end
            else:
                self.prog[quest_idx][1] = end
                self.prog[quest_idx][2] = empty_start
        else:
            end = loop_exit
        if greedy:
            self.prog[split_idx][1] = body_start
            self.prog[split_idx][2] = loop_exit
        else:
            self.prog[split_idx][1] = loop_exit
            self.prog[split_idx][2] = body_start
        self.loop_heads[split_idx] = loop_exit

    # -- empty-only compilation ---------------------------------------------
    #
    # Compile ``node`` keeping only its empty-string paths: consuming
    # instructions become ``fail`` while the epsilon structure (splits,
    # jumps, saves, assertions) is preserved, so the result matches the
    # empty string exactly where ``node`` can, with the same capture
    # effects and branch priorities.

    def _compile_empty_only(self, node) -> None:
        if isinstance(node, ast.Empty):
            return
        if isinstance(node, (ast.Literal, ast.Dot, ast.CharClass)):
            self._emit(["fail"])
        elif isinstance(node, ast.AnchorStart):
            self._emit(["assert_start"])
        elif isinstance(node, ast.AnchorEnd):
            self._emit(["assert_end"])
        elif isinstance(node, ast.Concat):
            for part in node.parts:
                self._compile_empty_only(part)
        elif isinstance(node, ast.Alt):
            jmp_holes: list[int] = []
            branches = node.branches
            for i, branch in enumerate(branches):
                if i == len(branches) - 1:
                    self._compile_empty_only(branch)
                else:
                    split_idx = self._emit(["split", 0, 0])
                    self.prog[split_idx][1] = split_idx + 1
                    self._compile_empty_only(branch)
                    jmp_idx = self._emit(["jmp", 0])
                    jmp_holes.append(jmp_idx)
                    self.prog[split_idx][2] = len(self.prog)
            end = len(self.prog)
            for jmp_idx in jmp_holes:
                self.prog[jmp_idx][1] = end
        elif isinstance(node, ast.Group):
            if node.index is not None:
                self._emit(["save", 2 * node.index])
                self._compile_empty_only(node.child)
                self._emit(["save", 2 * node.index + 1])
            else:
                self._compile_empty_only(node.child)
        elif isinstance(node, ast.Repeat):
            self._compile_empty_repeat(node)
        else:  # pragma: no cover - defensive
            raise TypeError(f"unknown AST node: {node!r}")

    def _compile_empty_repeat(self, node: ast.Repeat) -> None:
        if node.maximum == 0:
            return
        if node.minimum >= 1:
            # One empty iteration is mandatory (further empty
            # iterations would rewrite the same slots with the same
            # position, so one copy reproduces the capture effects).
            self._compile_empty_only(node.child)
            return
        # Optional repeat: try one empty iteration, else nothing,
        # preferring the iteration exactly when the repeat is greedy.
        split_idx = self._emit(["split", 0, 0])
        body_start = split_idx + 1
        self._compile_empty_only(node.child)
        end = len(self.prog)
        if node.greedy:
            self.prog[split_idx][1] = body_start
            self.prog[split_idx][2] = end
        else:
            self.prog[split_idx][1] = end
            self.prog[split_idx][2] = body_start


def _nullable(node) -> bool:
    """True when ``node`` can match the empty string (assertions count
    as empty matches; they are position-dependent epsilon steps)."""
    if isinstance(node, (ast.Empty, ast.AnchorStart, ast.AnchorEnd)):
        return True
    if isinstance(node, (ast.Literal, ast.Dot, ast.CharClass)):
        return False
    if isinstance(node, ast.Concat):
        return all(_nullable(part) for part in node.parts)
    if isinstance(node, ast.Alt):
        return any(_nullable(branch) for branch in node.branches)
    if isinstance(node, ast.Group):
        return _nullable(node.child)
    if isinstance(node, ast.Repeat):
        return node.minimum == 0 or _nullable(node.child)
    return False  # pragma: no cover - defensive
