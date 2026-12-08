"""Exception types for the regex engine."""


class RegexError(Exception):
    """Raised when a pattern is syntactically invalid or unsupported.

    Attributes:
        msg: Human-readable description of the problem.
        pos: 0-based index into the pattern where the problem was
            detected, or ``None`` when no single position applies.
        pattern: The offending pattern, when known.
    """

    def __init__(self, msg: str, pos: int | None = None, pattern: str | None = None):
        self.msg = msg
        self.pos = pos
        self.pattern = pattern
        if pos is not None:
            super().__init__(f"{msg} at position {pos}")
        else:
            super().__init__(msg)
