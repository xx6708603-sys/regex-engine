"""regex_engine: a linear-time regular expression engine.

Thompson NFA construction plus Pike VM simulation: matching runs in
``O(len(text) * program_size)`` with no backtracking, so patterns that
are catastrophic for backtracking engines -- ``(a+)+$`` against a long
run of ``a``\\ s followed by ``b`` -- finish instantly. Capture groups
are supported with Perl/Python-style leftmost-first semantics.

Quick start::

    >>> import regex_engine
    >>> m = regex_engine.compile(r"(\\d{4})-(\\d{2})-(\\d{2})").search("on 2026-12-08 ok")
    >>> m.groups()
    ('2026', '12', '08')
"""

from .engine import Match, Pattern, compile
from .errors import RegexError

__all__ = ["compile", "Pattern", "Match", "RegexError", "error", "__version__"]

__version__ = "0.1.0"

# Familiar alias, mirroring re.error.
error = RegexError
