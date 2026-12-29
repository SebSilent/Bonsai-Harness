"""Reassembly for lazy-grammar protocol tails.

The engine consumed its trigger fences, so the assistant text arrives as bare
protocol lines or JSON plus the closing fence(s). Reassembly is a read-only,
parser-facing transform: the console still shows the prose it streamed.
"""

from __future__ import annotations

# The engine consumes these opening fences in lazy-grammar mode. Closing fences
# remain, because the tail grammar emits them after the block body.
TRIGGERS = ("[DIRECTIVES]", "[DELTA]")
DELTA_OPEN = "[DELTA]"
DELTA_CLOSE = "[/DELTA]"
DIRECTIVES_OPEN = "[DIRECTIVES]"
DIRECTIVES_CLOSE = "[/DIRECTIVES]"
DELTA_START = "{"
DIRECTIVE_STARTS = ("FOCUS", "PERIPHERY", "DISMISS", "SAVE", "PIN", "ASK",
                    "WAKE")


def reassemble(reply: str) -> str:
    """Restore engine-stripped opening fences before parsing.

    This is deliberate, auditable protocol reconstruction, not hidden text:
    only the two exact triggers are restored, and only when their matching
    closing fence is already present. Prose without a tail is unchanged.
    """
    if not isinstance(reply, str):
        return reply
    stripped = reply.strip()
    if not stripped:
        return reply
    lowered = stripped.lower()
    sections = [
        _restore_directives(stripped, lowered),
        _restore_delta(stripped, lowered),
    ]
    restored = "\n".join(part for part in sections if part)
    return restored if restored else reply


def _restore_delta(text: str, lowered: str) -> str:
    """Rebuild one [DELTA] opening when the engine consumed it."""
    if DELTA_OPEN.lower() in lowered or DELTA_CLOSE.lower() not in lowered:
        return ""
    start = _first_start(text, (DELTA_START,))
    if start is None:
        return ""
    body = text[start:text.find(DELTA_CLOSE, start)].strip()
    return f"{DELTA_OPEN}\n{body}\n{DELTA_CLOSE}" if body else ""


def _restore_directives(text: str, lowered: str) -> str:
    """Rebuild one [DIRECTIVES] opening when the engine consumed it."""
    if DIRECTIVES_OPEN.lower() in lowered or \
            DIRECTIVES_CLOSE.lower() not in lowered:
        return ""
    start = _first_start(text, DIRECTIVE_STARTS)
    if start is None:
        return ""
    body = text[start:text.find(DIRECTIVES_CLOSE, start)].strip()
    return f"{DIRECTIVES_OPEN}\n{body}\n{DIRECTIVES_CLOSE}" if body else ""


def _first_start(text: str, starts: tuple[str, ...]) -> int | None:
    """The character offset of the first wire line that can start the tail."""
    offset = 0
    for line in text.splitlines(keepends=True):
        if line.strip().startswith(starts):
            return offset
        offset += len(line)
    return None
