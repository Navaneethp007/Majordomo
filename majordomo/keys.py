"""Reading a chat line: history, editing, and one key that interrupts.

The chat REPL wants two things: a key that starts voice input without typing a
command, and proper line editing — arrows, history, backspace — for everything
else.

── WHY THIS OWNS THE WHOLE LINE ─────────────────────────────────────────────
It used to read only the *first* character raw and hand the rest to ``input()``,
on the theory that ``input()`` already had the editing keys. On Windows it does
not. There is no ``readline`` module, so ``input()`` offers no history at all —
Up simply cannot recall anything. Worse, ``msvcrt.getwch`` returns a ``\\x00`` or
``\\xe0`` *prefix* for arrows and leaves the scan code queued, so pressing Up
echoed the prefix and fed ``input()`` a stray ``H``.

Half-owning the line gave the worst of both: no history, and a prompt that
corrupted itself when you reached for it. So this owns the line. The trigger key
already required raw reads; extending that to the rest is the coherent shape.

── WHAT IS DELIBERATELY MISSING ─────────────────────────────────────────────
No kill-ring, no reverse search, no word motions, no persistence. History lives
for the process only — the chat transcript already records what was said, and a
second store on disk would drift from it.

Wrapping *is* handled, after a spell when it was not. The note here used to
call it an acceptable limit on the grounds that "a long message is usually
pasted rather than edited" — which was simply wrong: a typed prompt runs past
eighty columns constantly, and every keystroke after that repainted the prompt
and the first row's worth of text underneath the line. See ``_redraw``.

Terminal *resizing* mid-line is still not handled. The width is read fresh on
each keystroke, so it corrects itself on the next one.

── ON CTRL+M ────────────────────────────────────────────────────────────────
Ctrl+M is byte 13 — precisely what Enter sends. A terminal cannot distinguish
them, so it can never be a trigger key. Ctrl+N (\\x0e) is the default for that
reason.

It has a second consequence now that Enter *stops a recording*: the two are the
same byte, so Ctrl+M would stop one too. That is harmless rather than a bug,
because both stop keys do the same thing on purpose.

── ON PUSH TO TALK ──────────────────────────────────────────────────────────
``read_line`` takes a ``dictate`` callback, and the trigger key records into the
line instead of returning. Three things live here that could have lived
elsewhere, each for one reason:

**The recording happens inside the line editor** because the transcript has to
land in ``text``/``cursor``/``row``, and this function owns all three. Returning
a sentinel and recording outside meant the buffer had to be discarded — which is
exactly why there was nothing to edit, and why dictation replaced your message
rather than joining it.

**The stop keys are read here** because raw-mode key reading is this module's
job. ``asr`` is handed a predicate and never learns that keyboards exist. See
``_stop_watcher``, including why it consumes two bytes.

**Status goes through ``_redraw``**, never a print. A printed line puts a newline
above the row this function is tracking, and ``row`` is the only state it has,
so the drift is permanent and every later repaint lands in the wrong place.

Enter and the trigger both mean stop, which is what makes "a second Enter sends"
possible — and means nothing in the code has to tell them apart.
─────────────────────────────────────────────────────────────────────────────
"""
from __future__ import annotations

import codecs
import shutil
import sys
from dataclasses import dataclass
from typing import Callable

class Triggered:
    """The type of ``TRIGGERED``. One value, and nothing else is of this type.

    A bare ``object()`` sentinel cannot be narrowed: ``read_line`` returned
    ``str | object``, and after ``if typed is TRIGGERED: continue`` a checker
    still believed the rest could be an ``object`` — so ``typed.strip()`` was
    unverifiable and the REPL's own comment had to warn about it in prose.

    With a type, ``str | Triggered`` narrows to ``str`` on that check, and the
    one thing the comment warned about becomes something a tool can prove.
    """


#: What ``read_line`` returns instead of text when the trigger key was pressed.
TRIGGERED = Triggered()

#: Control characters we must not treat as ordinary text.
_ENTER = ("\r", "\n")
_CTRL_C = "\x03"
_CTRL_Z = "\x1a"  # EOF on Windows
_CTRL_D = "\x04"  # EOF elsewhere
_CTRL_U = "\x15"  # clear the line, as in a shell
_BACKSPACE = ("\b", "\x7f")

#: ``getwch`` returns one of these, then the scan code on the next call. Reading
#: only the first is what corrupted the prompt: the scan code stayed queued and
#: arrived later as a letter.
_PREFIXES = ("\x00", "\xe0")

#: The two halves a character outside the basic plane arrives in.
#:
#: ``getwch`` returns one UTF-16 *code unit*, so every emoji is two calls: a
#: high surrogate, then a low one. Exactly the ``_PREFIXES`` problem in a
#: different alphabet — read one and leave the other, and the line is wrong.
#:
#: Inserting them separately is worse than a corrupted prompt, because a Python
#: string keeps them as two code points and **nothing can encode a lone
#: surrogate**. Measured, from a real session where one emoji was pasted into a
#: message:
#:
#:     the model call failed: ... ('utf-8' codec can't encode characters in
#:     position 36585-36586: surrogates not allowed)
#:
#: The request body could not be built, so the primary model and the fallback
#: failed identically, before either was called. ``session.save`` writes with
#: ``ensure_ascii=False`` and raises on one too, so a stored half would make a
#: conversation unsendable *and* unsaveable from then on.
_HIGH_SURROGATE = ("\ud800", "\udbff")
_LOW_SURROGATE = ("\udc00", "\udfff")

#: Scan codes for the keys worth handling, from the second ``getwch``.
_UP, _DOWN = "H", "P"
_LEFT, _RIGHT = "K", "M"
_HOME, _END = "G", "O"
_DELETE = "S"

#: Lines recalled by Up, oldest first. Process lifetime only — see the header.
#: Begin and end a synchronized update — DEC private mode 2026.
#:
#: Between these, a terminal that implements it buffers and presents the result
#: as one frame, so an erase followed by a rewrite never shows as a line that
#: briefly is not there. That tearing is what a repaint looks like when you are
#: watching it happen: the reported symptom was the prompt "vibrating" while
#: typing.
#:
#: Emitted without feature detection. An unrecognised DECSET is ignored, which
#: is the whole reason private modes are numbered — so a terminal that does not
#: know it behaves exactly as it does today, and the cost of being wrong is
#: nothing. Detecting it would mean a DECRQM query and reading the reply, i.e.
#: blocking on input in the middle of a redraw.
#:
#: Only around the repaints that could not be avoided. The common keystroke
#: takes the `_appendable` path and writes one character, which has nothing to
#: synchronize.
_SYNC_BEGIN = "\x1b[?2026h"
_SYNC_END = "\x1b[?2026l"

_history: list[str] = []

#: How many lines to keep. Long enough to reach anything you would retype,
#: short enough that it is never worth thinking about.
MAX_HISTORY = 200


def history() -> list[str]:
    """What Up would walk back through, oldest first. For tests and /context."""
    return list(_history)


def remember(line: str) -> None:
    """Add a line to history, unless it is blank or repeats the last one."""
    if not line.strip():
        return
    if _history and _history[-1] == line:
        return
    _history.append(line)
    del _history[:-MAX_HISTORY]


def reset_history() -> None:
    """Forget everything. For tests.

    Deliberately not wired to ``/clear``: that clears the model's context, and
    what you typed earlier is still worth recalling afterwards. The two are
    different kinds of memory.
    """
    _history.clear()


def raw_reads_available(stream=None) -> bool:
    """Can we read one character at a time here?

    False for a pipe, a redirected file, or any platform without ``msvcrt`` —
    in which case the caller falls back to plain ``input()`` and neither the
    trigger key nor history exists. That is the right degradation: scripted
    input has no use for either.
    """
    target = stream if stream is not None else sys.stdin
    if target is None:
        return False
    try:
        if not target.isatty():
            return False
    except (AttributeError, ValueError):
        return False
    try:
        import msvcrt  # noqa: F401
    except ImportError:
        return False
    return True


def _ansi_available(stream=None) -> bool:
    """Will the cursor codes render, or land as visible garbage?

    Also the thing that *enables* them: on Windows, virtual-terminal processing
    is off per console until something calls ``SetConsoleMode``, which
    ``render.supports_ansi`` does. Nothing had — ``read_line`` runs before the
    first reply is rendered, so the very first line you typed was the one at
    risk of showing raw escapes.
    """
    from majordomo import render

    return render.supports_ansi(stream)


def _terminal_width(stream=None) -> int:
    """How many columns the line has before it wraps. Never zero."""
    try:
        return max(1, shutil.get_terminal_size(fallback=(80, 24)).columns)
    except (OSError, ValueError):
        return 80


def _terminal_height(stream=None) -> int:
    """How many rows there are to repaint within. Never zero."""
    try:
        return max(1, shutil.get_terminal_size(fallback=(80, 24)).lines)
    except (OSError, ValueError):
        return 24


def on_one_line(text: str) -> str:
    """The buffer as a single visual line, collapsing a pasted block to a label.

    ``_redraw`` keeps a single-line contract and this is what upholds it. Its
    arithmetic is ``end_row = (len(prompt) + len(text)) // width`` and
    ``divmod(len(prompt) + cursor, width)`` — both of which treat every
    character as occupying a column. A newline occupies none and costs a row, so
    with one in the buffer ``end_row`` under-counts, the move-up lands on the
    wrong row, and because ``row`` is the caller's only state the drift is
    permanent from that keystroke on.

    Painting a block properly would mean per-segment row counting, a
    continuation-prompt width, and absolute column moves — and it would still
    break at the top of the screen, because ``\\x1b[0J`` cannot recover rows that
    have already scrolled away. A sixty-line paste into a twenty-four-row
    console is unrepaintable by construction, which `_visible_count` already
    records for the picker.

    So the text is kept whole and only its *rendering* is collapsed. Shaped like
    ``chat._preview``, which already does this for a freshly-read file: enough to
    confirm it is the right thing, and a count for the rest.

    Two callers, deliberately: the paste path and Up-recall. History stores
    whatever was submitted, so a recalled paste is the same problem arriving by
    a different route — one rendering rule, both routes.
    """
    if "\n" not in text:
        return text

    lines = text.split("\n")
    size = len(text)
    # Bytes rather than characters, because that is what "3.1 KB" means to
    # anyone reading it, and the two differ for exactly the pasted-article case.
    measured = len(text.encode("utf-8", errors="replace"))
    unit = f"{measured / 1024:.1f} KB" if measured >= 1024 else f"{measured} bytes"
    label = f"[pasted {len(lines)} lines, {unit}]"
    # The label is the one thing that must fit. Below about 28 columns it was
    # returned untruncated and wrapped to a second row, which breaks the
    # single-row contract `_redraw`'s arithmetic and this whole design rest on.
    width = _terminal_width()
    if len(label) >= width:
        label = label[: max(width - 1, 1)]

    # The first line is kept when there is something on it, because a paste
    # usually follows something you typed — "here is the article:" — and losing
    # that leaves you looking at a label with no idea what you were saying.
    head = lines[0].strip()
    if not head:
        return label
    # Budgeted so the whole thing still fits one row on a narrow terminal. The
    # label is the part that must survive: the head is recoverable by looking at
    # what you typed, the size is not recoverable at all.
    #
    # ASCII, for the reason `_dictate_into`'s status line and `choose`'s hint are
    # ASCII and which this function originally ignored: it writes straight to the
    # stream, so there is no `safe_print` to catch a UnicodeEncodeError. Measured
    # in this very module — "..." survives cp1252 and the single-character
    # ellipsis *raises* on cp437 and cp850, which a console can be in after a
    # `chcp` or outside en-US. Pasting a block with a long first line killed the
    # session there.
    room = max(width - len(label) - 2, 0)
    if len(head) > room:
        head = (head[: max(room - 3, 0)] + "...") if room > 3 else ""
    return f"{head} {label}".strip() if head else label


#: Kept out of the buffer, as every other control character is, with one
#: exception. Pasted text contains tabs — indented code, a markdown table — and
#: dropping them silently mangles what you pasted into something that looks like
#: you pasted it wrong.
_TAB = "\t"

#: A tab survives as spaces rather than as itself, because every calculation in
#: this module counts one character as one column while a console expands a tab
#: to the next stop. See the expansion in `read_line`.
_TAB_WIDTH = 8


def _console_encoding(out=None) -> str:
    """The codepage a stream will encode to, or ``"ascii"`` when it cannot say.

    Looked up rather than trusted. An ``encoding`` attribute naming a codec this
    Python does not have would otherwise make `_drawable` refuse every character
    it is given and turn a whole line into question marks, which is a worse
    answer than assuming the narrowest codepage there is.
    """
    stream = out if out is not None else sys.stdout
    encoding = getattr(stream, "encoding", None) or "ascii"
    try:
        codecs.lookup(encoding)
    except (LookupError, TypeError):
        return "ascii"
    return encoding


def _drawable(text: str, encoding: str | None = None) -> str:
    """``text`` with anything this console's codepage refuses shown as ``?``.

    ── WHY THE DEGRADING HAPPENS BEFORE THE DRAWING ─────────────────────────
    `_redraw` moves the cursor and *then* writes. So a refusal part-way through
    a repaint has already spent its ``\x1b[{row}A``, and retrying the same call
    with the same ``row`` climbed a second time and drew the line one row higher
    — over whatever was there. Measured on cp1252 at width 24, one emoji then
    two keystrokes into a wrapped line: three rows of scrollback erased and the
    line marching to row 0 and clamping there, where every later keystroke
    repainted over the top of the screen. With an encodable character in the
    same position nothing moved at all.

    So this runs first, over the prompt as well as the text, and `_redraw` is
    called once with a string that cannot refuse. There is still a net in
    `_paint`, because an ``encoding`` attribute can lie, but it is no longer the
    mechanism — which is the right order for a fault whose symptom is a cursor
    in the wrong place.

    **The prompt is degraded too, and that is the half that mattered.** The
    prompt `chat.run` passes at every turn ends in U+203A, which cp437 and
    cp850 have no byte for. `_paint` only ever rewrote the *text*, so on those
    codepages the attempt and the retry both raised — and `read_line` wrote the
    prompt raw before the loop in any case. That was a traceback out of ``mj
    chat`` before a key was pressed, and `chat.run` catches ``EOFError`` and
    ``KeyboardInterrupt`` only.

    ── WHY ONE CHARACTER AT A TIME ──────────────────────────────────────────
    ``text.encode(encoding, "replace").decode(encoding)`` is shorter and wrong
    in a way that would be hard to find: how many characters come back is the
    codec's business, and every column count in this module assumes one code
    point is one column. Refusing per character makes that exact by
    construction rather than by codec. The whole string is tried first, so the
    ordinary keystroke still pays one ``encode`` and nothing else.
    """
    encoding = encoding or _console_encoding()
    try:
        text.encode(encoding)
    except UnicodeEncodeError:
        return "".join(_shown_as(character, encoding) for character in text)
    return text


def _shown_as(character: str, encoding: str) -> str:
    """One character, or ``"?"`` if the codepage has no byte for it."""
    try:
        character.encode(encoding)
    except UnicodeEncodeError:
        return "?"
    return character


def _paint(prompt: str, text: str, cursor: int, row: int, ansi: bool) -> int:
    """Repaint the prompt for a buffer that may contain newlines.

    The one seam between the buffer and `_redraw`, which keeps its single-line
    contract. Every call site goes through here rather than calling `_redraw`
    directly, because "render before painting" is the kind of rule that holds
    at four call sites and is forgotten at the fifth.

    When there is nothing to collapse, ``on_one_line`` returns the same object,
    so the common keystroke pays an identity check and nothing else — and the
    real cursor is used, so editing a normal line is untouched.

    For a collapsed buffer the cursor goes to the end of the label. There is no
    honest mapping from a position inside the text to a position inside
    ``[pasted 42 lines, 3.1 KB]``, and the end is where you are: you pasted, and
    the next thing you do is press Enter.
    """
    shown = on_one_line(text)
    at = cursor if shown is text else len(shown)
    # The console cannot necessarily encode what is in the line — an emoji on a
    # legacy codepage, now that a surrogate pair becomes one real character, or
    # the prompt's own U+203A on cp437. The *buffer* keeps it, because it is
    # what was typed and what will be sent; only the drawing degrades. A
    # traceback here would cost the whole line instead of one glyph, which is
    # the trade `cli.safe_print` makes for the same reason and in the same words
    # — not shared with it because `keys` sits below `cli` in the import order
    # and reaching up for it is how this module stopped being importable
    # without a console.
    try:
        return _redraw(_drawable(prompt), _drawable(shown), at, row, ansi=ansi)
    except UnicodeEncodeError:
        # `_drawable` said this would encode and the stream disagreed, so the
        # ``encoding`` attribute lied. Nothing left to believe, so: ASCII.
        #
        # **``0``, not ``row``.** This is the net for the fault `_drawable`
        # describes, and repeating the ascent is exactly how that fault worked.
        # Zero is not a guess: everything `_paint_frame` writes before the text
        # is ASCII, so the climb and the ``\r\x1b[0J`` both landed, and the
        # cursor is at the start of the line's first row with the screen below
        # it already cleared. Which is what ``row=0`` means.
        return _redraw(
            _drawable(prompt, "ascii"), _drawable(shown, "ascii"), at, 0, ansi=ansi
        )


def _redraw(
    prompt: str, text: str, cursor: int, row: int, stream=None, ansi: bool | None = None
) -> int:
    """Repaint the whole line and park the cursor. Returns its new row.

    ``\\r`` returns to the start of the *visual* row, not of the line. That is
    fine until the line wraps, and then it is the bug you see: the cursor is on
    the second row, so every keystroke repainted the prompt and the first row's
    worth of text *underneath* the line, over and over. The old note here called
    that an acceptable limit because "a long message is usually pasted rather
    than edited" — which was wrong. A typed prompt runs past eighty columns all
    the time.

    So the row is tracked. Go up to the line's first row, clear everything from
    there down, write it again, and walk the cursor back to where it belongs.
    ``row`` is where the cursor was left last time; the return value is where it
    is now, and the caller carries it between keystrokes.
    """
    out = stream if stream is not None else sys.stdout
    # Resolved here when nobody passed it, the shape `render.render` already
    # uses for its own capability flag. `read_line` passes the answer it worked
    # out once, and a test that calls this directly keeps patching
    # `_ansi_available` as it always did.
    if ansi is None:
        ansi = _ansi_available(out)

    if not ansi:
        # No cursor control: repaint one row and pad the tail, which is what
        # this did before wrapping was handled. Wrong past the margin, but
        # wrong quietly rather than spraying escape codes at you.
        out.write("\r" + prompt + text + " ")
        back = len(text) - cursor
        if back > 0:
            out.write("\b" * (back + 1))
        out.flush()
        return 0

    width = _terminal_width(out)

    # Opened and closed in a try/finally, because what happens between them is a
    # sequence of writes to a stream this module does not own. A throw in the
    # middle — a UnicodeEncodeError on a cp437 console was the one that actually
    # happened — otherwise leaves the terminal in synchronized-update mode with
    # no close ever sent, which stops it redrawing at all. The exception is the
    # caller's problem; a wedged display is everyone's.
    out.write(_SYNC_BEGIN)
    try:
        return _paint_frame(out, prompt, text, cursor, row, width)
    finally:
        out.write(_SYNC_END)
        out.flush()


def _paint_frame(out, prompt: str, text: str, cursor: int, row: int, width: int) -> int:
    """The body of one synchronized repaint. Returns the cursor's new row.

    Split out only so `_redraw` can wrap it in a frame that always closes. The
    arithmetic is unchanged, and `_redraw`'s docstring is the one that explains
    it.
    """
    if row:
        out.write(f"\x1b[{row}A")
    # To the left margin, then erase from here to the end of the screen. That
    # is what removes a row the line no longer needs — the old space-padding
    # trick only ever cleared the tail of one row.
    out.write("\r\x1b[0J")
    out.write(prompt + text)

    end = len(prompt) + len(text)
    if end and end % width == 0:
        # The text ends exactly at the margin. Terminals differ on whether the
        # cursor has wrapped yet; writing one space forces the question, so the
        # arithmetic below is true either way.
        out.write(" ")

    end_row = end // width
    target_row, target_column = divmod(len(prompt) + cursor, width)

    if end_row > target_row:
        out.write(f"\x1b[{end_row - target_row}A")
    out.write("\r")
    if target_column:
        out.write(f"\x1b[{target_column}C")

    # `_redraw`'s `finally` closes the frame after this returns, so the frame
    # the terminal presents includes the cursor's final position rather than
    # ending mid-move.
    return target_row


def _appendable(prompt: str, text: str, cursor: int, ansi: bool) -> bool:
    """Can this keystroke be echoed, instead of repainting the line?

    Three conditions, and each of them is load-bearing.

    **The cursor must be at the end.** Inserting in the middle moves everything
    after it; there is nothing to echo.

    **It must not land in the last column.** Derived from `_redraw`'s own
    arithmetic rather than guessed, because `row` is state the caller carries
    between keystrokes and getting this wrong puts the cursor on the wrong row
    for every keystroke after it. After a full redraw with the cursor at the
    end, `_redraw` leaves it at `divmod(len(prompt) + len(text), width)` — the
    exact cell the next character belongs in. So::

        row before = L // width            where L = len(prompt) + len(text)
        row after  = (L + 1) // width
        safe       <=>  (L + 1) % width != 0

    One modulo, and because it is the only case where the row changes, a true
    answer also means `row` needs no updating.

    (`len(prompt) + len(text) + 1 < width` was the first attempt and is *safe*
    but far too narrow: it gives up on every wrapped line, which is exactly
    where the full repaint costs most.)

    **ANSI must be available.** This is the one that would have shipped
    silently. In the no-ANSI branch `_redraw` writes `"
" + prompt + text + " "`
    and then `back = len(text) - cursor`, which is **0** when the cursor is at
    the end — so the `if back > 0` guard never fires, no backspaces are emitted,
    and the cursor is left one column *past* the pad space. Echoing there writes
    into the wrong cell and leaves a hole. That branch has no other coverage, so
    nothing else would have caught it.
    """
    if not ansi or cursor != len(text):
        return False
    # A collapsed buffer is not what is on screen, so there is nothing to append
    # *to*: the fast path would echo the character after `[pasted 3 lines, …]`.
    # And the margin arithmetic below is derived from one logical line, which a
    # buffer containing newlines is not.
    if "\n" in text:
        return False
    width = _terminal_width()
    # `text` already contains the new character — the caller inserts, then asks.
    # So this is the post-insertion end offset, and the row changes exactly when
    # it lands on a margin boundary.
    #
    # It read `+ 1` at first, transcribing the docstring's derivation literally
    # while the derivation is stated in terms of the length *before* the insert.
    # That shifted the guard one cell: it repainted the safe keystroke and took
    # the fast path on the one that wraps, leaving `row` stale — which reproduced
    # the duplicated prompt this module's wrap handling exists to prevent.
    return (len(prompt) + len(text)) % width != 0


def _finish_line(
    prompt: str, text: str, row: int, stream=None, ansi: bool | None = None
) -> None:
    """Move past the end of a possibly-wrapped line and start a new one.

    A bare newline from wherever the cursor happens to sit leaves the tail of a
    wrapped line above it and the next prompt written over the middle of it.
    """
    out = stream if stream is not None else sys.stdout
    if ansi is None:
        ansi = _ansi_available(out)
    if not ansi:
        out.write("\n")
        out.flush()
        return

    width = _terminal_width(out)
    end_row = (len(prompt) + len(text)) // width
    if end_row > row:
        out.write(f"\x1b[{end_row - row}B")
    out.write("\n")
    out.flush()


class _Cancelled(Exception):
    """Esc during a recording. Private: no caller outside this module sees it."""


@dataclass(frozen=True)
class Dictation:
    """What a dictation callback may do to the line it is filling.

    One argument instead of two, and the same shape ``chat.Terminal`` uses — a
    frozen record of callables — because the import direction is the point:
    ``keys`` knows nothing about speech, ``asr`` knows nothing about keyboards,
    and ``chat`` is the only module that holds both.

    ``status`` exists because the alternative is a print, and a print is a bug
    here. Every message a recording produces lands *while* a line is being
    edited, and writing a newline puts it above the row `read_line` is tracking.
    ``row`` is the only state the caller has, so that drift is permanent and
    every later repaint lands in the wrong place. It is also why these are
    transient suffixes rather than lines: a suffix is erased by the next
    repaint's erase-to-end-of-screen, with no bookkeeping at all.
    """

    #: Polled once per audio block. True means the user asked us to stop.
    should_stop: Callable[[], bool]
    #: Show this beside the line being edited, until the next repaint.
    status: Callable[[str], None]


def _stop_watcher(msvcrt, trigger: str) -> Callable[[], bool]:
    """A predicate that answers "has the user asked us to stop?" without blocking.

    ``kbhit`` is the whole trick: it says whether a key is already buffered, so
    this never waits. Enter and the trigger both mean stop — they differ only in
    what happens *next*, and that difference is the user pressing Enter a second
    time, so nothing here has to tell them apart.

    ── THE PREFIX CASE IS A BUG, NOT CAUTION ────────────────────────────────
    An arrow, Home, End or Delete arrives as a prefix *and* a scan code (see
    ``_PREFIXES``). Reading one character would consume the prefix, decide it is
    not a stop key, and leave the scan code queued — where, if the recording
    happens to end on that same poll, the main loop reads it as a bare ``H`` and
    types it into the line. So both bytes go.

    Everything else is dropped. The microphone has the floor: buffering stray
    keystrokes and replaying them afterwards would mean a second queue inside
    ``read_line`` and a second thing that can fall out of step with the console.

    Raises:
        _Cancelled: Esc. ``choose`` already teaches that Esc means "never mind".
        KeyboardInterrupt: Ctrl+C, which ``msvcrt`` delivers as a byte.
    """

    def requested() -> bool:
        while msvcrt.kbhit():
            char = msvcrt.getwch()
            if char in _PREFIXES:
                msvcrt.getwch()
                continue
            if char == trigger or char in _ENTER:
                return True
            if char == _ESCAPE:
                raise _Cancelled
            if char == _CTRL_C:
                raise KeyboardInterrupt
        return False

    return requested


def _insert_spaced(text: str, cursor: int, spoken: str) -> tuple[str, int]:
    """Put ``spoken`` in at ``cursor``, with the spaces a person would have typed.

    Dictating after ``hello`` must not give ``helloworld``, and dictating after
    ``remind me to `` must not give two spaces. Mechanical, so it is the same
    every time rather than something the model's punctuation decides.
    """
    before, after = text[:cursor], text[cursor:]
    if before and not before[-1].isspace():
        spoken = " " + spoken
    if after and not after[0].isspace():
        spoken = spoken + " "
    return before + spoken + after, cursor + len(spoken)


def _dictate_into(
    prompt: str,
    text: str,
    cursor: int,
    row: int,
    ansi: bool,
    dictate,
    msvcrt,
    trigger: str,
) -> tuple[str, int, int]:
    """Record, transcribe, and return the line with the words in it.

    Three states, because they are true at different moments and the user is
    staring at a cursor that is not moving. ``[warming up...]`` goes up on the
    keystroke; ``record`` flips it to ``[listening...]`` through ``on_start``,
    which is placed after calibration precisely so that claim is honest; and
    ``asr.listen`` flips it to ``[transcribing...]`` between closing the
    microphone and uploading, which is the only place that knows where that
    boundary is. Without the third one there are a couple of seconds in which
    nothing is happening on screen and the obvious move is to press stop again.

    A failure returns the line untouched and says why in the same place. The
    recording is an input convenience: losing it should cost you the recording,
    never what you had already typed.
    """
    state = {"row": row}

    def status(message: str) -> None:
        state["row"] = _paint(prompt, text + "  " + message, cursor, state["row"], ansi)

    # ASCII, for the reason `choose`'s hint is ASCII: this writes straight to
    # the stream, so there is no `safe_print` to catch a UnicodeEncodeError.
    # Measured — "…" survives cp1252, which is the Windows default, and raises
    # on cp437 and cp850, which a console can be in after a `chcp` or outside
    # en-US. A status line that crashes the prompt is worse than a plain one.
    status("[warming up...]")
    try:
        spoken = dictate(
            Dictation(should_stop=_stop_watcher(msvcrt, trigger), status=status)
        )
    except _Cancelled:
        status("[cancelled]")
        return text, cursor, _paint(prompt, text, cursor, state["row"], ansi)

    # One line, whatever the provider returned. `on_one_line` collapses a buffer
    # containing a newline to `[pasted 2 lines, …]` — correct for a real paste
    # and fatal here, because the editable line this whole feature exists to
    # produce would vanish behind a label. Whisper returns newlines freely.
    spoken = " ".join((spoken or "").split())
    if not spoken:
        return text, cursor, _paint(prompt, text, cursor, state["row"], ansi)

    text, cursor = _insert_spaced(text, cursor, spoken)
    return text, cursor, _paint(prompt, text, cursor, state["row"], ansi)


def read_line(
    prompt: str, trigger: str = "", dictate=None, dictate_now: bool = False
) -> str | Triggered:
    """Read one line, with history and editing. ``TRIGGERED`` for the trigger key.

    ── ON PUSH TO TALK ──────────────────────────────────────────────────────
    With ``dictate``, the trigger key records *into this line* instead of
    returning: the words arrive at the cursor and you edit and send them like
    anything else you typed. Without it the old contract holds exactly — the
    trigger returns ``TRIGGERED`` and the buffer is discarded — which is what a
    caller with no speech configured still gets.

    It lives here rather than in the REPL because the state a transcript has to
    land in is ``text``/``cursor``/``row``, and this function owns all three.
    Returning a sentinel and recording outside meant the buffer had to be thrown
    away, which is precisely why there was nothing to edit.

    The stop keys are read here too, for the same reason: raw-mode key reading
    is this module's job, and ``asr`` must not learn about keyboards. It sees a
    predicate and nothing else.

    Args:
        dictate: called with a ``Dictation`` and returning what was said, "" if
            nothing was. Never expected to raise; ``chat._listen`` reports its
            own failures through ``status``.
        dictate_now: begin recording before the first keystroke. ``/voice``
            arrives as text, after the prompt it was typed at is gone, so it
            arms the *next* line rather than dictating into a line that no
            longer exists.

    Raises:
        KeyboardInterrupt: Ctrl+C. ``msvcrt`` hands this back as a character
            rather than raising, so it has to be re-raised deliberately or the
            REPL would treat an interrupt as a message. **During a recording it
            does not reach here**: it cancels the recording and keeps the line,
            because `chat.run` catches this one by ending the session, and
            "stop listening" must not mean "goodbye".
        EOFError: Ctrl+Z / Ctrl+D, matching ``input()``.
    """
    if not raw_reads_available():
        line = input(prompt)
        remember(line)
        return line

    import msvcrt

    # Once, not once per keystroke. Two reasons, and the second is the better
    # one:
    #
    # `_ansi_available` reaches `render.supports_ansi`, which on Windows calls
    # `SetConsoleMode` — a *state write* — and is uncached. Measured on a
    # 51-character line: 51 of them, one per character, alongside 51
    # erase-to-end-of-screen repaints.
    #
    # And it is the call that *enables* VT processing. The prompt is written
    # below, before the first `_redraw`, so until this was hoisted the mode was
    # switched on only after the prompt had already gone out. The docstring on
    # `_ansi_available` names that hazard; the ordering contradicted it.
    #
    # Safe to resolve once because it is a property of the console, not of the
    # line: it cannot change between keystrokes. Deliberately *after* the
    # `raw_reads_available` fallback above, which must not touch the console at
    # all.
    ansi = _ansi_available()

    text = ""
    cursor = 0
    row = 0
    #: The character read last, for the one decision that needs it: telling a
    #: CR-LF pair apart from two real newlines. Kept here rather than inferred
    #: from the buffer, because the buffer cannot distinguish "the LF that
    #: followed a CR" from "the second LF of a paragraph break".
    previous = ""
    # Where Up has walked to. len(_history) means "still on the new line".
    index = len(_history)
    # The line in progress, kept while browsing so Down returns you to it.
    pending = ""

    # Degraded like every other write of it. This one is before the loop, so
    # `_paint` never gets the chance, and the prompt is the string in this
    # module most likely to hold a character a legacy codepage refuses.
    sys.stdout.write(_drawable(prompt))
    sys.stdout.flush()

    if dictate is not None and dictate_now:
        # `/voice` armed this line. Nothing has been typed yet, so the insert is
        # at position zero and the spacing rule is a no-op.
        try:
            text, cursor, row = _dictate_into(
                prompt, text, cursor, row, ansi, dictate, msvcrt, trigger
            )
        except KeyboardInterrupt:
            # Cancels the recording, not the session. See the docstring.
            row = _paint(prompt, text, cursor, row, ansi)

    while True:
        char = msvcrt.getwch()

        # One character, even when the console hands it over in halves. See
        # `_HIGH_SURROGATE` for what the halves cost if they reach the buffer.
        # Done before the rotation below, so `before`/`previous` see the
        # character rather than a piece of one.
        if _HIGH_SURROGATE[0] <= char <= _HIGH_SURROGATE[1]:
            partner = msvcrt.getwch()
            if _LOW_SURROGATE[0] <= partner <= _LOW_SURROGATE[1]:
                # `surrogatepass` so the pairing rule is the standard library's
                # and not a second copy of UTF-16 arithmetic living here.
                char = (char + partner).encode("utf-16", "surrogatepass").decode(
                    "utf-16"
                )
            else:
                # A half with no partner, which the console should never send.
                # The orphan is dropped and the key that *did* arrive is kept
                # and handled as itself — including when it is a `_PREFIXES`
                # byte, which the branch below then completes correctly.
                char = partner

        # Rotated here, immediately after the read, so no branch below can
        # forget it — and every one of them `continue`s. `before` is what came
        # in last time; `previous` is already correct for next time.
        before, previous = previous, char

        if char in _PREFIXES:
            code = msvcrt.getwch()

            if code == _UP and index > 0:
                if index == len(_history):
                    pending = text
                index -= 1
                text = _history[index]
                cursor = len(text)
            elif code == _DOWN and index < len(_history):
                index += 1
                text = _history[index] if index < len(_history) else pending
                cursor = len(text)
            elif code == _LEFT and cursor > 0:
                cursor -= 1
            elif code == _RIGHT and cursor < len(text):
                cursor += 1
            elif code == _HOME:
                cursor = 0
            elif code == _END:
                cursor = len(text)
            elif code == _DELETE and cursor < len(text):
                text = text[:cursor] + text[cursor + 1 :]
            else:
                # An arrow we do not handle, or a function key. Consuming the
                # scan code above is the whole point; doing nothing with it is
                # fine, and far better than letting it reach the line.
                continue

            row = _paint(prompt, text, cursor, row, ansi)
            continue

        if trigger and char == trigger:
            if dictate is not None:
                try:
                    text, cursor, row = _dictate_into(
                        prompt, text, cursor, row, ansi, dictate, msvcrt, trigger
                    )
                except KeyboardInterrupt:
                    # Deliberately not re-raised. `chat.run` turns this into
                    # "leave the conversation", and a Ctrl+C aimed at a
                    # recording must not end the session — so it is caught here,
                    # the audio is dropped, and the line is repainted as it was.
                    row = _paint(prompt, text, cursor, row, ansi)
                continue
            _finish_line(prompt, on_one_line(text), row, ansi=ansi)
            return TRIGGERED
        if char == _CTRL_C:
            _finish_line(prompt, on_one_line(text), row, ansi=ansi)
            raise KeyboardInterrupt
        if char in (_CTRL_Z, _CTRL_D):
            if text:
                # Matching a shell: with something typed, EOF does nothing. Only
                # an empty line ends the session, so a stray Ctrl+D mid-message
                # cannot close the conversation.
                continue
            _finish_line(prompt, on_one_line(text), row, ansi=ansi)
            raise EOFError
        # Above the Enter branch, not below it. `_ENTER` is ("\r", "\n"), so an
        # LF arriving here would be taken for a second newline and a CR-LF paste
        # would come out double-spaced. Written below that branch first, where it
        # was unreachable — the kind of dead guard that reads as working.
        if char == "\n" and before == "\r":
            # A Windows paste can deliver both, depending on where it came from,
            # and nothing in this package normalised them before. The CR has
            # already been handled; this swallows its LF.
            #
            # Keyed on the character actually seen last, not on the buffer
            # ending in a newline. The first version asked the buffer — which is
            # true after *any* accepted newline, so with LF-only line endings the
            # second LF of a paragraph break was swallowed as though it were a
            # CR's partner. Measured: "a\n\n\n\nb" arrived as "a\nb", every
            # blank line gone — and LF-only is what VS Code, WSL and most web
            # pages produce. Silent, too, because the buffer shows as a label.
            continue

        if char in _ENTER:
            # Did you press Enter, or is this a newline in the middle of a
            # paste? At the byte level there is nothing to tell them apart —
            # `test_ctrl_m_cannot_be_distinguished_from_enter` records that even
            # Ctrl+Enter is byte 13 — so the question has to be asked of the
            # *input queue* rather than of the character.
            #
            # A paste arrives as one burst: its characters are already sitting
            # in the console buffer microseconds apart, so `kbhit` is True. A
            # human's next keystroke is a hundred milliseconds away, so it is
            # False. That is the whole mechanism.
            #
            # Deliberately not bracketed paste. It is exact where this is a
            # heuristic, but it needs ENABLE_VIRTUAL_TERMINAL_INPUT on the input
            # handle, and that stops the console sending the two lead bytes
            # scan-code pairs the arrow-key block above is built on — arrows
            # would arrive as escape sequences, the `char < " "` guard below
            # would eat the ESC, and `choose` would cancel the picker on every
            # arrow press. Four coupled changes, to gain exactness in a place
            # where being wrong costs one split paste.
            if msvcrt.kbhit():
                text = text[:cursor] + "\n" + text[cursor:]
                cursor += 1
                row = _paint(prompt, text, cursor, row, ansi)
                continue
            # Trailing newlines come off. A paste almost always ends in one,
            # and whether it reaches here as content depends on something you
            # cannot control: with LF-only line endings the last newline is the
            # last character, `kbhit` is False, and this branch submits. With
            # CR-LF its LF is still queued when the CR arrives, so `kbhit` is
            # True, the newline is appended, and you press Enter once more.
            #
            # That difference is not worth exposing. Either way the message
            # should not end in blank lines, so they are stripped here rather
            # than detected earlier — the one place that knows the buffer is
            # finished.
            text = text.rstrip("\n")
            _finish_line(prompt, on_one_line(text), row, ansi=ansi)
            remember(text)
            return text
        if char in _BACKSPACE:
            if cursor > 0:
                text = text[: cursor - 1] + text[cursor:]
                cursor -= 1
                row = _paint(prompt, text, cursor, row, ansi)
            continue
        if char == _CTRL_U:
            text = ""
            cursor = 0
            row = _paint(prompt, text, cursor, row, ansi)
            continue
        if char == _TAB:
            # Expanded here rather than taught to the arithmetic. Every
            # calculation in this module — `_redraw`'s `end` and
            # `target_column`, `_finish_line`'s `end_row`, `_appendable`'s
            # modulo, `on_one_line`'s budget — counts one character as one
            # column, and a console expands a tab to the next 8-stop. Four call
            # sites would need a column-width concept, which is exactly the kind
            # of change that produced the off-by-one in `_appendable`.
            #
            # Expanding makes the existing invariant true again in one place.
            # The cost is that a pasted tab is stored as spaces: the indentation
            # survives, which is what was on screen either way.
            char = " " * _TAB_WIDTH

        if char < " ":
            # Any other control character. Silently ignored rather than inserted
            # — a stray Ctrl+key should not put an invisible byte in a message.
            # Tab is handled above, as spaces.
            continue

        if _HIGH_SURROGATE[0] <= char <= _LOW_SURROGATE[1]:
            # A half that survived the join above: a high one whose partner was
            # another high one, or a low one that arrived first and so was never
            # offered to the join at all. The console should never send either,
            # and that is the argument for the guard rather than against it —
            # what is at stake is not a wrong glyph but a conversation that can
            # be neither sent nor saved, as `_HIGH_SURROGATE` records. So the
            # invariant is enforced where the buffer is written, rather than
            # inferred from the join: at most one half can reach this line, and
            # none reaches the buffer.
            #
            # One comparison, because the two ranges are contiguous. An expanded
            # tab sorts below it and a joined astral character above it, so
            # both pass.
            continue

        text = text[:cursor] + char + text[cursor:]
        # `len(char)`, not 1 — an expanded tab is eight characters. Written as 1
        # first, which left the cursor inside the run of spaces so everything
        # typed after a tab landed in the middle of it.
        cursor += len(char)
        if _appendable(prompt, text, cursor, ansi):
            # The whole repaint, for the overwhelmingly common keystroke, is the
            # character. Measured before this existed: 51 characters typed cost
            # 51 erase-to-end-of-screen repaints and 2,197 bytes. A terminal
            # echoing one character cannot flicker, because there is no frame in
            # which the line is missing.
            try:
                sys.stdout.write(char)
                sys.stdout.flush()
            except UnicodeEncodeError:
                # This fast path writes the raw character, so it is the one
                # place the console's codepage can refuse. `_paint` knows how
                # to degrade; the buffer is untouched either way.
                row = _paint(prompt, text, cursor, row, ansi)
            continue
        row = _paint(prompt, text, cursor, row, ansi)


#: Escape, for cancelling a picker. Ctrl+C does too, by raising.
_ESCAPE = "\x1b"

#: How many options to show at once, at most. A longer list scrolls rather than
#: repainting a screenful.
#:
#: This is a ceiling, not the answer — see ``_visible_count``. A list taller than
#: the *terminal* cannot be repainted at all, because the rows we would move back
#: up to have already scrolled away, so the real limit is whichever of the two is
#: smaller. Naming that hazard here and then not measuring the terminal was how
#: the first version of this shipped.
VISIBLE_OPTIONS = 10


def _visible_count(stream=None) -> int:
    """How many options actually fit. At least one.

    Two rows go to the prompt and the hint, so the window is the terminal's
    height minus those — clamped to ``VISIBLE_OPTIONS`` because ten is already
    more than anyone scans, and clamped to one because a terminal reporting two
    rows must still show something rather than dividing down to nothing.

    Reachable in an IDE panel dragged small or a tmux split, not in a normal
    window — which is exactly why it needs measuring rather than assuming.
    """
    return max(1, min(VISIBLE_OPTIONS, _terminal_height(stream) - 2))


def choose(prompt: str, options: list[str], stream=None) -> int | None:
    """Pick one of ``options`` with the arrow keys. Returns its index, or None.

    ── WHY THIS LIVES WITH THE LINE EDITOR ──────────────────────────────────
    It is the same job: own the raw input, repaint rows, put the cursor back.
    ``read_line`` already learned the hard parts — that ``getwch`` returns a
    prefix *and* a scan code for an arrow, and that ``\r`` returns to the start
    of the visual row rather than the line — so a picker written anywhere else
    would have to learn them again.

    Degrades the same way too. Without raw reads — a pipe, a redirect, any
    platform without ``msvcrt`` — there are no arrow keys to press, so it prints
    a numbered list and reads a number. Scripted input has no use for a cursor.

    Returns:
        The chosen index, or ``None`` if the user cancelled with Escape.

    Raises:
        KeyboardInterrupt: Ctrl+C, re-raised deliberately so a caller can tell
            "I changed my mind" from "I picked nothing" — the distinction
            ``cli.ask`` was fixed to preserve.
    """
    if not options:
        return None

    out = stream if stream is not None else sys.stdout

    if not raw_reads_available():
        return _choose_by_number(prompt, options, out)

    import msvcrt

    # Once per pick, for the reasons `read_line` records. `_paint_options`
    # repaints on every keypress and asked this every time.
    ansi = _ansi_available(out)

    cursor = 0
    top = 0
    painted = 0

    while True:
        # Measured every repaint, not once: a terminal can be resized mid-pick,
        # and the window is what the move-up arithmetic depends on.
        visible = _visible_count(out)
        top = _window_top(cursor, top, len(options), visible)
        painted = _paint_options(
            prompt, options, cursor, top, painted, visible, out, ansi=ansi
        )

        char = msvcrt.getwch()

        if char in _PREFIXES:
            code = msvcrt.getwch()
            if code == _UP:
                cursor = (cursor - 1) % len(options)
            elif code == _DOWN:
                cursor = (cursor + 1) % len(options)
            elif code == _HOME:
                cursor = 0
            elif code == _END:
                cursor = len(options) - 1
            continue

        if char in _ENTER:
            _finish_options(painted, out)
            return cursor
        if char == _ESCAPE:
            _finish_options(painted, out)
            return None
        if char == _CTRL_C:
            _finish_options(painted, out)
            raise KeyboardInterrupt
        if char in (_CTRL_Z, _CTRL_D):
            _finish_options(painted, out)
            return None


def _window_top(cursor: int, top: int, count: int, visible: int) -> int:
    """Which option is at the top, so the cursor stays on screen."""
    if count <= visible:
        return 0
    top = min(top, cursor)
    top = max(top, cursor - visible + 1)
    return max(0, min(top, count - visible))


def _paint_options(
    prompt, options, cursor, top, painted, visible, out, ansi: bool | None = None
) -> int:
    """Repaint the list. Returns how many rows it occupies.

    ``painted`` is how many rows went down last time, which is what lets the
    cursor get back to the top. The same bookkeeping ``_redraw`` needed once the
    line could wrap, and for the same reason: there is no way to ask a terminal
    where it is.
    """
    window = options[top : top + visible]
    # The list is drawn from whatever the caller passed — model names, session
    # titles — and goes to a console that may not be able to encode it. The same
    # fault as the line editor's, so the same helper.
    encoding = _console_encoding(out)

    if ansi is None:
        ansi = _ansi_available(out)

    if not ansi:
        # No cursor control, so no repainting: print the list once per keypress
        # and let it scroll. Ugly, and only reachable on a terminal that cannot
        # do what every terminal since 1979 can.
        out.write(_drawable(prompt, encoding) + "\n")
        for index, text in enumerate(window):
            out.write(
                ("> " if top + index == cursor else "  ")
                + _drawable(text, encoding)
                + "\n"
            )
        out.flush()
        return 0

    out.write(_SYNC_BEGIN)
    if painted:
        out.write(f"\x1b[{painted}A")
    out.write("\r\x1b[0J")

    width = _terminal_width(out)
    out.write(_drawable(prompt, encoding)[: width - 1] + "\n")
    for index, text in enumerate(window):
        selected = top + index == cursor
        marker = "> " if selected else "  "
        # Reverse video for the selected row, and a marker as well rather than
        # instead: a highlight alone is invisible in a terminal whose theme
        # ignores it, and on a copy-pasted screenshot.
        body = _drawable(marker + text, encoding)[: width - 1]
        out.write(f"\x1b[7m{body}\x1b[0m\n" if selected else body + "\n")

    # ASCII only. This writes straight to the stream rather than through
    # `cli.safe_print`, so there is nothing to catch a UnicodeEncodeError — and
    # a default Windows console is cp1252, which has no arrow glyphs. "↑↓" would
    # crash the picker on exactly the platform this is written for. (The chat
    # prompt's "›" survives only because cp1252 happens to include it.)
    hint = "  up/down to move, Enter to choose, Esc to cancel"
    if len(options) > visible:
        hint = f"  {cursor + 1}/{len(options)} -" + hint[1:]
    out.write(hint[: width - 1])
    out.write(_SYNC_END)
    out.flush()

    # prompt + options + hint, and the hint has no newline, so the cursor sits
    # on the last row rather than below it.
    return 1 + len(window)


def _finish_options(painted: int, out) -> None:
    """Leave the list on screen and move past it."""
    out.write("\n")
    out.flush()


def _choose_by_number(prompt: str, options: list[str], out) -> int | None:
    """The fallback: a numbered list and one number."""
    encoding = _console_encoding(out)
    out.write(_drawable(prompt, encoding) + "\n")
    for index, text in enumerate(options, start=1):
        out.write(f"  {index:>2}. {_drawable(text, encoding)}\n")
    out.flush()

    try:
        answer = input("  number (Enter to cancel): ").strip()
    except EOFError:
        return None
    if not answer:
        return None
    try:
        chosen = int(answer)
    except ValueError:
        return None
    return chosen - 1 if 1 <= chosen <= len(options) else None
