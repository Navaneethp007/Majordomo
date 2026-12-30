"""A conversation: its turns, its size, and its file on disk.

Structurally this is one idea: a frozen prefix plus a growing list of turns.

    [ system + memory + activity ]   built once at startup, never rebuilt
    [ user | assistant | user | ... ] appended to on every exchange

The freeze is the load-bearing part. The API is stateless, so every turn
re-sends everything before it — a twenty-turn conversation sends the prefix
twenty times. Byte-identical, that prefix bills at roughly a tenth; rebuilt each
turn, or seasoned with a timestamp, it bills in full and nothing tells you.
``context.py`` explains the ordering; this module's job is to not undo it.

── WHY THIS IS NOT IN chat.py ───────────────────────────────────────────────
It was, and the bugs clustered exactly at the seam. Three of the worst were the
REPL and the model disagreeing about the same conversation:

- ``_restate_last_answer`` exists *only* because the loop had to reach back and
  correct a turn the model had already stored.
- ``agent_report`` exists because what was shown and what was stored had drifted
  apart, and nothing made them the same string.
- ``turns`` and ``log`` diverged: compaction shrank one while persistence wrote
  the other, so folding a pasted file out of context deleted it from disk.

A conversation changes when the *model* of a conversation changes — compaction,
persistence, what a turn is. A REPL changes when the *terminal* changes — keys,
rendering, prompts. Keeping them apart means a change to one is not free to
reach into the other.

── ON DEGRADATION ───────────────────────────────────────────────────────────
A failed request must not cost you the conversation. Losing forty minutes of
brainstorming to one 503 would be the worst failure this feature has, and it is
entirely avoidable: the transcript lives here, not on the server. So an
``LLMError`` is raised as ``ChatFailed`` with the unanswered user turn already
dropped, and the caller returns you to the prompt with everything intact.

``MissingApiKey`` is handled the same way here, unlike everywhere else. It is
unrecoverable and the other commands exit on it — but exiting *this* command
discards a conversation to fix an environment variable, and the exit-path save
never runs. The message still names the variable, so it stays as fixable as it
was; you just do not lose the session finding that out.
─────────────────────────────────────────────────────────────────────────────
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timezone
from pathlib import Path

from majordomo.config import Config

# Re-exported; see `markers` for the registry of what each one owes.
from majordomo import markers
from majordomo.markers import CUT_OFF_NOTICE, SUMMARY_MARKER  # noqa: F401
from majordomo.paths import chats_dir

#: Turns kept verbatim when compacting. Enough that the immediate thread of the
#: conversation survives intact — losing the last few exchanges to a summary is
#: exactly when a model starts contradicting itself.
KEEP_RECENT_TURNS = 8

#: Never folded away, however large they are: the exchange you are in the middle
#: of. Compaction that eats the current question produces a model answering
#: something nobody asked.
MIN_RECENT_TURNS = 2

#: Prefix identifying a turn as folded notes rather than something anyone said.
#: `compact` looks for it so a summary is carried forward instead of being
#: summarised again.



@dataclass(frozen=True)
class Turn:
    role: str  # "user" | "assistant"
    content: str
    at: str = ""
    #: Where the content came from, when that cannot be read back out of it.
    #:
    #: Empty for an ordinary message. ``"paste"`` for a block the user pasted,
    #: which `chat._as_material` fences with the *same* wrapper `/read` uses —
    #: so `chat._briefing_line` could not tell them apart and reported a pasted
    #: traceback as "[the user read a file here: pasted text]", a file that does
    #: not exist, discarding the content.
    #:
    #: A field rather than a second look at the string, because re-reading the
    #: label out of text we formatted in is how the two came to disagree in the
    #: first place. Defaulted, so every transcript already on disk loads: the
    #: reader below passes explicit keywords.
    kind: str = ""

    def to_json(self) -> dict:
        return {
            "role": self.role,
            "content": self.content,
            "at": self.at,
            "kind": self.kind,
        }


@dataclass
class Session:
    """One conversation. The system prompt is frozen at construction."""

    system: str
    turns: list[Turn] = field(default_factory=list)
    path: Path | None = None
    #: Set when compaction has folded earlier turns away, so the UI can say so.
    compactions: int = 0
    #: True when compaction was needed on the last turn and did not happen. The
    #: conversation still works; it is growing without a ceiling.
    compaction_failed: bool = False
    #: The task the last reply handed to the agent, or "". Set by ``send`` from
    #: the ``hand_off`` tool call, read by ``chat._offer_agent``.
    #:
    #: ── WHY A FIELD AND NOT A RETURN VALUE ───────────────────────────────
    #: ``send`` returns ``str`` and three callers depend on that -- the chat
    #: loop, ``cli.cmd_ask`` and ``memory.propose``. Widening its return type
    #: for one new fact is the nine-edits-to-answer-one-question trade
    #: ``llm.Completion``'s own docstring declines.
    #:
    #: ``compaction_failed`` above is the same shape and the precedent: one
    #: extra thing the caller needs to know about the turn that just happened,
    #: carried on the session rather than threaded through the signature.
    #:
    #: Cleared at the top of every ``send``, which is the obligation a field
    #: like this owes -- a reader cannot tell a stale value from a fresh one.
    #: Not persisted: it describes one turn, and a hand-off that outlived its
    #: conversation would be offered again on resume.
    pending_handoff: str = ""
    #: Everything ever said, in order — the durable record, never compacted.
    #: `turns` is the *working context* and shrinks when compaction folds it;
    #: this does not. Writing `turns` to disk meant a compaction overwrote the
    #: transcript with its own summary, destroying the original text. Losing it
    #: from context is the feature; losing it from disk was data loss.
    log: list[Turn] = field(default_factory=list)
    #: One line describing what context was loaded, for ``/context``. Kept here
    #: so reporting it never rebuilds the prefix — rebuilding is what breaks the
    #: byte-identical guarantee this whole module is arranged around.
    context_summary: str = ""
    #: Where the agent works for this conversation. Empty means "not asked yet".
    #:
    #: Here for the same reason ``context_summary`` is: a fact about the
    #: conversation that is not a turn, and that nothing should have to
    #: reconstruct. ``run_agent`` passed no ``root``, so the agent worked in the
    #: cwd of the ``mj`` process — arbitrary when launched from the tray, and
    #: ``_offer_plan``'s docstring has carried that as an open complaint:
    #: being offered one keystroke to approve "refactor src/parser.py" against
    #: who-knows-where is not the same as typing a task where you already are.
    #:
    #: Unlike its neighbours here, this one *is* persisted — see ``save``. The
    #: others describe the process; this describes the work, and the whole point
    #: is that resuming a conversation returns you to its project.
    directory: str = ""
    #: The rendered context the prefix was built from, for ``refresh_date``.
    #:
    #: Stored rather than rebuilt. ``context.build`` rereads memory and activity
    #: and would produce different bytes, which is the one thing this module is
    #: arranged around not doing. Keeping the render means the prefix can be
    #: reassembled from identical inputs with one field changed.
    context_text: str = ""
    #: The date the frozen prefix states, as the prefix spells it.
    #:
    #: Needed because the prefix is text: there is no way to ask it what date it
    #: claims. Empty on a session built without it, which makes ``refresh_date``
    #: a no-op — every existing caller and test keeps working.
    system_date: str = ""

    def messages(self) -> list[dict]:
        """The full request body: frozen prefix, then every turn in order."""
        return [{"role": "system", "content": self.system}] + [
            {"role": t.role, "content": t.content} for t in self.turns
        ]

    def transcript(self) -> str:
        """The conversation as plain text, for memory proposals and scaffolding.

        Reads ``log``, not ``turns``. Compaction shrinks the working context on
        purpose, but this feeds `/remember` and `/build` — the two moments a
        session decides what to keep permanently. Handing those a summary of
        what was said, rather than what was said, is the wrong input at exactly
        the wrong time.
        """
        source = self.log or self.turns
        return "\n\n".join(
            f"{'Me' if t.role == 'user' else 'Majordomo'}: {t.content}"
            for t in source
        )


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Size and compaction
# ---------------------------------------------------------------------------


def is_summary(turn: Turn) -> bool:
    """Is this turn the folded notes ``compact`` wrote?

    By the field, and only the field. ``SUMMARY_MARKER`` is what the *model*
    reads; ``kind`` is how Python recognises the turn, and they used to be the
    same thing — matched with ``startswith`` on content, so a turn that merely
    began with the prefix was given priority budget in the briefing, exempted
    from folding, and handed to the reducer as notes to reproduce. Verified
    reachable by typing it.

    Transcripts written before ``kind`` existed are upgraded by ``load_turns``
    rather than tolerated here. That is deliberate: a fallback *in this
    predicate* would have to accept the prefix from any turn, which is the
    ambiguity it is supposed to remove. At the boundary it applies once, to the
    first turn, which is the only place ``compact`` ever writes one.

    Three callers, one rule. They were three copies of the ``startswith``.
    """
    return turn.kind == markers.SUMMARY_KIND


def estimate_tokens(session: Session) -> int:
    """Rough size of the next request. Four chars per token, as in the router."""
    total = len(session.system)
    for turn in session.turns:
        total += len(turn.content)
    return total // 4


def needs_compaction(session: Session, config: Config) -> bool:
    # Through `limits` rather than off the config field: `0` there means "derive
    # it from the model's context window", and this is one of the two places
    # that must not see the sentinel. Memoised per process, so reading it here
    # once per message costs nothing after the first.
    from majordomo import limits

    return estimate_tokens(session) > limits.chat_threshold(config)


def _recent_to_keep(session: Session, config: Config) -> int:
    """How many recent turns can stay verbatim and still leave room to shrink.

    Walks back from the newest turn, taking turns while they fit in half the
    threshold. Half rather than all of it because compacting down to exactly the
    limit means compacting again on the very next message.
    """
    # The same number `needs_compaction` triggers on, halved. A limit has to be
    # expressed in the units of its trigger: taking the derived value here and
    # the raw field there would mean folding against one number and measuring
    # against another.
    from majordomo import limits

    budget = max(limits.chat_threshold(config) // 2, 1)
    kept = 0
    used = 0
    for turn in reversed(session.turns):
        used += len(turn.content) // 4
        if used > budget and kept >= MIN_RECENT_TURNS:
            break
        kept += 1
        if kept >= KEEP_RECENT_TURNS:
            break
    return max(MIN_RECENT_TURNS, kept)


def compact(session: Session, config: Config) -> bool:
    """Fold the older turns into one summary, keeping recent ones verbatim.

    Deliberately the same shape as ``coordinator.reduce_source``: hand the
    oversized part to the reducer model, keep a stated note that it happened.
    Returns whether anything was folded.

    A failed summarisation is not fatal — the conversation continues uncompacted
    and simply costs more. Dropping turns because a summary call failed would
    silently lose the thing the user came for.

    How many turns stay verbatim adapts to how big they are. It used to be a
    flat eight, with a guard refusing to compact below ten turns — but the
    *trigger* is token count, so a conversation of four pasted files crossed the
    threshold, hit the guard, and could never compact again. It just grew until
    the provider rejected it. Anything that can grow without bound needs its
    limit expressed in the same units as its trigger.
    """
    from majordomo.llm import LLMError, MissingApiKey, complete

    keep = _recent_to_keep(session, config)
    if len(session.turns) <= keep:
        return False

    old = session.turns[:-keep]
    recent = session.turns[-keep:]

    # A previous summary is carried separately, never re-summarised as if it
    # were conversation. Folding it back into the body means every compaction
    # re-compresses the last one: a telephone game, where a 450-character
    # distillation competes with 6,000-character answers and loses a little each
    # round. Measured — a fact stated in turn one survived the first compaction
    # and was gone by the third.
    carried = ""
    if old and is_summary(old[0]):
        carried = old[0].content[len(SUMMARY_MARKER) :].strip()
        old = old[1:]
        if not old:
            return False          # nothing new to fold; leave the notes alone

    body = "\n\n".join(
        f"{'Me' if t.role == 'user' else 'You'}: {t.content}" for t in old
    )

    instructions = (
        "You are maintaining running notes on a conversation. The notes "
        "replace the turns they cover, so anything you leave out is gone.\n\n"
        "Keep:\n"
        "- Facts the user stated about themselves, their work, their "
        "preferences or their situation — names, numbers, dates, tools, "
        "anything they said to remember.\n"
        "- Decisions made and constraints agreed.\n"
        "- Questions still open.\n\n"
        "Drop pleasantries, and explanations the user asked for and received "
        "— those were answers, not context.\n\n"
        "Write notes, not prose.\n\n"
    )
    if carried:
        instructions += (
            "These are the existing notes. Reproduce every fact in them, "
            "changing one only if the new exchanges below correct it:\n\n"
            f"{carried}\n\n"
            "New exchanges to fold in:\n\n"
        )
    else:
        instructions += "Conversation to summarise:\n\n"

    try:
        summary = complete(
            [{"role": "user", "content": instructions + body}],
            config.brain,
            config.brain.reducer_model,
        )
    except (LLMError, MissingApiKey):
        # A summary we cannot get is not fatal — the conversation continues
        # uncompacted and simply costs more. Raising here would lose it.
        return False

    cleaned = (summary or "").strip()
    if not cleaned:
        return False

    session.turns = [
        Turn(
            role="user",
            # `SUMMARY_MARKER`, not a copy of its text. This was the literal
            # spelled out again, in the one function that writes it — so the
            # constant and the string it is meant to be could have drifted and
            # only a reader would ever have noticed.
            content=f"{SUMMARY_MARKER}\n\n{cleaned}",
            at=_now(),
            # What `is_summary` actually reads. The marker above is for the
            # model; this is for Python, and conflating the two is what let a
            # typed line be mistaken for folded notes.
            kind=markers.SUMMARY_KIND,
        ),
        *recent,
    ]
    session.compactions += 1
    return True


# ---------------------------------------------------------------------------
# Talking
# ---------------------------------------------------------------------------


class ChatFailed(Exception):
    """A conversation operation failed, leaving the transcript intact.

    Raised by ``send`` when the model call fails — try again — and by
    ``delete_session`` when a file would not go. One typed error for the module
    rather than one per operation: ``cli`` catches it at the outermost layer and
    prints it, and what it needs to know is "this failed and here is why".
    """


def refresh_date(session: Session, today: str = "") -> bool:
    """Rebuild the frozen prefix if the date it states is no longer today.

    ── WHY THIS EXISTS AND WHY IT IS NOT PER TURN ───────────────────────────
    ``new_session`` resolves the date once and says why: re-resolving per turn
    changes the prefix per turn, which costs the prefix cache on every single
    request. That arithmetic is right and nothing here disturbs it.

    What it does not cover is a session left open **across midnight**, which in
    a terminal REPL is ordinary use. The stop stamp on an agent report is
    written when the report is composed, so the two clocks drift apart in the
    worst direction:

        prefix says : Today's date is 08 November 2026.
        report says : (the agent stopped at 00:40 on 09 Nov: …)

    ``prompts._PAST_FAILURES`` then tells the model to read that stamp against
    "today's date above" — and a report dated *after* today fails that
    comparison in the direction that makes a six-hour-old failure look like the
    present. The spent-daily-allowance case is exactly where "it is past
    midnight, the quota reset" is the inference wanted.

    So: rebuilt only when the date has actually changed, which costs **the same
    one cache miss per day** ``_TODAY`` already budgets for, and the turns are
    untouched. Returns whether it rebuilt, for the caller and the tests.
    """
    today = today or date.today().strftime("%d %B %Y")
    if not session.system_date or today == session.system_date:
        return False
    from majordomo import prompts

    # From the stored render, not a fresh `context.build` — see `context_text`.
    session.system = prompts.build_chat_system_prompt(
        session.context_text, today=today
    )
    session.system_date = today
    return True


def send(session: Session, text: str, config: Config, kind: str = "", *, on_token=None) -> str:
    """Add a user turn, get a reply, add it. Raises ChatFailed on a bad call.

    On failure the user turn is removed again, so a retry does not stack two
    copies of the same message into the history.

    Args:
        kind:     recorded on the turn, for content whose origin cannot be read
                  back out of it. See ``Turn.kind``.
        on_token: when provided, called as ``on_token(chunk: str)`` for each
                  streamed text chunk as it arrives. ``None`` uses the blocking
                  ``complete_detailed`` path unchanged — all existing callers
                  get the same behaviour they always had.
    """
    from majordomo import tools
    from majordomo.llm import LLMError, MissingApiKey, as_text, complete_detailed, stream_complete_detailed

    # Cleared first, every time. A hand-off left over from the previous turn
    # would fire on this one -- the reader cannot tell a stale field from a
    # fresh one, so the writer has to.
    session.pending_handoff = ""

    # Beside the clear above, and for a related reason: both are facts on the
    # session that a reader cannot tell stale from fresh, so the writer checks
    # them once per turn. A no-op on every turn but the first after midnight.
    refresh_date(session)

    asked_at = _now()
    session.turns.append(Turn(role="user", content=text, at=asked_at, kind=kind))

    if needs_compaction(session, config):
        # Recorded rather than discarded. Compaction failing is the one problem
        # here that gets worse the longer it goes unnoticed: every turn after it
        # is larger than the last, and the visible symptom arrives only when the
        # provider rejects the request outright. `/context` reports this.
        session.compaction_failed = not compact(session, config)

    try:
        completion = stream_complete_detailed(
            session.messages(),
            config.brain,
            config.brain.chat_model,
            tools=tools.chat_schemas(),
            on_token=on_token,
        )
    except (LLMError, MissingApiKey) as exc:
        # MissingApiKey is a bare Exception, not an LLMError. `cmd_do` and
        # `/agent` were both given guards; this — every ordinary message you
        # type — was not, so the first one with no key killed the REPL and the
        # exit-path save() never ran. Treated as ChatFailed because the outcome
        # is the same from here: the turn is rolled back and you keep the
        # conversation. The message names the variable, so it is still fixable.
        session.turns.pop()
        raise ChatFailed(str(exc)) from exc

    for call in completion.tool_calls:
        if call.name == tools.HANDOFF_TOOL.name:
            # The whole task, in one field, with no first-line rule anywhere
            # near it. `tools.HANDOFF_TOOL` records what the sentence this
            # replaces cost. A malformed argument blob arrives as
            # `__malformed__` and leaves this empty, which reads as "no
            # hand-off" -- the safe direction, since the alternative is handing
            # the agent a task nobody can see.
            session.pending_handoff = as_text(call.arguments.get("task")).strip()

    # Read **before** the substitution below, which is why this loop moved above
    # it. `prompts._NO_TOOLS` tells the model to say nothing about a hand-off --
    # "your reading of the problem, a caveat, or nothing at all" -- so empty
    # text beside a `hand_off` call is the instructed behaviour, and
    # "(empty response)" was being printed on the designed path, directly above
    # a working hand-off. It reads as a crash. A genuinely empty reply with no
    # hand-off behind it still needs the placeholder: an empty assistant turn is
    # stored, replayed and resumed as a blank.
    cleaned = (completion.text or "").strip()
    if not cleaned and not session.pending_handoff:
        cleaned = "(empty response)"
    if completion.truncated:
        # Said, and stored, because "what is stored is what you were shown" is
        # the rule this module is arranged around — and because the model sees
        # this turn again next time, where "I was cut off" is useful context
        # rather than noise.
        #
        # This is not hypothetical: a 12,450-character reply in a real
        # conversation here ended mid-comment at `const COOLDOWN_MS = 30000; //`
        # and nothing mentioned it, so the next message carried on as though
        # the answer had been complete.
        cleaned += f"\n\n{CUT_OFF_NOTICE}"

    answer = Turn(role="assistant", content=cleaned, at=_now())
    session.turns.append(answer)
    # Appended only now, so a failed call leaves nothing half-written.
    session.log.append(Turn(role="user", content=text, at=asked_at, kind=kind))
    session.log.append(answer)
    return cleaned


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


#: The key a header line carries. One line, at the top, holding facts about the
#: conversation rather than something said in it.
#:
#: The format was one JSON object per ``Turn`` and nothing else. This is an
#: addition rather than a format change in any way a reader has to care about,
#: because ``load_turns`` already skips every line it does not recognise — it
#: requires ``role`` to be user or assistant — so a transcript written by this
#: version still loads in one written before it. That silent-skip is the same
#: property the ``Turn.kind`` upgrade was careful to preserve.
#:
#: Deliberately **not** a ``Turn``. Smuggling the directory in as one would put
#: it in ``messages()`` and in ``transcript()``, which feed the model, `/build`'s
#: brief and the memory proposer — so the agent's working directory would become
#: something the model reads as conversation.
HEADER_KEY = "session"


def save(session: Session) -> None:
    """Write the transcript. Never raises — a chat is worth more than a log."""
    if session.path is None:
        return
    try:
        session.path.parent.mkdir(parents=True, exist_ok=True)
        with open(session.path, "w", encoding="utf-8") as fh:
            if session.directory:
                header = {HEADER_KEY: {"directory": session.directory}}
                fh.write(json.dumps(header, ensure_ascii=False) + "\n")
            for turn in session.log:
                fh.write(json.dumps(turn.to_json(), ensure_ascii=False) + "\n")
    except OSError:
        pass


#: Fields a saved run carries, and the only shape ``load_run`` accepts.
_RUN_FIELDS = ("task", "root", "messages", "notes", "turns_used")


def run_path(session: Session) -> Path | None:
    """Where this conversation's unfinished agent run is kept, or ``None``.

    Beside the transcript and named after it, so the two are obviously one
    conversation's worth of state and ``/forget`` has one directory to clear.
    ``None`` for a session with no file — nothing to resume *into*, since the
    conversation itself is not being kept either.
    """
    if session.path is None:
        return None
    return session.path.with_suffix(".run.json")


def save_run(
    session: Session,
    task: str,
    root: str,
    messages: list[dict],
    notes: str = "",
    turns_used: int = 0,
) -> None:
    """Keep an unfinished run's conversation, so it can be picked up exactly.

    ── WHAT THIS REPLACES ───────────────────────────────────────────────────
    ``agent.run``'s message list was a local that died with the call, so a run
    stopped at the step cap reached the next one as ``agent.digest``'s summary —
    *"read: page.tsx, edited: page.tsx"*. Accurate, and not the same thing as
    having read the file: measured, a continued run re-read twelve files to
    re-learn what the first already knew. ``digest`` exists because the
    alternative was nothing at all; this is the alternative it was standing in
    for.

    Every element is a plain dict — ``llm.Reply.raw`` is documented as "the
    message exactly as the API sent it" — so this is JSON, not a new format.

    **Only for a run that did not finish.** A resumable state that outlives its
    task is a trap: the next ``continue`` would re-run work that is already
    done. ``clear_run`` is called on every clean finish, and this file is
    overwritten rather than appended to, so one conversation has at most one.

    Never raises, for ``save``'s reason: a conversation is worth more than a
    log, and a resume is worth less than either.
    """
    path = run_path(session)
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "task": task,
                    "root": root,
                    "messages": messages,
                    "notes": notes,
                    "turns_used": turns_used,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    except (OSError, TypeError, ValueError):
        # `TypeError` as well as `OSError`: the messages come from a provider,
        # and one that puts something unserialisable in an assistant message
        # would otherwise take the conversation down on the way out of a run
        # that had already succeeded at everything else.
        pass


def load_run(session: Session) -> dict | None:
    """This conversation's unfinished run, or ``None``.

    Validated rather than trusted. The file is ours, but it is on disk between
    two processes: a half-written one from a killed `mj`, or one from a version
    that stored a different shape, must read as "nothing to resume" rather than
    as a run with no messages — which `agent.run` would send to a provider as
    an empty conversation.
    """
    path = run_path(session)
    if path is None or not path.is_file():
        return None
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(saved, dict) or any(f not in saved for f in _RUN_FIELDS):
        return None
    messages = saved.get("messages")
    if not isinstance(messages, list) or not messages:
        return None
    if not all(isinstance(m, dict) for m in messages):
        return None
    if not str(saved.get("task") or "").strip():
        return None
    return saved


def clear_run(session: Session) -> None:
    """Forget any unfinished run. Called when one finishes, and by ``/forget``."""
    path = run_path(session)
    if path is None:
        return
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def load_directory(path: Path | str) -> str:
    """The project directory a saved conversation was working in, if it said.

    Separate from ``load_turns`` rather than returned alongside it: that
    function has one job and a dozen callers, and every one of them wants a
    list of turns. Never raises, and returns ``""`` for every transcript
    written before the header existed.
    """
    target = Path(path)
    if not target.is_file():
        return ""
    try:
        with open(target, encoding="utf-8") as fh:
            first = fh.readline()
    except OSError:
        return ""
    try:
        decoded = json.loads(first.strip().lstrip("﻿"))
    except ValueError:
        return ""
    if not isinstance(decoded, dict):
        return ""
    header = decoded.get(HEADER_KEY)
    if not isinstance(header, dict):
        return ""
    directory = header.get("directory")
    return directory if isinstance(directory, str) else ""


def load_turns(path: Path | str) -> list[Turn]:
    """Read a saved transcript. Never raises; bad lines are skipped."""
    target = Path(path)
    if not target.is_file():
        return []
    try:
        raw = target.read_text(encoding="utf-8")
    except OSError:
        return []
    if raw.startswith("﻿"):
        raw = raw[1:]

    turns: list[Turn] = []
    for line in raw.split("\n"):
        trimmed = line.strip()
        if not trimmed:
            continue
        try:
            decoded = json.loads(trimmed)
        except ValueError:
            continue
        role = decoded.get("role")
        content = decoded.get("content")
        if role in ("user", "assistant") and isinstance(content, str):
            turns.append(
                Turn(
                    role=role,
                    content=content,
                    at=str(decoded.get("at") or ""),
                    kind=str(decoded.get("kind") or ""),
                )
            )

    # One-time upgrade for transcripts written before `Turn.kind` existed.
    #
    # Those have the marker in their content and no field, and `compact` has to
    # keep carrying them forward or it re-summarises an existing summary — a
    # telephone game this module has measured losing a turn-one fact by the
    # third round.
    #
    # Here rather than in `is_summary`, and only on the **first** turn, which is
    # the only place `compact` ever writes one. A fallback inside the predicate
    # would have to accept the prefix from any turn, which is exactly the
    # ambiguity the field was added to remove.
    if turns and not turns[0].kind and turns[0].content.startswith(SUMMARY_MARKER):
        turns[0] = replace(turns[0], kind=markers.SUMMARY_KIND)

    # The same upgrade for hand-offs, which gained their field a round later.
    #
    # Without it `/continue` denies every run that happened before the field
    # existed, which is every run any real transcript holds -- including the
    # capped run the command was built to continue.
    #
    # It costs exactly what the field was added to remove, and only here: a
    # one-line paste beginning with the prefix, stored before today, is
    # upgraded too. Bounded deliberately to turns being read off disk, so a
    # live session has no such fallback, and narrow because it needs a crafted
    # paste already sitting in an old transcript. Unlike the summary upgrade
    # above this cannot be pinned to one position -- a conversation has as many
    # hand-offs as it had runs -- so the role check is what is left carrying it.
    for i, turn in enumerate(turns):
        if (
            turn.role == "user"
            and not turn.kind
            and turn.content.startswith(markers.ASKED_THE_AGENT)
        ):
            turns[i] = replace(turn, kind=markers.HANDOFF_KIND)

    return turns


def saved_sessions() -> list[Path]:
    """Every saved transcript, oldest first. Never raises."""
    directory = chats_dir()
    if not directory.is_dir():
        return []
    try:
        return sorted(directory.glob("*.jsonl"))
    except OSError:
        return []


def delete_session(path: Path) -> bool:
    """Remove one saved transcript. Returns whether it existed.

    Shaped like ``memory.delete_memory``: a bool for "there was nothing there",
    a typed error for "there was, and it would not go". The difference between
    those two is the difference between a typo and a problem, and a caller that
    cannot tell them apart reports the wrong one.

    Simpler than its model in one respect — memories carry an INDEX.md that has
    to be regenerated, and the chats directory is its own index.

    No longer one unlink, though: a conversation can have an unfinished agent
    run saved beside it, and ``/forget`` means *for good*. Leaving that behind
    would keep a transcript's worth of the model's own words -- file contents,
    commands, their output -- in a file named after a conversation the user
    asked to be rid of.

    Raises:
        ChatFailed: the file exists but could not be removed.
    """
    if not path.is_file():
        return False
    try:
        path.unlink()
    except OSError as exc:
        raise ChatFailed(f"could not delete {path.name}: {exc}") from exc
    try:
        # Best-effort, and after the transcript. The transcript going is what
        # "deleted" means; a leftover run file is tidiness, and failing the
        # whole delete over it would report a conversation as still there when
        # it is not.
        path.with_suffix(".run.json").unlink(missing_ok=True)
    except OSError:
        pass
    return True


def latest_transcript() -> Path | None:
    """The most recent chat that has anything in it.

    Empty ones are skipped rather than returned. ``run`` no longer writes them,
    but any already on disk would still sort newest and shadow real work — and
    "resume" restoring nothing is a worse answer than reaching one file further
    back. Nothing is deleted here; an empty file is ignored, not cleaned up.
    """
    for path in reversed(saved_sessions()):
        if load_turns(path):
            return path
    return None


def find_session(session_id: str) -> Path | None:
    """A saved chat by id or unique prefix, the way ``mj resume`` matches.

    Returns None for both "no match" and "several matches" — the caller reports
    which, since the two need different advice.
    """
    matches = [p for p in saved_sessions() if p.stem.startswith(session_id)]
    return matches[0] if len(matches) == 1 else None


def match_count(session_id: str) -> int:
    return sum(1 for p in saved_sessions() if p.stem.startswith(session_id))


def describe_session(path: Path) -> str:
    """One line for ``mj chat --list``: when, how long, what it opened with."""
    turns = load_turns(path)
    opener = next((t.content for t in turns if t.role == "user"), "")
    opener = " ".join(opener.split())[:60] or "(empty)"
    return f"{path.stem}  {len(turns):>3} turns  {opener}"


def _new_transcript_path() -> Path:
    return chats_dir() / f"{datetime.now(timezone.utc):%Y%m%d-%H%M%S}.jsonl"


def new_session(
    config: Config,
    resume: bool = False,
    transcript: Path | None = None,
) -> Session:
    """Build a session: frozen prefix, optionally with prior turns restored.

    ``transcript`` names a specific saved chat to continue; ``resume`` without
    one continues the most recent.
    """
    from majordomo import context as context_mod
    from majordomo import limits, prompts

    # Resolved once, here, where a conversation begins. Every later read — once
    # per message in `needs_compaction` — is a dict hit, so a registry lookup
    # cannot land between two turns the user is waiting on. Warmed before the
    # resume check below, which is itself a caller.
    limits.chat_threshold(config)

    ctx = context_mod.build(config)
    # Resolved once, when the conversation begins, and then frozen with the rest
    # of the prefix: re-resolving it per turn is what would cost the prefix
    # cache, and `prompts._TODAY` has the arithmetic. A session left open across
    # midnight is the one case that is not a trade but a contradiction -- see
    # `refresh_date`, which is why the render and the date are kept below.
    context_text = ctx.render()
    today = date.today().strftime("%d %B %Y")
    system = prompts.build_chat_system_prompt(context_text, today=today)

    turns: list[Turn] = []
    path: Path | None = transcript

    if path is None and resume:
        path = latest_transcript()

    if path is not None:
        turns = load_turns(path)
    else:
        path = _new_transcript_path()

    session = Session(
        system=system,
        turns=turns,
        log=list(turns),
        path=path,
        context_summary=ctx.summary(),
        # Resuming returns to the project, not to wherever `mj` was launched
        # from. Empty for a new conversation and for any transcript written
        # before the header existed, which is the "not asked yet" state.
        directory=load_directory(path),
        # Kept so `refresh_date` can rebuild the prefix from identical inputs.
        context_text=context_text,
        system_date=today,
    )

    # A resumed conversation arrives at full length, because the file is the
    # record and the record is never compacted. Fold it back down now rather
    # than on the first message: otherwise every resume re-sends the whole
    # history once, at full price, before deciding it was too long.
    if turns and needs_compaction(session, config):
        session.compaction_failed = not compact(session, config)

    return session


def clear(session: Session) -> None:
    """Start a fresh conversation without leaving, or reloading context.

    The frozen system prefix is deliberately *kept*. Rebuilding it would reread
    memory and activity and produce different bytes, which breaks the
    byte-identical guarantee ``context.py`` is arranged around — the whole
    reason the prefix is assembled once. Clearing is about the turns.
    """
    session.turns = []
    session.log = []
    session.compactions = 0
    session.compaction_failed = False
    session.path = _new_transcript_path()
    # `directory` is deliberately **kept**, where ``switch_to`` replaces it.
    # `/help` describes this as "a fresh conversation, keeping the same loaded
    # context", and which project you are working in is loaded context. Clearing
    # is about the turns; switching is about which conversation you are in, and
    # that is a different question with a different answer.


def pick_conversation(write, stream=None, prompt="Which conversation?") -> Path | None:
    """Let the user choose a saved conversation. Returns a path, or None.

    ── WHY HERE AND NOT IN ``cli`` ──────────────────────────────────────────
    It started in ``cli``, on the grounds that reaching *up* from here to the
    REPL would pull the whole thing in for two functions. That reasoning was
    sound and the conclusion was not: it left the REPL importing ``cli``, and
    ``cli``'s own docstring describes it as the outermost layer — the one module
    that catches the typed exceptions raised below it. Nothing had imported it
    before, and ``cmd_chat`` imports ``chat``, so the result was a
    chat → cli → chat cycle that worked only because both imports sit inside
    functions.

    This is three lines of orchestration over ``saved_sessions``,
    ``describe_session`` and ``keys.choose`` — all of which are *below* both
    callers. Here it is importable by either with no cycle at all.

    Args:
        write: where to report having nothing to offer. ``safe_print`` from the
            CLI, ``terminal.write`` from the REPL — the seam that was the only
            real reason this lived in ``cli``.
        stream: where the picker draws. Defaults to stdout; a test aims it at a
            fake screen.
        prompt: the question. Defaulted so ``--resume`` and ``/resume`` are
            untouched, and overridden by the delete, because a picker that looks
            identical for "which one do you want back" and "which one shall I
            destroy" is a trap — the one keystroke that tells them apart is the
            one somebody presses without reading.
    """
    from majordomo import keys

    saved = list(reversed(saved_sessions()))   # newest first
    if not saved:
        write("No saved conversations yet.")
        return None

    try:
        index = keys.choose(
            prompt,
            [describe_session(path) for path in saved],
            stream=stream,
        )
    except KeyboardInterrupt:
        write("")
        return None

    return None if index is None else saved[index]


def switch_to(session: Session, transcript: Path) -> int:
    """Load a saved conversation into this session. Returns how many turns.

    The counterpart to ``clear``, and it keeps the frozen system prefix for the
    same reason: rebuilding it would reread memory and activity and produce
    different bytes, breaking the byte-identical guarantee the whole prefix is
    arranged around. Switching is about the turns.

    The conversation being left is **not** saved here — the caller does that
    first, so that a failure to read the new transcript cannot cost you the one
    you were in.
    """
    turns = load_turns(transcript)
    session.turns = list(turns)
    session.log = list(turns)
    session.compactions = 0
    session.compaction_failed = False
    session.path = transcript
    # Read from the conversation being switched *to*, and assigned
    # unconditionally so an older transcript's empty value clears the one being
    # left. Leaving it would point the agent at the previous conversation's
    # project while you read a different one — which is worse than not knowing,
    # because the directory is then stated confidently and wrong.
    session.directory = load_directory(transcript)
    return len(turns)


# ---------------------------------------------------------------------------
# The REPL
# ---------------------------------------------------------------------------
