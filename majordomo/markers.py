"""Every structural marker, and what each one owes.

A **marker** here is a literal string this project writes into a prompt or a
transcript and later recognises: ``NEEDS_AGENT:``, a document fence, the
summary prefix. They are how a model's intent crosses back into Python without
a tool call, and they are the reason this file exists.

── WHY A REGISTRY ───────────────────────────────────────────────────────────
There are twelve of them across four modules, and each carries three
independent obligations:

1. **Who parses it**, and — the part that matters — *what* they parse it out of.
   A marker read from the model's own reply is safe to leave alone. A marker
   read from stored content is not, because stored content can contain a file
   somebody else wrote.
2. **Is it defanged** where untrusted text enters, i.e. is it in
   ``prompts.wrap_document``'s loop.
3. **Does it survive folding** — a marker that means something to ``compact``
   has to still mean it after the history shrinks.

Those were answered one marker at a time, and that is where the defects came
from. Every one of these was "the obligation nobody wrote down":

- ``TASK_SUMMARY_MARKER`` was not in the defang loop, so a conversation that
  mentioned it destroyed the agent's task and left a prompt-injection fence
  unclosed.
- ``PROPOSED_PLAN:`` did not use ``_outside_fences``, so a reply *explaining*
  the protocol was offered for execution.
- The leaked-call stripper lived inside the branch the plan path skipped, so a
  raw tool-call block reached the screen and the transcript.
- ``SUMMARY_MARKER`` is matched with ``startswith`` against a turn's content,
  so a turn beginning with it was given priority budget, exempted from folding,
  and fed to the reducer as notes to reproduce.

The table below turns "did I remember?" into "is the row filled in?", and
``test_markers.py`` iterates it so a new marker cannot be added without
answering all three.

── WHY THE TOKENS LIVE HERE ─────────────────────────────────────────────────
Because a registry that names its rows in a second place is two encodings of
one fact — exactly what it exists to prevent. The modules that used to own
these import them from here and re-export them, so every existing
``prompts.NEEDS_AGENT_MARKER`` keeps resolving. This module imports nothing
from the package, so it cannot be part of a cycle.
"""
from __future__ import annotations

from dataclasses import dataclass

# ---------------------------------------------------------------------------
# The tokens
# ---------------------------------------------------------------------------

#: The model asks for the coding agent. Parsed by ``prompts.needs_agent``.
NEEDS_AGENT_MARKER = "NEEDS_AGENT:"

#: The model asks for something to be remembered. Parsed by
#: ``prompts.wants_remembered``, then offered — never written unattended.
REMEMBER_MARKER = "REMEMBER:"

#: The model asks for a *stored* memory to be deleted, by name. Parsed by
#: ``prompts.wants_forgotten``, then offered — never deleted unattended.
#:
#: The mirror of ``REMEMBER_MARKER``, and it exists because the save half had
#: no inverse. Measured: a memory said the user was "a full-stack developer at
#: TCS", which was wrong; he corrected it, and the model answered *"I'll
#: disregard it going forward"* — a promise it had no mechanism to keep. The
#: file was in every prefix the next morning. ``memory.delete_memory`` and ``mj
#: remember --forget`` both existed; neither was reachable from the conversation
#: where the error shows up.
#:
#: It carries a **name**, not a fact, because that is what deletion takes and
#: because the names are already in front of the model: ``memory.read_index``
#: renders ``- [slug] description`` into the prefix.
FORGET_MARKER = "FORGET:"

#: A plan the model thinks is worth carrying out, bracketed. Parsed by
#: ``prompts.proposed_plan``.
PLAN_OPEN = "PROPOSED_PLAN:"
PLAN_CLOSE = "END PLAN"

#: A file or a pasted block, fenced so the model treats it as material rather
#: than as instructions. ``DOCUMENT_OPEN`` carries the name.
DOCUMENT_OPEN = "<<<DOCUMENT {name}>>>"
DOCUMENT_CLOSE = "<<<END DOCUMENT>>>"

#: The conversation an agent task came out of. ``chat.agent_briefing`` fills it.
BACKGROUND_OPEN = "<<<EARLIER CONVERSATION>>>"
BACKGROUND_CLOSE = "<<<END EARLIER CONVERSATION>>>"

#: Folded notes inside an agent's seed. Written by ``agent.run``.
TASK_SUMMARY_MARKER = "[Earlier in this task, summarised]"

#: Heads the numbered steps ``prompts.steps_in`` found in the task, in the seed.
#:
#: A label, like ``TASK_SUMMARY_MARKER``, and written for the same reason: the
#: model needs a stable name for the block so a later turn can refer to "the
#: steps in this task" and mean something definite.
TASK_STEPS_MARKER = "[the steps in this task]"

#: Folded notes as a chat turn. Written by ``session.compact``.
SUMMARY_MARKER = "[Earlier in this conversation, summarised]"

#: Appended by ``session.send`` when the provider reported ``finish_reason:
#: "length"`` — the reply stopped because it ran out of budget, not because the
#: model had finished.
#:
#: A sentence rather than a token on purpose: nothing parses it back, so it has
#: no control flow to hijack. The *fact* lives in
#: ``llm.Completion.finish_reason``, a field; this is only how it is said.
CUT_OFF_NOTICE = (
    "[cut off here - the reply reached its length limit. Ask for the rest.]"
)

#: What the hand-off offer *became*, written into the turn once it is answered.
#:
#: The offer used to be stored as it was shown — "That needs the agent, which
#: can read and change files here." plus the indented task — which turned the
#: conversation into a worked example of a hand-off **without the marker**.
#: Measured on 2026-10-24 across 8 transcripts: 16 offer-shaped assistant turns,
#: none carrying ``NEEDS_AGENT_MARKER``. The model imitated the shape, the
#: imitation had no marker, ``classify_reply`` returned ``None``, and no offer
#: fired. In one 84-turn conversation 3 of 7 offers were duds, all three after
#: the examples had accumulated — the user said "go ahead" three times into a
#: prompt that was never shown.
#:
#: Worse than imitable: it contradicted the instruction. ``prompts._NO_TOOLS``
#: tells the model its *entire reply* must be the one marker line with "nothing
#: after it", and the stored turn showed it that its own last hand-off was two
#: paragraphs of prose instead.
#:
#: So the stored turn now records the outcome, in the past tense, and nothing in
#: the history is shaped like a pending offer. Square brackets because that is
#: already this package's mark for a fact about the process rather than
#: something said — ``[I asked the agent to: …]``,
#: ``[the user pasted N lines here]``.
HANDED_OFF = "[Handed to the agent.]"
DECLINED_HANDOFF = "[Not handed to the agent - /agent to run it.]"

#: Accepted, and then nothing ran. The third answer, and it was missing.
#:
#: ``HANDED_OFF`` and ``DECLINED_HANDOFF`` covered "it ran" and "you said
#: no", and a hand-off that *could not start* was stored as the first of
#: those. The reachable cases are a key the provider will not accept and
#: anything unexpected escaping the run; an offer with nowhere to work is
#: answered by ``DECLINED_HANDOFF`` one level up, for the reason
#: ``chat.run_agent``'s docstring gives — because the restate happened before the run rather than after it.
#: Measured on a real conversation: two turns reading "[Handed to the
#: agent.]" with nothing after them, on a run that never began.
#:
#: It names ``/agent`` for ``DECLINED_HANDOFF``'s reason, and says nothing
#: changed because that is the question the next turn would otherwise have
#: to ask. The reason itself is appended under it by ``chat._did_not_run``,
#: the way ``agent_trail`` appends — so this stays one greppable constant.
HANDOFF_FAILED = (
    "[the hand-off did not run - nothing was changed. /agent to try again.]"
)

#: The sentence the offer puts on screen. One constant because there were two
#: copies and they had already drifted: ``chat`` said "files here." and ``cli``
#: said "files:". Harmless while neither was stored, and the reason this is
#: shared now is that a stored sentence is what became load-bearing.
OFFER_SENTENCE = "That needs the agent, which can read and change files here."

#: Heads the ``user`` turn ``chat.run_agent`` writes when a run starts.
#:
#: A literal in ``chat`` until ``/continue`` needed to find it again. One
#: constant for ``OFFER_SENTENCE``'s reason, with more at stake: that one was
#: two copies of a sentence nobody parsed, and this one is written by
#: ``run_agent`` and **read back** by ``/continue`` to recover a task. A drift
#: between those two is a command that silently finds nothing.
#:
#: Square brackets because that is this package's mark for a fact about the
#: process rather than something said, and the ``user`` role because it is a
#: record of what was asked — see ``HANDED_OFF`` for why the assistant turn
#: beside it says only that it happened.
ASKED_THE_AGENT = "[I asked the agent to: "

#: How Python recognises that turn. ``ASKED_THE_AGENT`` is the sentence the
#: *model* reads in the transcript; this is the field ``last_handoff`` asks.
#:
#: They were the same thing for one round, matched with ``startswith`` on
#: content, and that is the mistake ``SUMMARY_KIND`` exists to record. The
#: measurement here: ``_as_material`` returns a single line untouched, so a
#: one-line paste beginning with the prefix became an ordinary ``user`` turn,
#: and newest-first meant it outranked the genuine hand-off below it. The
#: ``role != "user"`` check already stopped a model writing itself one; it
#: cannot tell a pasted line from a typed one, because nothing can.
HANDOFF_KIND = "handoff"

#: Said next to the task when the reply had more lines than a hand-off can
#: carry. ``prompts.needs_agent`` takes the first non-blank line and discards
#: the rest, and it discarded them everywhere at once — not in the offer, not
#: in ``turns``, not in ``log``. The user approved a one-part task and nothing
#: in the system still held the other parts.
#:
#: Here rather than in either caller for ``OFFER_SENTENCE``'s reason: chat and
#: ``cli.cmd_ask`` both show the task, both need this beside it, and a
#: near-duplicate is how those two came to disagree about the offer wording.
#:
#: Not stored. The offer is deliberately absent from the transcript, and the
#: stored ``[I asked the agent to: ...]`` is accurate as it stands — the
#: truncated line *is* what was asked. This is for the person who can still
#: say "no, all of it".
DROPPED_LINES = (
    "({count} more line{s} of that reply cannot be carried - a hand-off is "
    "its first line only. Ask again if the rest mattered.)"
)

#: Heads the trail ``agent.digest`` builds, inside the stored agent report.
#:
#: Square brackets for the reason ``HANDED_OFF`` gives: this package's mark for
#: a fact about the process rather than something said. Lowercase and plain
#: because it is read by the *next* agent run, which arrives through
#: ``chat.agent_briefing`` as prose and has no parser to satisfy.
#:
#: It exists because a stopped run reached the next one as nothing at all. The
#: step cap was reported to the user's screen and never stored, so the chat
#: model saw a bare tool result, concluded the agent "hasn't reported back yet",
#: and re-issued a 400-word briefing that re-read twelve files.
DIGEST_MARKER = "[what the run did]"

#: Heads the report for a run that got results and never summarised them.
#:
#: ── WHY THE WORDING IS LOAD-BEARING ──────────────────────────────────────────
#: It read ``[no summary - the last thing it got back]``, which was written for
#: a person looking at a screen. But ``chat.agent_report``'s invariant is that
#: the report is computed once, so this same sentence is handed to the *next
#: chat turn* as the agent's own words, and to the *next agent run* through
#: ``chat.agent_briefing``. A model given a block that opens "no summary" and
#: closes with one line of tool output concludes that nothing came back:
#:
#:     mj > No report from the agent - it's not returning. I've re-issued the
#:          handoff three times with no result.
#:
#: Both halves false, and the second describes something chat cannot do. The
#: trail below it said exactly what had happened; the line above it denied there
#: was anything to say. ``DIGEST_MARKER`` records the same symptom from an
#: earlier cause, which is why this one is worth a row of its own.
#:
#: It must also **stand alone**: ``cli.cmd_do`` prints the report without a
#: trail, deliberately, so this cannot promise that the record is below it.
NO_SUMMARY = (
    "[the agent stopped before writing a summary — this is the last result "
    "it got back]"
)

#: ``Turn.kind`` for the turn ``session.compact`` writes.
#:
#: The marker string is for the *model* to read; this is how Python recognises
#: the turn. They were the same thing, matched with ``startswith`` on content —
#: so a turn that merely began with the prefix was given priority budget in the
#: briefing, exempted from folding, and handed to the reducer as notes to
#: reproduce. Verified reachable by typing it.
#:
#: Same lesson as ``kind="paste"``, which exists because a pasted block and a
#: read file were told apart by re-reading the label out of the text that
#: formatted it in.
SUMMARY_KIND = "summary"

#: Appended by ``tools._truncate`` and recognised by ``tools.was_truncated``.
#: The literal is completed in ``tools``, which owns the character limit.
TRUNCATION_PREFIX = "… truncated at"


# ---------------------------------------------------------------------------
# The obligations
# ---------------------------------------------------------------------------

#: Parsed out of the model's own reply, before anything is stored. Untrusted
#: text cannot reach it, because it has not been quoted back yet.
FROM_REPLY = "reply"

#: Parsed out of stored content — a turn, a seed, a tool result. This is the
#: dangerous one: stored content can hold a file somebody else wrote.
FROM_STORED = "stored"

#: Written for a model to read and never matched again.
WRITE_ONLY = "write-only"


@dataclass(frozen=True)
class Marker:
    """One marker and its three answers.

    Attributes:
        token: the literal.
        source: ``FROM_REPLY``, ``FROM_STORED`` or ``WRITE_ONLY``.
        defanged: broken by ``prompts.wrap_document`` before fenced text is
            stored.
        exempt_because: why it is *not* defanged, when it is not. Required in
            that case, and the point of the whole table — an empty one is a row
            nobody has thought about, which is how every marker defect started.
        survives_folding: ``compact`` must leave it recognisable. A marker that
            steers compaction and is itself foldable is a loop.
    """

    token: str
    source: str
    defanged: bool
    exempt_because: str = ""
    survives_folding: bool = False


#: Every marker, with its three obligations answered.
#:
#: The invariant ``test_markers.py`` enforces: **anything parsed from stored
#: content is defanged, or says why not.** That one line is what the four
#: defects above have in common.
MARKERS: tuple[Marker, ...] = (
    Marker(
        ASKED_THE_AGENT,
        FROM_STORED,
        defanged=False,
        exempt_because=(
            "Written by chat.run_agent and read back by chat.last_handoff, so "
            "defanging it would break the one reader it has -- the same reason "
            "BACKGROUND_OPEN is exempt. What makes that safe is that the "
            "recognition does not depend on the literal at all: last_handoff "
            "matches Turn.kind == HANDOFF_KIND, which only run_agent sets, and "
            "uses the prefix solely to strip the task back out of a turn it has "
            "already identified. A document quoting this sentence is text; a "
            "turn carrying the field is a hand-off."
        ),
    ),
    Marker(NEEDS_AGENT_MARKER, FROM_REPLY, defanged=True),
    Marker(REMEMBER_MARKER, FROM_REPLY, defanged=True),
    Marker(FORGET_MARKER, FROM_REPLY, defanged=True),
    Marker(PLAN_OPEN, FROM_REPLY, defanged=True),
    Marker(PLAN_CLOSE, FROM_REPLY, defanged=True),
    Marker(
        DOCUMENT_CLOSE,
        FROM_STORED,
        defanged=True,
        survives_folding=True,
    ),
    Marker(
        DOCUMENT_OPEN,
        FROM_STORED,
        defanged=True,
        survives_folding=True,
    ),
    Marker(
        BACKGROUND_OPEN,
        FROM_STORED,
        defanged=False,
        exempt_because=(
            "Not in wrap_document's loop because it is not written by it: the "
            "fence is assembled in agent.run and everything that goes near it "
            "is defanged by defang_background below. Two places call that: "
            "chat.agent_briefing, which fills the fence, and tools.project_map, "
            "which sits immediately before it in the same message and is the "
            "reason this row no longer says 'the one place' -- a filename is "
            "untrusted in the same way conversation text is. Defanging the "
            "token here would break the fence agent.run is building."
        ),
    ),
    Marker(
        BACKGROUND_CLOSE,
        FROM_STORED,
        defanged=False,
        exempt_because=(
            "Same reason as BACKGROUND_OPEN: the fence is assembled by "
            "agent.run, and everything placed inside it or immediately before "
            "it goes through defang_background -- chat.agent_briefing for the "
            "conversation, tools.project_map for the file list. Breaking the "
            "token here would corrupt the fence being built."
        ),
    ),
    Marker(
        TASK_SUMMARY_MARKER,
        WRITE_ONLY,
        defanged=False,
        exempt_because=(
            "Nothing parses it any more. It used to be recovered by "
            "partitioning the seed, which destroyed the task whenever the "
            "literal appeared earlier in it; agent.run now holds the notes as "
            "a local, so this is a label for the model and nothing else."
        ),
    ),
    Marker(
        TASK_STEPS_MARKER,
        WRITE_ONLY,
        defanged=False,
        exempt_because=(
            "Nothing parses it, by construction. agent.run writes the block "
            "and prompts.steps_in reads the *task*, never the seed -- which is "
            "deliberate, because TASK_SUMMARY_MARKER's row records what "
            "happened last time something recovered state by partitioning the "
            "seed: a task containing the literal destroyed the task. The step "
            "marks are read back from the tool results instead, where the model "
            "cannot forge them into a user-supplied string."
        ),
    ),
    Marker(
        CUT_OFF_NOTICE,
        WRITE_ONLY,
        defanged=False,
        exempt_because=(
            "Written by session.send onto a reply the provider truncated, and "
            "never matched again — `llm.Completion.finish_reason` is the field "
            "that carries the fact, and this is only how it is said. A "
            "conversation that quotes the sentence gets a turn that reads "
            "oddly and changes no control flow, which is the whole reason it "
            "is a sentence rather than a token."
        ),
    ),
    Marker(
        HANDED_OFF,
        WRITE_ONLY,
        defanged=False,
        exempt_because=(
            "Written by chat._offer_agent once the offer is answered, and never "
            "matched again — the hand-off itself is recorded by run_agent's "
            "`[I asked the agent to: ...]` turn, and this is only how the "
            "assistant turn says what happened. A conversation that quotes the "
            "sentence gets a turn that reads oddly and changes no control flow, "
            "which is the whole reason it is a sentence rather than a token."
        ),
    ),
    Marker(
        DECLINED_HANDOFF,
        WRITE_ONLY,
        defanged=False,
        exempt_because=(
            "Same as HANDED_OFF: written once, parsed never. It names `/agent` "
            "because declining has to leave a real second chance rather than a "
            "dead end, and that sentence is for the reader and the model to "
            "see — not for anything to match on."
        ),
    ),
    Marker(
        HANDOFF_FAILED,
        WRITE_ONLY,
        defanged=False,
        exempt_because=(
            "Parsed never, which is the whole of the exemption: nothing "
            "matches on it, so a forged one has no mechanical effect. It is "
            "written by chat._did_not_run, and — unlike HANDED_OFF and "
            "DECLINED_HANDOFF — it is also shown to the model, quoted inside "
            "prompts._PAST_FAILURES as one of the lines a past failure looks "
            "like. That makes it the one WRITE_ONLY token a model could emit, "
            "and the row says so because the registry's job is to be right "
            "about where each token comes from. The consequence is prose: a "
            "forged line could mislead a later turn, which is exactly what "
            "_PAST_FAILURES tells the model not to be misled by, so the "
            "classification stands and the sentence is what needed fixing. "
            "The reason for the failure is appended beneath the token rather "
            "than interpolated into it, so the token stays a literal that can "
            "be grepped and tested for while the varying half stays obviously "
            "variable."
        ),
    ),
    Marker(
        DIGEST_MARKER,
        WRITE_ONLY,
        defanged=False,
        exempt_because=(
            "Written by agent.digest into the stored report and never matched "
            "again. It is also shown to the model: prompts._PAST_FAILURES "
            "quotes it when telling chat to read the last run's trail before "
            "handing off again, so a model could emit it. The facts it carries "
            "are derived from Outcome.steps on every call, so a conversation "
            "that quotes the heading gets a turn that reads oddly and changes "
            "no control flow — the same reason HANDED_OFF is a sentence "
            "rather than a token. Nothing splits the report back apart on it, "
            "which is the mistake SUMMARY_KIND exists to record."
        ),
    ),
    Marker(
        NO_SUMMARY,
        WRITE_ONLY,
        defanged=False,
        exempt_because=(
            "Written by chat.agent_report when a run produced results but never "
            "wrote them up, and parsed by nobody: AgentReport.salvaged is a "
            "field precisely so that `text.startswith(\"[no summary\")` is "
            "never the question — reading a label back out of the text that "
            "formatted it in is the mistake SUMMARY_KIND exists to record. A "
            "conversation that quotes the sentence gets a turn that reads "
            "oddly and changes no control flow, the same reason HANDED_OFF is "
            "a sentence rather than a token. The obligation it does carry is "
            "not on this table: it has three readers — the screen, the next "
            "chat turn, and the next agent run through agent_briefing — so it "
            "must not assert that nothing came back."
        ),
    ),
    Marker(
        SUMMARY_MARKER,
        FROM_STORED,
        defanged=True,
        survives_folding=True,
    ),
    Marker(
        TRUNCATION_PREFIX,
        FROM_STORED,
        defanged=False,
        exempt_because=(
            "Recognised by tools.was_truncated on a *tool result*, which the "
            "agent reads and chat never stores as a document. A file "
            "containing the phrase would at worst make `/read` label itself "
            "truncated, which is cosmetic — and defanging it would corrupt the "
            "notice inside any file that legitimately quotes it."
        ),
    ),
)

#: The tokens ``prompts.wrap_document`` must break, derived from the table
#: rather than listed a second time beside it.
#:
#: ``DOCUMENT_OPEN`` is excluded because it carries a ``{name}`` placeholder and
#: is handled by prefix in ``_defang``; everything else is a plain literal.
DEFANGED_TOKENS: tuple[str, ...] = tuple(
    m.token for m in MARKERS if m.defanged and "{" not in m.token
)


def defang_background(text: str) -> str:
    """Break the conversation fence's own tokens inside text that goes near it.

    Same rule and same spelling as ``prompts._defang``: a space before the final
    character, enough to break an exact-match ``in``/``partition`` and little
    enough that a reader still sees what was there.

    It lives here rather than in either caller because there are now **two**
    places that put text near that fence — ``chat.agent_briefing``, which fills
    it, and ``tools.project_map``, which sits immediately before it in the same
    message. The second is why this was extracted: a filename is untrusted in
    exactly the way conversation text is, a path may legally contain
    ``<<<END EARLIER CONVERSATION>>>`` on POSIX, and the fence is assembled by
    ``agent.run`` out of parts that each have to arrive already safe.

    Not derived from ``DEFANGED_TOKENS``, deliberately: these two are
    ``defanged=False`` in the registry precisely because the generic loop must
    *not* touch them — doing so would break the fence ``agent.run`` is
    building. This is the narrow opposite, applied only to what goes inside.
    """
    for marker in (BACKGROUND_OPEN, BACKGROUND_CLOSE):
        text = text.replace(marker, f"{marker[:-1]} {marker[-1]}")
    return text
