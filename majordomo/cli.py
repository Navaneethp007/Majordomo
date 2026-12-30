"""The `mj` command line.

This is the only module that catches the typed exceptions raised below it, which
is what makes the degradation policy legible in one place — Voicelog's pattern,
and the reason its failures never feel like crashes:

    MissingApiKey  → error, exit 1   (unrecoverable, and your fault to fix)
    LLMError       → warn, fall back to the raw per-source list, exit 0
    TTSError       → warn, text is already printed, exit 0

Text output is never gated on audio.

── ON THE IMPORTS ────────────────────────────────────────────────────────────
Every import here is deliberately **inside** the command that needs it.

This module is the hook entrypoint, and the hook runs on every prompt you
submit, every notification, every session start and end. Importing ``brief`` at
module scope pulled in the coordinator, the workers, ``httpx`` and ``yaml`` —
about 250ms of import work — on a code path that touches none of them. It made
every prompt you typed measurably slower to start.

So: nothing heavier than ``argparse`` at module scope. Measured, not assumed.
─────────────────────────────────────────────────────────────────────────────
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from majordomo import __version__


def safe_print(text: str = "", end: str = "\n", file=None, **_ignored) -> None:
    """Print text that came from outside, without letting the console kill us.

    ``sys.stdout.encoding`` is **cp1252** on a default Windows console, and
    ``print('\\U0001f916')`` raises UnicodeEncodeError there. Email subject
    lines are full of emoji, so anything printing a subject would crash on most
    runs — and a session topic containing one would do the same.

    Losing a glyph is a cosmetic failure; losing the whole briefing to a
    traceback is not. So unprintable characters degrade to a replacement mark
    and the text still lands.

    ``end`` mirrors ``print``'s own parameter: the streaming path in
    ``agent.run`` and ``chat.run`` calls ``write(chunk, end="", flush=True)``
    for each token so they appear without an intervening newline.
    ``**_ignored`` absorbs ``flush=True`` and any other ``print``-style
    kwargs passed by callers — the flush is always on here.
    """
    stream = file or sys.stdout
    if stream is None:  # pythonw.exe: no console at all
        return
    try:
        # Always flushed — the other half of this program's output goes to
        # stderr, which is not buffered. Without it, a redirected run showed
        # the "stopped:" line *before* the work it stopped after.
        print(text, end=end, file=stream, flush=True)
    except UnicodeEncodeError:
        encoding = getattr(stream, "encoding", None) or "ascii"
        encoded = text.encode(encoding, errors="replace").decode(encoding)
        stream.write(encoded + end)
        # Flushed here too — this branch exists for emoji-bearing lines.
        try:
            stream.flush()
        except (OSError, ValueError):
            pass
    except (OSError, ValueError):
        # A closed or detached stream. The briefing is not worth a crash.
        pass


def _load_config(args):
    import yaml

    from majordomo import config as config_module
    from majordomo.config import ConfigFileNotFound

    try:
        return config_module.load(args.config)
    except ConfigFileNotFound as exc:
        print(f"error: no config file at {exc}", file=sys.stderr)
        sys.exit(1)
    except yaml.YAMLError as exc:
        # A malformed config used to surface as a raw traceback. That was
        # survivable while every path here was an explicit command; it is not now
        # that this is what bare `mj` runs, and a stack trace is the worst
        # possible answer to "you left a quote open on line 2".
        from majordomo.paths import default_config_path

        where = args.config or default_config_path()
        print(f"error: could not read {where}:", file=sys.stderr)
        print(f"  {exc}", file=sys.stderr)
        print(
            "Fix it, or move it aside and run `mj config --init` for a fresh one.",
            file=sys.stderr,
        )
        sys.exit(1)


# ---------------------------------------------------------------------------
# mj brief
# ---------------------------------------------------------------------------

def should_speak(args, config, briefing, reports=None, now=None) -> bool:
    """Decide whether this briefing gets read aloud.

    Three modes, because the right answer differs by who asked:

    - ``--no-speak``            never. Text only.
    - ``--speak-if-needed``     only when something needs you, and only if we
                                have not already said this exact thing recently.
    - default                   always (you asked for a briefing; you get one).

    The middle mode is what the wake/boot/login trigger uses, and it has to
    handle two things beyond "is anything pending".

    **Silence must not be ambiguous.** Under ``pythonw.exe`` there is no console
    — ``sys.stdout`` is None and every print is discarded — so audio is the only
    channel the scheduled task has. A failed source carries no ``needs_you``
    items, so gating purely on that made an expired GitHub token sound exactly
    like a quiet morning. A source being down is itself worth saying.

    **Repetition must not be endless.** See ``speechgate``: the same situation
    stays quiet until it changes or ``repeat_after_minutes`` elapses.
    """
    from majordomo import speechgate

    if not config.voice.enabled or args.no_speak:
        return False
    if not args.speak_if_needed:
        return True

    reports = reports or []
    something_needs_you = bool(briefing.needs_you)
    # A source that was never set up is not an outage. Counting it as one made
    # the wake trigger speak on every single wake — the precise noise this flag
    # exists to prevent.
    something_is_down = any(not r.ok and not r.unconfigured for r in reports)
    if not (something_needs_you or something_is_down):
        return False

    fingerprint = speechgate.fingerprint(briefing, reports)
    if speechgate.is_repeat(fingerprint, config.voice.repeat_after_minutes, now=now):
        return False

    speechgate.record(fingerprint, now=now)
    return True


def cmd_brief(args) -> None:
    from majordomo import brief, tts
    from majordomo.llm import MissingApiKey

    config = _load_config(args)

    try:
        result = brief.run(config)
    except MissingApiKey as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)

    # Text first, always — never gated on TTS.
    safe_print(result.briefing.briefing_text)

    if result.briefing.needs_you:
        safe_print("\nNeeds you:")
        for item in result.briefing.needs_you:
            safe_print(f"  • [{item.source}] {item.title}")
            safe_print(f"      {item.detail}")

    # Separate heading, deliberately. These are things to look at, not things to
    # do — collapsing them into "Needs you" is how a briefing starts lying.
    if result.briefing.context:
        safe_print("\nAlso waiting (nothing required):")
        for waiting in result.briefing.context:
            safe_print(f"  · [{waiting.source}] {waiting.title}")

    if args.explain:
        safe_print()
        safe_print(result.explain())

    if should_speak(args, config, result.briefing, result.reports):
        try:
            print("Speaking… (Ctrl+C to skip)", file=sys.stderr)
            tts.speak(result.briefing.briefing_text, config.voice)
        except tts.TTSError as exc:
            print(f"warning: could not speak ({exc})", file=sys.stderr)
        except KeyboardInterrupt:
            print("\nskipped audio.", file=sys.stderr)


# ---------------------------------------------------------------------------
# mj sessions / mj resume
# ---------------------------------------------------------------------------

def _live_sessions(config):
    from majordomo import state
    from majordomo.workers.sessions import fold

    result = state.read_events_detailed()
    return (
        fold(
            result.events,
            stale_after_hours=config.sources.sessions.stale_after_hours,
            # Passed explicitly, or `mj sessions` silently falls back to the
            # hardcoded default and disagrees with `mj brief` about which
            # sessions are live.
            active_timeout_minutes=config.sources.sessions.active_timeout_minutes,
        ),
        result.skipped,
    )


def cmd_sessions(args) -> None:
    from majordomo.workers.sessions import describe

    config = _load_config(args)
    live, skipped = _live_sessions(config)

    if not live:
        print("No live coding sessions.")
        print("(If you expected some, run `mj install-hooks` first.)", file=sys.stderr)
    for session in live:
        safe_print(f"{session.status:<20} {session.session_id[:8]}  {describe(session)}")

    if args.debug and skipped:
        print(f"\n{skipped} unparseable line(s) in the state log.", file=sys.stderr)


def cmd_resume(args) -> None:
    from majordomo import resume as resume_mod

    config = _load_config(args)
    live, _ = _live_sessions(config)

    matches = [s for s in live if s.session_id.startswith(args.session_id)]
    if not matches:
        print(f"error: no live session starting with {args.session_id!r}", file=sys.stderr)
        sys.exit(1)
    if len(matches) > 1:
        print(f"error: {args.session_id!r} matches {len(matches)} sessions", file=sys.stderr)
        sys.exit(1)

    try:
        command = resume_mod.build(matches[0])
    except resume_mod.ResumeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)

    if args.dry_run:
        # `Command` documents `uri` and `argv` as mutually exclusive and the
        # type says `argv: list[str] | None`, so prose was the only thing
        # standing between this and `' '.join(None)`. Said out loud instead.
        if command.uri:
            safe_print(command.uri)
        elif command.argv:
            safe_print(f"{' '.join(command.argv)}  (in {command.cwd})")
        else:
            safe_print("(nothing to run)")
        return

    resume_mod.launch(command)


# ---------------------------------------------------------------------------
# mj chat / mj start
# ---------------------------------------------------------------------------

#: Largest piped question we will send. `mj ask` has no reducer the way the
#: briefing path does, so an oversized payload is not slow — it is a provider
#: rejection or a surprising bill. `cat some.log | mj` is the obvious accident.
MAX_PAYLOAD_BYTES = 16_000


def cmd_door(args) -> None:
    """Bare ``mj``: the front door.

    ── WHY THERE IS A DOOR ──────────────────────────────────────────────────
    This printed the sixteen-item help. That is a *tool's* contract — know what
    you want before you arrive — and this is an assistant, which is a place you
    go. The subcommands all still work, and scripting and the scheduled trigger
    need them; they are just no longer the way you are expected to come in.

    ── FOUR BRANCHES, AND WHY NOT TWO ───────────────────────────────────────
    Stdin has three states, not two: a terminal, a readable pipe, and *neither*
    — ``None`` under ``pythonw``, and a ``DontReadFromInput`` under pytest whose
    ``isatty()`` is False and whose ``read()`` raises. So "not a terminal" does
    not mean "go ahead and read it", and the fourth branch keeps the old
    behaviour for the genuinely headless case rather than opening a REPL that
    nothing can type into.

    The payload check comes first because setup cannot prompt, so a piped run
    must never reach it.
    """
    payload = stdin_payload()
    if payload is not None:
        question = payload.strip()
        if not question:
            print("error: ask what?", file=sys.stderr)
            sys.exit(1)
        size = len(question.encode("utf-8", "replace"))
        if size > MAX_PAYLOAD_BYTES:
            print(
                f"error: that is {size:,} bytes of input and the limit is "
                f"{MAX_PAYLOAD_BYTES:,} — this path sends the whole thing to the "
                f"model in one request. Narrow it first (`head`, `grep`), or use "
                f"`mj do` for a task that should read the file itself.",
                file=sys.stderr,
            )
            sys.exit(1)
        config = _load_config(args)
        answer_once(config, question)
        return

    if not stdin_is_interactive():
        # Nothing to read and nobody to talk to: a pythonw process, a scheduled
        # task, a captured test. Printing help is what this did before and is
        # still the only useful thing available.
        build_parser().print_help()
        sys.exit(0)

    config = _load_config(args)

    from majordomo import firstrun

    if firstrun.needed():
        try:
            report = firstrun.run(
                write=safe_print, ask=ask, config=config, config_path=args.config
            )
        except KeyboardInterrupt:
            safe_print("\n(setup interrupted — run `mj setup` to finish it)")
            sys.exit(1)
        _print_setup_report(report)
        # Setup may have written a key or a config, so reload before the session
        # reads it.
        config = _load_config(args)

    _enter_session(config, args)


def _print_setup_report(report) -> None:
    """One closing line, then out of the way."""
    if report.failed:
        safe_print("")
        safe_print(f"Setup finished, but these did not work: {', '.join(report.failed)}.")
    safe_print("")
    safe_print("Ready. Ask it anything; /help lists what else it can do.")
    safe_print("")


def cmd_setup(args) -> None:
    """Run the first-run flow deliberately.

    The door runs this once by itself, but it must also be a command you can
    type: without it, redoing setup means deleting a marker file you would have
    to know about, and testing the flow means faking a terminal.
    """
    from majordomo import firstrun

    if not args.force and not firstrun.needed():
        safe_print(f"Already set up ({firstrun.marker_path()}).")
        safe_print("Pass --force to go through it again.")
        return

    if not stdin_is_interactive():
        print(
            "error: setup asks questions and stdin is not a terminal",
            file=sys.stderr,
        )
        sys.exit(1)

    # Through `_load_config` like every other command, so a malformed file is one
    # sentence rather than a traceback, and so `--config` means the same thing
    # here as it does everywhere else.
    config = _load_config(args)

    try:
        report = firstrun.run(
            write=safe_print, ask=ask, config=config, config_path=args.config
        )
    except KeyboardInterrupt:
        safe_print("\n(interrupted)")
        sys.exit(1)
    _print_setup_report(report)


def _enter_session(config, args) -> None:
    """Open the REPL, having said anything that must be said before it opens."""
    import os

    from majordomo import chat as chat_mod

    # Said once, here, rather than every turn. `session.send` deliberately folds
    # MissingApiKey into ChatFailed and keeps the loop alive, which is right for
    # a transient failure — but with no key at all it is right forever, and the
    # door is now what a brand-new user runs first. Without this they would meet
    # an endless sequence of identical failures instead of the one sentence that
    # fixes it.
    if config.brain.api_key_env and not os.environ.get(config.brain.api_key_env):
        safe_print(
            f"No API key yet: set {config.brain.api_key_env} in "
            f"~/.majordomo/.env, or run `mj setup`."
        )
        safe_print("(`mj config` shows what a local, keyless model would need.)")
        safe_print("")

    try:
        chat_mod.run(config, terminal=terminal())
    except KeyboardInterrupt:  # pragma: no cover - the loop catches its own
        safe_print("")


def _resolve_session(chat_mod, session_id: str):
    """One saved conversation by id or unique prefix. Exits if it is not one.

    Shared by `--resume ID` and `--forget ID`, which is more than tidiness:
    `_forget_conversation` argues that two matching rules over one set of files
    is how you get a command that deletes something other than what you just
    looked at, and the same holds for what it *says* about a miss. A prefix that
    resumes nothing has to explain itself the same way as one that deletes
    nothing, or the two commands teach you different things about your own
    filenames.

    Both answers that `find_session` collapses into None are reported, because
    "matches 3" and "matches none" need different advice from you.
    """
    path = chat_mod.find_session(session_id)
    if path is not None:
        return path

    count = chat_mod.match_count(session_id)
    problem = (
        f"{session_id!r} matches {count} conversations"
        if count > 1
        else f"no saved conversation starting with {session_id!r}"
    )
    print(f"error: {problem}", file=sys.stderr)
    print("(`mj chat --list` shows them)", file=sys.stderr)
    sys.exit(1)


def _forget_conversation(chat_mod, session_id: str) -> None:
    """Delete one saved conversation, named by id or unique prefix.

    The matching is `--resume`'s, deliberately: the same three answers for
    unique, ambiguous and missing, so a prefix that resumes one conversation
    deletes that same one. Two matching rules for one set of files is how you
    get a command that deletes something other than what you looked at.

    It asks when there is somebody to ask. `mj remember --forget` argues that a
    confirm flow "reads well in a demo and is miserable to script", and that is
    right about scripts and wrong about a person at a terminal: naming the thing
    is the authorisation when nothing can come back and ask, but when something
    can, a mistyped prefix should not be silent. `stdin_is_interactive` is
    already the predicate for exactly this distinction.
    """
    _delete_conversation(chat_mod, _resolve_session(chat_mod, session_id))


def _delete_conversation(chat_mod, path) -> None:
    """Describe it, ask, delete it, and say which of the two things happened.

    Split out of ``_forget_conversation`` because the picker reaches the same
    place by a different route: resolving a prefix is the only part that is
    about prefixes, and this half is the part that must not be written twice —
    its ``existed`` branch exists because both call sites once discarded the
    bool and said "Deleted" either way.

    **The confirmation is `stdin_is_interactive` for both callers, and that is
    enough.** This began with a ``must_ask=True`` for the picker path, on the
    REPL ``/forget``'s reasoning that *"picking is a choice; deleting is an
    authorisation"*. That reasoning is right and the parameter was not: the
    picker path is itself behind ``stdin_is_interactive``, so there is no state
    in which the flag changes the answer. A test written for it passed with it
    removed, which is how it was found — the same "dead complexity guarding a
    case that cannot arrive" ``context_window``'s docstring declines.
    """
    if stdin_is_interactive():
        safe_print("  " + chat_mod.describe_session(path))
        # The house pattern, and the only one that fits a destructive prompt:
        # `_ask_to_allow` and the `mj remember` update prompt both catch these
        # three and resolve to the safe answer. This one did not, and `main`
        # has no handler, so Ctrl+C — the most natural way to say "no" here —
        # reached the terminal as a traceback. Nothing was deleted, so the
        # cost was only the traceback; the asymmetry was with
        # `pick_conversation` one branch above, which catches the same key and
        # answers. `_asked_at_the_terminal` deliberately lets it propagate,
        # and that is the opposite case: there, an interrupt is not an answer
        # to a question, whereas here declining *is* the answer.
        try:
            answer = input(f"Delete {path.name} for good? [y/N] ").strip().lower()
        except (EOFError, KeyboardInterrupt, UnicodeEncodeError):
            safe_print("")
            answer = "n"
        if answer not in ("y", "yes"):
            safe_print("(kept)")
            return

    try:
        existed = chat_mod.delete_session(path)
    except chat_mod.ChatFailed as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)
    # The return value is the whole reason `delete_session` has one — its
    # docstring: "the difference between a typo and a problem, and a caller that
    # cannot tell them apart reports the wrong one". Both callers discarded it
    # and said "Deleted" either way. Narrow (the path came out of a glob
    # moments earlier, so this is a race or a directory entry) and still a lie.
    if existed:
        safe_print(f"Deleted {path.name}.")
    else:
        safe_print(f"{path.name} was already gone.")


def cmd_chat(args) -> None:
    from majordomo import chat as chat_mod

    config = _load_config(args)

    if args.list:
        saved = chat_mod.saved_sessions()
        if not saved:
            safe_print("No saved conversations yet.")
            return
        for path in reversed(saved):  # newest first, the way you think of them
            safe_print("  " + chat_mod.describe_session(path))
        return

    if args.forget:
        if args.forget is not True:
            _forget_conversation(chat_mod, args.forget)
        elif stdin_is_interactive():
            # Asking which, then asking whether. The picker's prompt says
            # *delete* because its other caller is `--resume` and the two lists
            # are otherwise identical.
            chosen = chat_mod.pick_conversation(
                safe_print, prompt="Which conversation to delete?"
            )
            if chosen is None:
                safe_print("(nothing deleted)")
                return
            _delete_conversation(chat_mod, chosen)
        else:
            # **The one place these two flags must not be symmetric.** Bare
            # `--resume` takes the newest silently, and the comment below says
            # why: a script wants the newest and must not block on a picker.
            # Doing that here would delete a conversation nobody named, so the
            # bare form simply has no non-interactive meaning.
            print(
                "error: --forget needs an id, or a terminal to choose in",
                file=sys.stderr,
            )
            print("  (mj chat --list shows them)", file=sys.stderr)
            sys.exit(1)
        return

    transcript = None
    if args.resume and args.resume is not True:
        # A specific one, by id or unique prefix — the same matching `mj resume`
        # uses for sessions, so the two commands behave alike.
        transcript = _resolve_session(chat_mod, args.resume)

    elif args.resume and stdin_is_interactive():
        # `--resume` with no id used to take the newest silently, so picking an
        # older one meant running `--list`, reading an id off the screen and
        # typing a second command. Offer the list instead — but only when there
        # is somebody to answer, because a script passing `--resume` wants the
        # newest and must not block on a picker.
        transcript = chat_mod.pick_conversation(safe_print)
        if transcript is None:
            safe_print("(nothing resumed)")
            return

    try:
        chat_mod.run(
            config,
            resume=bool(args.resume),
            transcript=transcript,
            terminal=terminal(),
        )
    except KeyboardInterrupt:  # pragma: no cover - the loop catches its own
        safe_print("")


def stdin_is_interactive() -> bool:
    """Is there a person at the keyboard we can put a question to?

    Guards two cases a bare ``sys.stdin.isatty()`` does not. Under ``pythonw``
    — which is what Task Scheduler runs, see ``trigger.py`` — ``sys.stdin`` is
    ``None`` and the attribute lookup raises. And a stream can be closed, which
    makes ``isatty`` raise ``ValueError``.
    """
    target = sys.stdin
    if target is None:
        return False
    try:
        return bool(target.isatty())
    except (AttributeError, ValueError):
        return False


def stdin_payload() -> str | None:
    """Everything piped or redirected in, or ``None`` when there is nothing.

    ``None`` means "no payload": no stdin at all, a terminal (so the person is
    going to type, not pipe), **or a read that failed**. That last clause is
    load-bearing and not defensive. Under pytest's capture ``sys.stdin`` is a
    ``DontReadFromInput``, whose ``isatty()`` is ``False`` and whose ``read()``
    raises ``OSError`` — so "not a tty" does not imply "readable", and anything
    shaped like ``if not isatty(): read()`` fails inside this project's own test
    suite before it ever reaches a user.

    Note this is deliberately *not* the complement of
    ``stdin_is_interactive``. Both are false at once under pytest and under
    pythonw, which is a real state the caller has to handle.
    """
    target = sys.stdin
    if target is None:
        return None
    try:
        if target.isatty():
            return None
        return target.read()
    except Exception:
        # Closed, capturing, decoding badly, or a console handle that cannot be
        # read. None of it is distinguishable here and none of it changes the
        # answer: there is no payload.
        return None


def ask(question: str) -> str:
    """Put a question to whoever is at the keyboard. "" when nobody is.

    The counterpart to ``safe_print``: the one place a library module's request
    for an answer becomes an actual read of stdin.

    ``EOFError`` is "" — nobody is there, which every caller treats as a
    refusal. **Ctrl+C propagates**, because it is not an answer. Swallowing it
    here collapsed "declined" and "interrupted" into one value, and a loop over
    memory candidates then declined the first and cheerfully asked about the
    second. What an interrupt should abort differs by caller, so the callers
    decide.
    """
    try:
        return input(question)
    except EOFError:
        safe_print("")
        return ""


def terminal():
    """The real console, wired into ``chat``'s callables.

    `chat` used to import ``safe_print`` and ``confirm_action`` from here, which
    pointed the dependency the wrong way round — the conversation depending on
    the command line rather than the other way about. Handing it these in
    instead leaves `chat` importable without a console at all.
    """
    from majordomo.chat import Terminal

    # A `Gate` rather than `confirm_action`, so one approval can cover a program
    # for the rest of a task and a declined call is not asked about twice.
    # `chat.run_agent` calls `forget()` on it at the top of every run.
    #
    # `keep_waiting` is guarded by the same predicate `cmd_do` uses and for the
    # same reason it gives: a pipe has nobody to ask, and asking it anyway would
    # consume the next line of a scripted session as the answer. `None` is
    # `tools`' "kill on the limit", which is the right behaviour there.
    return Terminal(
        write=safe_print,
        ask=ask,
        confirm=Gate(),
        keep_waiting=_asked_at_the_terminal if stdin_is_interactive() else None,
    )


def _posts_publicly(name: str, arguments: dict) -> bool:
    """Would this call put something where other people can see it?

    Only ``github`` writes qualify. A commit, a file, even a force-push stays
    between you and your own machine or your own remote until somebody looks; a
    pull request or a comment arrives in other people's inboxes under your name.
    """
    if name != "github":
        return False
    from majordomo import tools

    return tools.TOOLS["github"].requires_approval(arguments)


def _approve_everything(name: str, arguments: dict) -> bool:
    """The ``--yes`` confirmer — except for things other people will see.

    ``--yes`` means "do not ask me about writes", and that was fine while every
    write landed on the local disk. It now also covers opening pull requests and
    posting comments, and the asymmetry argument from ``is_sensitive`` transfers
    word for word: a bad local commit is recoverable with git, a comment posted
    under your name on somebody else's pull request is not.

    Worse, the non-interactive branch of ``confirm_action`` actively *recommends*
    ``--yes``, so the scheduled and piped paths are the ones most likely to be
    carrying it. So this is a flat refusal rather than a prompt, for the reason
    ``is_sensitive`` gives: there is no answer to "shall I post this under your
    name while you are not here?" that should be yes.
    """
    if _posts_publicly(name, arguments) and not stdin_is_interactive():
        print(
            "error: --yes does not cover posting to GitHub when nobody is "
            "watching — a comment or a pull request goes out under your name "
            "and cannot be withdrawn. Re-run this interactively.",
            file=sys.stderr,
        )
        return False
    return True


def _asked_at_the_terminal(question: str) -> bool:
    """Answer a question ``tools`` composed, at the console. Both entry points.

    ── WHY ``KeyboardInterrupt`` IS CAUGHT HERE ─────────────────────────────
    ``ask`` propagates it by design and says why — *"what an interrupt should
    abort differs by caller, so the callers decide"*. This caller decides, and
    the one thing Ctrl+C can mean at this prompt is **stop waiting**. Letting it
    through was measured: it escaped ``_run_command`` before the kill, so the
    process tree survived holding the pipes — the exact failure the tree kill
    exists to fix — and nothing on the way out caught it either, so a `mj chat`
    run lost its outcome, its report and both turns after the user had already
    spent approvals on it. ``read_line``'s docstring has the rule in almost
    these words: "stop listening" must not mean "goodbye", and neither must
    "stop waiting".

    ``mj chat`` is handed this too, as ``Terminal.keep_waiting``, rather than a
    lambda over ``Terminal.yes``: this question arrives unpredictably, and
    reading stdin for it in a piped session answers it with the next scripted
    message and eats that message. One function, one guard, both paths.
    Anything but yes is no, as everywhere else.

    ``UnicodeEncodeError`` is in the tuple because a prompt is encoded with the
    console's codepage: an em dash in ``tools.STILL_RUNNING`` raised here on
    ``cp437`` and escaped past the kill, the same orphaned process tree the
    ``KeyboardInterrupt`` guard had just been written for. The string is ASCII
    now and ``_wait_out_the_limit`` treats any failure as a no, so this is the
    third layer and the one that still prints the newline.
    """
    try:
        return input(f"  {question}").strip().lower() in ("y", "yes")
    except (EOFError, KeyboardInterrupt, UnicodeEncodeError):
        safe_print("")
        return False


def _what_an_always_would_cover(name: str, arguments: dict) -> str:
    """What ``a`` would approve for the rest of this run, or "".

    Only ``run_command`` has anything. A write or a ``github`` call has nothing
    to generalise over, and offering a third option that then behaves exactly
    like ``y`` is worse than not offering it.

    ``tools._approval_key`` decides what counts — the program *and* the
    directory it was to run in — and returns "" for a line that chains more than
    one command, so a chained line is always shown and the prompt for it never
    offers ``a`` in the first place. The value is a key, never shown to anybody;
    ``tools`` owns what a command is and this owns what a terminal looks like.
    """
    if name != "run_command":
        return ""
    from majordomo import tools

    command = arguments.get("command")
    if not isinstance(command, str):
        return ""
    # The directory goes with it, because the prompt showed it: see
    # `_approval_key`, which keys on every place the command was shown to go.
    return tools._approval_key(command, arguments.get("directory", ""))


def _ask_to_allow(name: str, arguments: dict, offer_always: bool = False) -> str:
    """Show what is about to happen and ask. The answer, as typed.

    Shows the *content* of a write and the whole command for a run — approving
    something you cannot see is not approval. Defaults to no: a stray Enter
    should decline, not authorise a change to your files, and so does any letter
    this does not recognise.

    Returns the raw answer rather than a bool because there are three of them
    now; ``Gate`` is the only caller that cares about the third, and
    ``confirm_action`` is the two-answer form.
    """
    from majordomo import tools

    safe_print(f"\n  {tools.describe_call(name, arguments)}")

    # What to show beyond the one-liner is `tools`' business, not the terminal's.
    # This used to be a second `name ==` chain here, which meant every new tool
    # needed branches in two files — and `tools.preview_call` holds the reason a
    # preview exists at all, which is that a gate hiding what it gates
    # manufactures confidence. `cli` still owns the indentation, so `tools` never
    # decides what a terminal looks like.
    for line in tools.preview_call(name, arguments):
        safe_print(f"    {line}")

    if not stdin_is_interactive():
        # Piped or scripted: nobody can answer, so every gated call would be
        # declined and the agent would spend its whole turn budget being told
        # no. Say why once, and let the caller decide to pass --yes.
        print(
            "error: this needs approval and stdin is not a terminal — "
            "re-run interactively, or pass --yes to approve everything",
            file=sys.stderr,
        )
        raise SystemExit(1)

    options = "[y/N/a]" if offer_always else "[y/N]"
    try:
        return input(f"  allow this? {options} ").strip().lower()
    except KeyboardInterrupt:
        # Ctrl+C here is "stop the run", not "refuse this one call". Returning
        # "n" made them the same keystroke, so the only way to stop an agent
        # going in circles was to answer every remaining prompt -- fourteen of
        # twenty-four steps, measured. `tools.StopRun` records the whole of why.
        #
        # Raised *before* `Gate` records a decline, so a stopped run does not
        # leave the gate refusing that call for whatever comes next.
        safe_print("")
        raise tools.StopRun from None
    except EOFError:
        # Not the same thing: stdin closing is "nobody answered", which is what
        # no has always meant here.
        safe_print("")
        return "n"


def confirm_action(name: str, arguments: dict) -> bool:
    """The safety gate for one call, with no memory of any other. ``y`` or no.

    Kept beside ``Gate`` because it is the whole of the gate's behaviour minus
    the remembering, which is what most callers want and what every test that
    is about the *prompt* rather than about a run should be using.
    """
    return _ask_to_allow(name, arguments) in ("y", "yes")


class Gate:
    """``confirm_action`` that remembers what you said, for one agent run.

    ── WHY THE MEMORY LIVES HERE AND NOT IN ``agent`` ───────────────────────
    ``_run_one`` is handed ``(call, project, confirm, write, handlers)`` and has
    no view of the run at all — no step list, no outcome. Putting the memory
    there would mean threading the run's history into the one function that is
    deliberately ignorant of it. Putting it here needs nothing: this *is* the
    only real gate in the package, reached by ``mj do`` and, through
    ``terminal()``, by ``mj chat``.

    So ``agent`` is untouched by this, ``confirm`` stays
    ``Callable[[str, dict], bool]`` as ``chat.Terminal`` declares, and ``Step``
    semantics are unchanged: an ``a`` produces ``gated=True, approved=True``
    exactly as a ``y`` does, so ``changed_anything`` and ``digest``'s decline
    count keep working without being told anything.

    ── WHAT THE TWO HALVES COST, MEASURED ───────────────────────────────────
    From the run this exists for — eight approval prompts for two commands:
    `npm install`, `timeout 60 npm install` twice, `npm install
    --legacy-peer-deps`, then `npm run build` four times.

    ``a`` is keyed on the program *and the directory it was to run in*, and
    would have answered five of those eight. Auto-declining a call already refused would have answered two. The
    cheap-sounding half is the smaller half, which is worth knowing before
    anyone implements only one of them.

    ── AND WHY THEY ARE NOT SYMMETRICAL ─────────────────────────────────────
    An ``a`` generalises to a program because the user chose to generalise it. A
    decline does not, and is matched on the exact arguments: widening a refusal
    would block commands nobody refused, and deciding that two shell lines "are
    the same" is a second definition of what a command is — the kind of second
    encoding this package keeps paying for.
    """

    def __init__(self) -> None:
        self._allowed: set[str] = set()
        self._declined: set[str] = set()

    def forget(self) -> None:
        """Start a new task. Called by ``chat.run_agent``.

        One **task**, not one conversation, because ``terminal()`` is built once
        per `mj chat` session: without this, a decline in one task would
        silently block an unrelated later one and an ``a`` would grant a program
        for the evening. ``mj do`` is one run per process and never needs it.

        Not one *run*, which is what it used to be: ``run_agent`` skips this on
        a resume, because a resume is the same task by construction. Its comment
        has the three runs that measured the difference.
        """
        self._allowed.clear()
        self._declined.clear()

    def remembered(self) -> int:
        """How many ``a`` answers are being carried. For the resume line.

        A count, not the set: the caller is writing one line for a human, and
        handing out the keys would let a reader build a second description of
        what an approval covers. ``_approval_key``'s format is this class's
        business and nobody else's.
        """
        return len(self._allowed)

    def __call__(self, name: str, arguments: dict) -> bool:
        # `repr` of the sorted items rather than `json.dumps`, to keep this
        # module's import list where it is. Sorting compares keys only -- they
        # are unique strings -- so an unorderable value cannot raise here.
        key = f"{name} {sorted(arguments.items())!r}"
        if key in self._declined:
            # Said, rather than done silently: the user declined this once and
            # is owed the reason their agent has stopped getting things.
            safe_print("  · declined already — not asking again")
            return False

        allowed = _what_an_always_would_cover(name, arguments)
        if allowed and allowed in self._allowed:
            return True

        answer = _ask_to_allow(name, arguments, offer_always=bool(allowed))
        if answer == "a" and allowed:
            self._allowed.add(allowed)
            return True
        if answer in ("y", "yes"):
            return True
        self._declined.add(key)
        return False


def cmd_do(args) -> None:
    """Give the agent a task in the current directory."""
    from majordomo import agent

    config = _load_config(args)
    task = " ".join(args.task).strip()
    if not task:
        print("error: do what?", file=sys.stderr)
        sys.exit(1)

    root = Path(args.directory or ".")
    if not root.is_dir():
        # write_file creates parent directories, which is what lets the agent
        # build src/calc/ from nothing — but it also means a typo here would
        # quietly populate a whole bogus tree instead of failing. The project
        # root is the one path we will not create on your behalf.
        print(f"error: no directory at {root}", file=sys.stderr)
        sys.exit(1)

    # The same note the REPL's directory question gives, through the same
    # predicate — `mj do -C ~` used to run with no warning at all, which is the
    # entry-point asymmetry `chat.is_home`'s docstring is about. Imported here
    # rather than at the top, as every other use of `chat` in this module is.
    from majordomo import chat as chat_mod

    if chat_mod.is_home(root):
        safe_print(
            "note: that is your home directory, so the agent may read or "
            "change anything in it."
        )

    confirm = _approve_everything if args.yes else Gate()

    # `--yes` deliberately does not extend a timeout. It means "approve without
    # asking", and a scripted run that waits on a hung command forever is a
    # worse failure than one that stops; a pipe has nobody to ask either way.
    keep_waiting = None
    if not args.yes and stdin_is_interactive():
        keep_waiting = _asked_at_the_terminal

    # A question needs somebody to answer it. `--yes` is not the reason to
    # withhold one -- it means "do not ask permission", and asking which of two
    # files was meant is not permission -- but a pipe is: there is nobody there,
    # and `tools.asker` says so rather than hanging on a prompt no one sees.
    ask_the_user = ask if stdin_is_interactive() else None

    if args.yes:
        print(
            "warning: --yes approves every write and command without asking "
            "(posting to GitHub still needs a terminal)",
            file=sys.stderr,
        )

    from majordomo.llm import MissingApiKey

    try:
        outcome = agent.run(
            task,
            config,
            root=root,
            confirm=confirm,
            write=safe_print,
            keep_waiting=keep_waiting,
            ask=ask_the_user,
        )
    except MissingApiKey as exc:
        # agent.run swallows LLMError so a half-finished task keeps its trail,
        # but a missing key is unrecoverable and identical on every retry —
        # same policy as every other command here.
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)

    # One rendering, shared with `/agent` — two of them drift, and the last
    # time they did the transcript recorded a stop message while the screen
    # showed the work that had actually succeeded.
    from majordomo import chat as chat_mod
    from majordomo import render as render_mod

    # Not previewed, where `/agent` previews a salvaged result: there is no
    # transcript here, so stdout is the only copy — and a script piping it
    # wants the tool output, not a summary of it.
    report = chat_mod.agent_report(outcome)
    safe_print("")
    safe_print(render_mod.render(report.text))

    # On stderr as well, because the exit status is 0 either way and that is
    # how a script notices — but only when the report has not already said
    # it. With nothing to salvage the report *is* the stop message, and
    # printing it twice reads as two separate problems.
    # The detail goes to stderr here where chat shows it on screen only: this
    # is the scripted path, and a script redirecting stderr to a log is exactly
    # the reader who wants the provider's own words.
    #
    # It brings its headline with it even when the report already carried one.
    # The two streams are read separately — that is the whole reason for the
    # split — so a body on stderr with nothing naming the failure is the same
    # orphaning `brief --explain` once produced from the same string. The
    # "said once" rule is about repeating a line that adds nothing; this one
    # adds the provider's own words.
    if outcome.stopped_detail:
        print(f"\nstopped: {outcome.stopped_because}", file=sys.stderr)
        print(f"  {outcome.stopped_detail}", file=sys.stderr)
    elif outcome.stopped_because and outcome.stopped_because not in report.text:
        print(f"\nstopped: {outcome.stopped_because}", file=sys.stderr)

    declined = [s for s in outcome.steps if not s.approved]
    if declined:
        print(f"({len(declined)} action(s) declined)", file=sys.stderr)

    # Beside the declined count, on the same stream and for the same reason: the
    # exit status is 0 either way, so stderr is how a script notices. Only for a
    # run that stopped, because a run that finished has already said so.
    if outcome.stopped_because and outcome.steps_allowed:
        print(
            f"({outcome.turns_used} of {outcome.steps_allowed} steps used)",
            file=sys.stderr,
        )


def cmd_config(args) -> None:
    """Show what configuration is in force, or install the annotated example.

    Every model here is a config value rather than code, but nothing said so —
    the defaults were only visible by reading ``config.py``. This makes the
    roles and their current values something you can look at.
    """
    from majordomo.paths import default_config_path

    target = Path(args.config) if args.config else default_config_path()

    if args.init:
        # Beside this module, not at the repo root — a wheel install has no repo
        # root, and this has to work for someone who ran `pip install`.
        example = Path(__file__).resolve().parent / "config.example.yml"
        if not example.is_file():
            print(f"error: no example at {example}", file=sys.stderr)
            sys.exit(1)
        if target.exists() and not args.force:
            print(
                f"error: {target} already exists — pass --force to overwrite, "
                f"or edit it directly",
                file=sys.stderr,
            )
            sys.exit(1)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(example.read_text(encoding="utf-8"), encoding="utf-8")
        except OSError as exc:
            print(f"error: could not write {target}: {exc}", file=sys.stderr)
            sys.exit(1)
        safe_print(f"Wrote {target}.")
        safe_print("Every value is commented. Nothing in it is required.")
        return

    if getattr(args, "list_settings", False):
        _print_settings()
        return

    # Before `--set`, so the branch that writes a value the user typed stays
    # last. `--init` is above both because it writes a whole file and does not
    # need a loaded config at all.
    if getattr(args, "pick_role", None):
        _pick_model(target, args.pick_role, _load_config(args), all_models=args.all)
        return

    if getattr(args, "set_value", None):
        _apply_setting(target, args.set_value)
        return

    config = _load_config(args)
    brain = config.brain

    safe_print(f"  file       {target}{'' if target.is_file() else '  (absent — using defaults)'}")
    safe_print(f"  provider   {brain.provider}  ->  {brain.base_url}")
    # Through `_key_state`, shared with the voice section below. An empty
    # `api_key_env` means this endpoint wants no key, and printing
    # "key from   (NOT SET)" for it named no variable and reported a problem
    # that does not exist — a distinction worth making once, not twice.
    from majordomo import config as config_mod

    safe_print("  " + _key_state(brain.api_key_env, config_mod.resolve_api_key(brain.api_key_env)))
    # The fallback's leg, when it is a different one. Shown the way the speech
    # section grew its `asr_*` rows, and for the same reason: a report that
    # describes one provider while two are configured is a report that lies.
    #
    # Resolved through `config.fallback_leg`, not re-derived from the raw fields
    # here — `_print_voice`'s docstring says why: "re-deriving them here from the
    # raw fields would let the report disagree with the code".
    fallback = config_mod.fallback_leg(brain)
    fallback_is_primary = config_mod.same_account(
        config_mod.primary_leg(brain), fallback
    )
    if not fallback_is_primary:
        safe_print(f"  fallback   {fallback.provider}  ->  {fallback.base_url}")
        state = _key_state(
            fallback.api_key_env, config_mod.resolve_api_key(fallback.api_key_env)
        )
        unset = config_mod.resolve_api_key(fallback.api_key_env) is None
        # Said here rather than left to be inferred from "NOT SET", because the
        # consequence is specific: the fallback is skipped and you see the
        # primary's own error, which is not a failure state.
        note = "  (so the fallback is not tried)" if unset else ""
        safe_print(f"  {state}{note}")
    safe_print("")
    safe_print("  Models, by role:")
    # From `config.MODEL_ROLES`, which `llm` also reads — given a model a provider
    # rejected, it names which role pointed at it. Two copies of this table would
    # have been two chances to disagree about what a role is for.
    from majordomo.config import MODEL_ROLES

    # Withdrawal dates, from the registry that publishes them. A model was
    # swapped in the defaults three weeks before its date, a config pinned the
    # old one, and nothing anywhere could have told the two apart — while the
    # date sat in the registry the whole time.
    from majordomo import limits as limits_mod

    expiries = limits_mod.expiry_dates(brain.base_url)

    for role, field, purpose in MODEL_ROLES:
        model = getattr(brain, field, "") or ""
        if field == "agent_model" and not model:
            resolved, model = brain.chat_model, f"{brain.chat_model}  (via chat)"
        elif not model:
            resolved, model = "", "(none)"
        else:
            resolved = model
        # The expiry dates come from OpenRouter's registry, so they can only
        # describe models reached through it. A fallback on another provider is
        # simply absent from that listing, and `_expiry_note` returning "" for an
        # absent id would read as "no withdrawal date published" — which is a
        # claim, not a silence. The column is left off that row instead.
        # Both fallback fields, because both are sent to `fallback_leg` and
        # `expiries` came from the primary's registry. Showing one provider's
        # withdrawal date beside another provider's model is the kind of
        # confidently-wrong column this suppression exists to prevent.
        dated = (
            expiries
            if field not in config_mod.FALLBACK_FIELDS or fallback_is_primary
            else {}
        )
        safe_print(f"    {role:<14} {model}{_expiry_note(dated, resolved)}")
        safe_print(f"    {'':<14}   {purpose}")
    # Shown because the default is "off" and that is surprising for a reasoning
    # model — someone comparing majordomo's output to the same model in a
    # browser would otherwise have no way to know why they differ.
    # Resolved through `tools.shell_name`, the same call `agent.run` makes, so
    # the report cannot name a different shell from the one the model is told.
    from majordomo import tools as tools_mod

    detected = tools_mod.shell_name()
    shell = brain.agent_shell or detected
    safe_print(f"    {'shell':<14} {shell}")
    safe_print(
        f"    {'':<14}   "
        + (
            f"what run_command runs, detected"
            if not brain.agent_shell
            else f"set in your config; the machine's own shell is {detected}"
        )
    )
    safe_print(f"    {'thinking':<14} {'on' if brain.agent_reasoning else 'off'}")
    safe_print(
        f"    {'':<14}   "
        + (
            "the agent's model reasons before answering"
            if brain.agent_reasoning
            else "reasoning spends the reply budget and is discarded "
            "(brain.agent_reasoning)"
        )
    )
    # Beside the other two agent facts, because this is where someone whose
    # install keeps being killed will look for the number to change.
    safe_print(f"    {'commands':<14} stopped after {brain.agent_command_timeout}s")
    safe_print(
        f"    {'':<14}   "
        "raise brain.agent_command_timeout if installs need longer"
    )
    # Shown because it is a safety setting: a read base absent from this report
    # is an invisible expansion of what the agent can reach.
    _read_root = brain.agent_read_root or "(home directory)"
    safe_print(f"    {'reads from':<14} {_read_root}")
    safe_print(
        f"    {'':<14}   "
        "read_file may reach here outside the project "
        "(brain.agent_read_root)"
    )
    _print_folding(config)
    _print_quota(config)
    _print_voice(config)

    safe_print("")
    if not target.is_file():
        safe_print("  `mj config --init` writes an annotated file you can edit.")


def _print_voice(config) -> None:
    """What speech is set up to do, and what it is still missing.

    This section did not exist, and its absence was the whole bug: `voice`
    ships enabled, speech needs `NVIDIA_API_KEY` and — to listen — a
    hand-filled per-model `asr_function_id`, and nothing anywhere would tell
    you whether you had either. `mj config` printed the brain section and
    stopped, so the only way to find out was to press Ctrl+N and read an error.

    The ASR provider is reported as `asr_provider or provider`, resolved the
    same way `asr.listen` resolves it, and the key variable as
    `asr_api_key_env or api_key_env`. Re-deriving them here from the raw fields
    would let the report disagree with the code, which is worse than no report.
    """
    from majordomo import config as config_mod

    voice = config.voice
    safe_print("")
    safe_print("  Speech:")
    if not voice.enabled:
        safe_print("    off        (voice.enabled is false)")
        return

    from majordomo import asr as asr_mod, tts as tts_mod

    # Resolved and *validated* the way the code that uses them does. The
    # docstring promised this and only half kept it: neither row lowercased or
    # checked its provider against the adapter table, so `provider: elevenlabs`
    # printed as a configured listener — and `_can_listen` then bound Ctrl+N,
    # which errored the moment you pressed it. This command exists because "the
    # only way to find out was to press Ctrl+N and read an error".
    #
    # `asr.ADAPTERS` and `tts.ADAPTERS` are asked rather than a tuple of names
    # being written here. The `("nvidia", "riva")` literal that used to gate the
    # function-id line was a second copy of the aliasing those tables own.
    tts_key = config_mod.resolve_api_key(voice.api_key_env)
    tts_provider = voice.provider.strip().lower()
    tts_known = tts_provider in tts_mod.ADAPTERS
    safe_print(
        f"    speaking   {voice.provider}"
        f"{'' if tts_known else '  (UNKNOWN — no such speech provider)'}"
        f"  voice {voice.voice_id or '(none)'}"
    )
    safe_print(f"               {_key_state(voice.api_key_env, tts_key)}")

    asr_provider = (voice.asr_provider or voice.provider).strip().lower()
    asr_known = asr_provider in asr_mod.ADAPTERS
    asr_env = voice.asr_api_key_env or voice.api_key_env
    asr_key = config_mod.resolve_api_key(asr_env)
    safe_print(
        f"    listening  {voice.asr_provider or voice.provider}"
        f"{'' if asr_known else '  (UNKNOWN — no such speech provider)'}"
        f"  (Ctrl+N in `mj chat`)"
    )
    safe_print(f"               {_key_state(asr_env, asr_key)}")

    if not asr_known:
        safe_print(
            "               one of: " + ", ".join(sorted(asr_mod.ADAPTERS))
        )
        return

    # The per-provider settings with no sensible default, reported only where the
    # provider in use needs them — naming `asr_function_id` to someone pointed at
    # Groq would be noise. `_needs_function_id` asks the adapter table rather
    # than naming the aliases again.
    if asr_mod.needs_function_id(asr_provider):
        if voice.asr_function_id:
            safe_print("               asr_function_id set")
        else:
            safe_print(
                "               asr_function_id NOT SET — per model, from "
                "build.nvidia.com"
            )
    else:
        safe_print(f"               {voice.asr_base_url or 'asr_base_url NOT SET'}")
        safe_print(f"               model {voice.asr_model or 'NOT SET'}")


def _expiry_note(expiries: dict, model: str) -> str:
    """``  expires 31 Dec (81 days)`` for a model that has a date, else "".

    Silent for a model with no date, which is most of them — a report that said
    "expires: never" for every row would train you to stop reading the column
    that matters. Loud only when the date is close, since that is the whole
    point: the failure this prevents is noticing three weeks too late.
    """
    from majordomo import limits as limits_mod

    date_text = expiries.get(model)
    if not date_text:
        return ""
    days = limits_mod.days_until(date_text)
    if days is None:
        return f"   expires {date_text}"
    when = date_text[:10]
    if days < 0:
        return f"   EXPIRED {when} — it may stop answering at any time"
    if days <= 30:
        return f"   EXPIRES in {days} days ({when})"
    return f"   expires {when} ({days} days)"


def _print_quota(config) -> None:
    """How much of today's free allowance is left.

    Printed because the limit is **one pool shared by every free model on the
    account**, not a per-model quota — measured at ``used 51, limit 50`` with
    two different models configured. An agent task is one request per step, so
    a single task can spend a fifth of a day, and the only way to find that out
    was to run out mid-sentence. Twice.

    Costs nothing against the allowance it reports: ``/api/v1/key`` is
    metadata, not a completion.

    Silent when it cannot be read, rather than guessing. A paid account, a local
    model and an unreachable network all land here, and none of them wants a
    line about free-tier requests.
    """
    from majordomo import limits as limits_mod

    free = limits_mod.free_requests(config)
    if free is None:
        return
    remaining, limit = free
    safe_print("")
    note = "" if remaining else "  — wait for the reset, or add credits"
    safe_print(f"  free today {remaining} of {limit} requests left{note}")
    safe_print(
        f"  {'':<10} shared by every :free model; one agent step is one request"
    )


def _print_settings() -> None:
    """Every key ``--set`` accepts, with its default. From ``config.settable``."""
    from majordomo.config import settable

    safe_print("Settings `mj config --set KEY=VALUE` accepts:")
    for dotted, default in sorted(settable().items()):
        shown = (
            "true"
            if default is True
            else "false"
            if default is False
            else f'"{default}"'
            if default == ""
            else default
        )
        safe_print(f"  {dotted:<44} {shown}")


def _price_label(entry: dict) -> str:
    """What a model costs, per million tokens, in ASCII.

    OpenRouter publishes per-token decimal strings — ``{"prompt": "0.000002"}``
    — which is six leading zeros of nothing anyone can read. Per million is the
    unit the rest of the industry quotes and the one that fits a column.
    """
    prompt, completion = entry.get("prompt", 0.0), entry.get("completion", 0.0)
    if not prompt and not completion:
        return "free"
    return f"${prompt * 1e6:.2f}/${completion * 1e6:.2f} per M"


def _short_expiry(entry: dict) -> str:
    """``EXPIRES 12d`` and nothing longer.

    Not `_expiry_note`, whose "EXPIRED … — it may stop answering at any time"
    branch is 48 characters: `keys.choose` truncates every row at the terminal
    width and a label that spends its budget on one column loses the others.
    Same thresholds, shorter words.
    """
    from majordomo import limits as limits_mod

    date_text = entry.get("expires")
    if not date_text:
        return ""
    days = limits_mod.days_until(str(date_text))
    if days is None:
        return "EXPIRES?"
    if days < 0:
        return "EXPIRED"
    if days <= 30:
        return f"EXPIRES {days}d"
    return f"expires {days}d"


def _candidates(listing: dict, needs, current: str, all_models: bool) -> list[str]:
    """Model ids this role can use, best first.

    **The current value leads.** ``keys.choose`` starts with the cursor on index
    0 and Enter is the easiest key in the world to press, so whatever is first
    is what a mis-keystroke selects. Sorting by context would put
    ``thinkingmachines/inkling:free`` there — which answers *403, only available
    on agentic harnesses*, and which this project has already been caught by. So
    Enter changes nothing, and `_apply_setting`'s "was already that" path says
    so.

    Then free before paid, then cheaper before dearer, then longer context, then
    alphabetical so the order is stable between runs.
    """
    usable = []
    for model, entry in listing.items():
        if model == current:
            continue
        # Every role here reads text and writes text, so a model that answers in
        # audio or images is not a candidate for any of them.
        if not entry.get("text", True):
            continue
        if needs.tools and not entry.get("tools"):
            continue
        if needs.min_context and (entry.get("context") or 0) < needs.min_context:
            continue
        paid = bool(entry.get("prompt") or entry.get("completion"))
        if paid and not all_models:
            continue
        usable.append((paid, entry.get("prompt") or 0.0, -(entry.get("context") or 0), model))
    usable.sort()
    return ([current] if current else []) + [model for *_rest, model in usable]


#: How many picks one `--pick` will take before giving up.
#:
#: A loop guard first: without one, a chooser that keeps answering the same way
#: would walk the whole listing a request at a time.
#:
#: **Was three, which running it showed to be too few.** The argument for three
#: was that each rejected pick costs a real model call. It does, and on NVIDIA's
#: listing that call comes back in 0.2 seconds because the common rejection is
#: an instant 404 — so the spending it was guarding against is not where the
#: cost is. Meanwhile the first three ids alphabetically are `01-ai/yi-large`,
#: `adept/fuyu-8b` and `ai21labs/jamba-1.5-large-instruct`, all three of which
#: answer `Not found for account`. A user pressing the down arrow once got
#: "Nothing written" having never reached a model that works.
#:
#: Eight is still bounded and still cheap, and is enough to get through the dead
#: entries a bare listing scatters through itself.
_PICK_ATTEMPTS = 8


def _bare_candidates(listing: dict, current: str) -> list[str]:
    """Every id a provider named, current first. The unfiltered sibling.

    ``_candidates`` cannot serve here: its filters read ``entry.get("tools")``
    and ``entry.get("context")``, and a provider that publishes neither would
    have every one of its models excluded from the roles that need them — a
    filter answering "nothing matches" where the truth is "nobody said".

    Alphabetical, because none of ``_candidates``' orderings exist: there is no
    price to sort by, no context length, and no expiry. The current value still
    leads for the reason ``_candidates`` gives — ``keys.choose`` starts on index
    0 and Enter is the easiest key in the world to press.
    """
    rest = sorted(model for model in listing if model != current)
    return ([current] if current else []) + rest


def _answers_as_needed(model: str, leg, brain, needs) -> str:
    """``""`` when one real request got what the role needs. Else why not.

    The gap this closes is one ``_endpoint_serves`` already names and declines
    to fix: *"`inkling:free` reports `status: 0` and still answers 403, only
    available on agentic harnesses — `status` means the endpoint serves, not
    that you may use it. Only calling it reveals that."* So this calls it.

    Needed most where there is no registry to filter on, and worth it where
    there is: measured against the shipped NVIDIA leg, a listing of 85 models
    contains one that answers ``404 Not found for account``, several that are
    not on the chat route at all, and one that answers ``400 "auto" tool choice
    requires --enable-auto-tool-choice``. None of that is visible from a name.
    """
    from majordomo import llm

    return llm.verify_model(brain, leg, model, want_tools=needs.tools)


def _pick_model(target: Path, role: str, config, all_models: bool = False) -> None:
    """``mj config --pick <role>``: choose a model from what the role can use.

    ``--set`` works only if you already know an id to type. Nothing listed what
    was available, what it cost, whether it did tool calling, or when it was due
    to be withdrawn — while the registry publishes all four.

    Deliberately **not** in first run, which states the models rather than asking
    because *"'Which model should write your spoken briefing?' is unanswerable by
    someone who installed this a minute ago"*. A picker belongs where somebody
    has a reason to be choosing.
    """
    from majordomo import config as config_mod, keys, limits as limits_mod

    field = dict((label, f) for label, f, _p in config_mod.MODEL_ROLES).get(role, "")
    purpose = dict((label, p) for label, _f, p in config_mod.MODEL_ROLES).get(role, "")
    needs = config_mod.ROLE_NEEDS.get(role, config_mod.RoleNeeds())
    brain = config.brain

    # Which registry to ask: the leg this role's requests actually go to. For
    # the fallback roles on a second provider that is a different catalogue,
    # which is the whole reason `config.Leg` exists.
    leg = (
        config_mod.fallback_leg(brain)
        if field in config_mod.FALLBACK_FIELDS
        else config_mod.primary_leg(brain)
    )
    listing = limits_mod.catalogue(leg.base_url)
    # A provider that publishes capabilities, or one that publishes only names.
    #
    # Two paths rather than one degraded path, because the difference is not
    # cosmetic: a bare entry has no `tools` and no `context`, and `_candidates`
    # reads both with `.get`, so running a bare listing through it would exclude
    # *every* model from the agent and fallback roles — the filter would answer
    # "nothing matches" when what it means is "nobody said".
    rich = bool(listing)
    if not rich:
        listing = {name: {} for name in limits_mod.model_ids(leg.base_url, leg.api_key_env)}
    if not listing:
        # The sentence `limits.describe` already uses, for the same situation.
        safe_print(f"No model registry for this provider ({leg.provider}).")
        safe_print(f"  `mj config --set brain.{field}=<id>` sets it directly.")
        return

    current = getattr(brain, field, "") or ""
    options = (
        _candidates(listing, needs, current, all_models)
        if rich
        else _bare_candidates(listing, current)
    )
    if options and not stdin_is_interactive():
        # The `--resume` precedent: a picker needs somebody to answer it. Worth
        # refusing rather than degrading, because `keys.choose`'s no-raw-reads
        # fallback prints the list *unwindowed* — fine for 17 free models, 399
        # lines with `--all`. Note this guard is also what hid the `--resume`
        # picker's crash for a release: the condition that makes it safe is the
        # condition that keeps a test harness out, which is why the tests below
        # patch `keys.choose` instead of driving a console.
        safe_print(f"--pick needs a terminal. {len(options)} models match {role};")
        safe_print(f"  `mj config --set brain.{field}=<id>` sets one directly.")
        return
    if not options:
        safe_print(f"No models match what {role} needs.")
        return

    if not rich:
        # Said once, before the list, because every mark the rich path shows is
        # about to be missing and a silent absence reads as "free, no expiry,
        # no tool calling" rather than as "unknown".
        # Three sentences, each of which was wrong by omission in the first
        # version of this message.
        safe_print(f"{leg.provider} publishes names only, not capabilities.")
        # Said because `--all`'s help promises "free only by default", and that
        # promise is void here: the guard is
        # `listing.get(chosen, {}).get("prompt")` and a bare entry is `{}`, so
        # nothing can fire whatever a model costs. Better to say the default
        # does not apply than to let the help text speak for code that cannot
        # keep it.
        safe_print("  nothing published a price, so none of them are filtered.")
        # "whichever you pick" was false for the first row, which is the one
        # Enter lands on: the current value is deliberately not verified, and
        # the sentence was printed above the list that exempts it.
        safe_print("  any model you change to is tried once before it is written.")

    # Rejected picks come out of the list rather than being offered again, and
    # the attempts are bounded: a pick that costs a real request must not be
    # something a wrong answer can spend indefinitely.
    for _attempt in range(_PICK_ATTEMPTS):
        if not options:
            safe_print(f"Nothing left that {role} can use.")
            return

        labels = []
        for model in options:
            entry = listing.get(model, {})
            context = entry.get("context") or 0
            marks = " ".join(
                part
                for part in (
                    f"{context // 1000}k" if context else "",
                    _price_label(entry) if rich else "",
                    _short_expiry(entry),
                    "(current)" if model == current else "",
                )
                if part
            )
            labels.append(f"{model}  {marks}" if marks else model)

        try:
            index = keys.choose(f"Which model for {role} ({purpose})?", labels)
        except KeyboardInterrupt:
            # Re-raised by `choose` on purpose so a caller can tell "I changed
            # my mind" from "I picked nothing". `cmd_setup` does the same.
            safe_print("")
            return
        if index is None or not 0 <= index < len(options):
            # `None` is "I picked nothing", and `cmd_setup` reads it the same
            # way. The range check is here because the retry loop made a stale
            # index *representable*: `keys.choose` is handed this round's labels
            # and answers with an index into them, so it cannot arrive through
            # the picker — but before the retry, one call meant one list and the
            # question could not be asked twice. An `IndexError` out of a config
            # command is a poor way to discover that.
            safe_print("(nothing changed)")
            return

        chosen = options[index]
        if not all_models and listing.get(chosen, {}).get("prompt"):
            safe_print("(that one is not free — pass --all to choose paid models)")
            return
        if not _endpoint_serves(chosen, leg):
            options = [model for model in options if model != chosen]
            continue
        # Enter on the current value changes nothing, so there is nothing to
        # verify — and a real request spent confirming the status quo would make
        # the safest keystroke in the picker the one that costs something.
        reason = (
            "" if chosen == current else _answers_as_needed(chosen, leg, brain, needs)
        )
        if reason:
            safe_print(f"{chosen} cannot do this job: {reason}")
            options = [model for model in options if model != chosen]
            continue
        _apply_setting(target, f"brain.{field}={chosen}")
        return

    safe_print(f"Nothing written. `mj config --pick {role}` to try again.")


def _endpoint_serves(model: str, leg) -> bool:
    """Is anything actually serving this model? Said before it is written.

    One request, for the one model that was chosen — endpoint health is only on
    ``/models/{id}/endpoints``, so a whole list cannot be checked but a single
    pick can. This is the `nemotron-3-super-120b-a12b` case: free, no expiry
    date, 262,144 context, and `404 Not found for account` because every
    endpoint reports `status: -5`. It sat in the defaults for weeks.

    **What this cannot catch, said rather than hoped:** `inkling:free` reports
    `status: 0` and still answers *403, only available on agentic harnesses* —
    `status` means the endpoint serves, not that you may use it. Only calling it
    reveals that, and a list of known-gated ids would be the blocklist-over-
    verification inversion `set_in_file`'s round-trip already rejects. So the
    residue stays, and the only honest thing to do about it is name it here.
    """
    from majordomo import limits as limits_mod

    health = limits_mod.endpoint_health(model, leg.base_url)
    if health is False:
        safe_print(f"{model} is listed but nothing is serving it right now.")
        safe_print("  (that is what happened to nemotron-3-super-120b — pick another)")
        return False
    return True


def _discard_unused_backup(backup: Path | None, target: Path) -> None:
    """Remove a backup that backs up nothing.

    ``--set`` copies the file before writing, which is right, and then
    ``set_in_file`` may rewrite it byte for byte. Every no-op ``--set`` left a
    dated ``.bak`` behind, so a config directory accumulated copies that differ
    from each other in nothing at all — and a real backup became harder to
    find among them, which is the opposite of what keeping one is for.

    Only ever a file this function's caller created moments earlier, and only
    when it is identical to what it copied.
    """
    if backup is None:
        return
    try:
        if backup.read_text(encoding="utf-8") == target.read_text(encoding="utf-8"):
            backup.unlink()
    except OSError:
        # A backup we could not tidy away is not a reason to fail the command.
        pass


def _apply_setting(target: Path, assignment: str) -> None:
    """``--set KEY=VALUE``: change one line and say what changed.

    Editing the YAML by hand was the only way to change any of this, and the
    cost was concrete: a user's `agent_model` stayed pinned to a model three
    weeks from withdrawal while the default had already moved, and nothing in
    the tool could have told them apart.

    Reports before and after by **reading the file back** rather than by
    trusting the write. That is the one check worth making here: a surgical
    line edit that matched the wrong line, or no line, would otherwise report
    success for a file that still says what it said.
    """
    from majordomo.config import NoSuchSetting, names_setting, set_in_file

    key, sep, raw = assignment.partition("=")
    if not sep:
        print(
            f"error: --set wants KEY=VALUE, not {assignment!r}\n"
            "  try: mj config --set brain.agent_reasoning=false",
            file=sys.stderr,
        )
        sys.exit(1)

    backup = None
    if target.is_file():
        # Beside the file it copies and named after it, as `firstrun` does —
        # one surgical edit is cheap to undo only if the original still exists.
        from datetime import datetime

        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        backup = target.with_name(f"{target.stem}.{stamp}{target.suffix}.bak")
        try:
            backup.write_text(target.read_text(encoding="utf-8"), encoding="utf-8")
        except OSError as exc:
            print(f"error: could not back up {target}: {exc}", file=sys.stderr)
            sys.exit(1)

    # Asked before the write, because the write is what changes the answer.
    named_before = names_setting(target, key.strip())

    try:
        before, after = set_in_file(target, key.strip(), raw)
    except NoSuchSetting as exc:
        print(f"error: {exc}", file=sys.stderr)
        print("  `mj config --list` shows every setting.", file=sys.stderr)
        sys.exit(1)
    except OSError as exc:
        print(f"error: could not write {target}: {exc}", file=sys.stderr)
        sys.exit(1)

    if before == after and named_before:
        safe_print(f"{key.strip()} was already {after!r} — nothing changed.")
        _discard_unused_backup(backup, target)
        return
    if before == after:
        # The value matches the default, so nothing is "in force" differently —
        # but the file now says so itself, and for some keys that *is* the
        # change. `config.names_setting` has the measured case: writing
        # `fallback_base_url` at its default value is what opts a config out of
        # inheriting the primary's endpoint, and this branch used to report it
        # as a no-op.
        safe_print(f"{key.strip()}: now set to {after!r} in the file.")
        safe_print(f"  it was relying on the default, which is the same value —")
        safe_print("  but a setting the file names is one it keeps.")
    else:
        safe_print(f"{key.strip()}: {before!r} -> {after!r}")
    safe_print(f"  written to {target}")
    if backup is not None:
        safe_print(f"  previous version kept as {backup.name}")


def _print_folding(config) -> None:
    """When each conversation folds its history, and why that number.

    `mj config` reported every model and none of the limits applied to them,
    which was survivable while the limits were constants a reader could find in
    a file. They are derived now, so a number nobody can see would be a number
    nobody can check.

    Both values come from `limits`, the same functions the compaction code
    calls. Recomputing them here from `brain` and a context window would let the
    report disagree with the behaviour — the fault `_print_voice`'s docstring
    names, and worse than printing nothing.
    """
    from majordomo import limits

    safe_print("")
    safe_print("  History folding:")
    for label, role in (("chat", "chat"), ("agent", "agent")):
        threshold, why = limits.describe(config, role)
        safe_print(f"    {label:<9} {threshold:,} tokens")
        safe_print(f"    {'':<9}   {why}")


def _key_state(env_name: str, resolved: str | None) -> str:
    """One line about a credential. The three states `mj config` already used.

    Shared by the brain and voice sections rather than written twice: "set",
    "NOT SET" and "none needed" are the vocabulary a reader learns once, and two
    copies would eventually teach two.
    """
    # Padded to 11 columns, the width "file", "provider" and "speaking" are
    # already set in. Two sections printing the same fact at two indents is
    # fine; printing it at two *widths* reads as a different kind of line.
    if not env_name:
        return "key        none needed (the variable name is empty)"
    return f"key from   {env_name}  ({'set' if resolved else 'NOT SET'})"


def cmd_mic(args) -> None:
    """Report what your microphone sounds like, in the numbers voice input uses.

    Voice failing is almost always one threshold being wrong for one microphone,
    and nothing about the symptom says so — the recording just stops early. This
    turns that into a number you can put in the config.
    """
    from majordomo import asr

    config = _load_config(args)

    try:
        result = asr.measure(config.voice, seconds=args.seconds, write=safe_print)
    except asr.ASRError as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)

    safe_print("")
    safe_print(f"  quietest chunk    {result['min']:.0f}")
    safe_print(f"  median            {result['p50']:.0f}")
    safe_print(f"  90th percentile   {result['p90']:.0f}")
    safe_print(f"  loudest chunk     {result['max']:.0f}")
    safe_print(f"  threshold in use  {result['threshold']:.0f}")
    safe_print(f"  counted as quiet  {result['quiet_fraction']:.0%} of the time")
    # "stops at" without the qualifier is now wrong where it matters most: at
    # the chat prompt, Ctrl+N stops the recording and no pause does. The number
    # is still the one `record` uses when nobody is holding the key — which is
    # what this command measures — so it stays, with what it applies to said
    # out loud. The key keeps its name: a rename would be a second thing to
    # change for no gain, and `test_cli_assistant` pins it.
    safe_print(
        f"  longest quiet run {result['longest_quiet_ms']}ms "
        f"(a pause this long ends a recording that nobody is holding the key for; "
        f"the limit is {result['stops_at_ms']}ms)"
    )
    safe_print("")

    # p10 stands in for your pauses, p90 for your speech. The threshold has to
    # sit between them — and if there is no gap, the recording contained no
    # speech at all, which is a different problem with a different fix. Advising
    # a number in that case is how you end up told to set a threshold below your
    # own room tone.
    quiet_level = result["p10"]
    loud_level = result["p90"]

    if loud_level < max(quiet_level * 3, 1):
        safe_print(
            "Nothing here looks like speech — the loud and quiet parts sit at "
            "the same level, so this was room tone throughout. Run it again and "
            "talk for the whole measurement."
        )
        return

    if quiet_level < result["threshold"] < loud_level:
        safe_print("These look healthy — speech clears the threshold, pauses do not.")
        return

    if result["threshold"] >= loud_level:
        safe_print(
            "This would have cut you off: the threshold sits above your "
            "speaking level, so every chunk read as silence."
        )
    else:
        safe_print(
            "This would never stop on its own: the threshold sits below your "
            "room tone, so nothing ever reads as silence."
        )
    safe_print("Put this in ~/.majordomo/config.yml:")
    safe_print(f"\n  voice:\n    silence_rms: {int((quiet_level * loud_level) ** 0.5)}\n")


def cmd_review(args) -> None:
    """Hand a repository to Claude Code for a review.

    Majordomo cannot read code — its context is memory and GitHub *activity*.
    Rather than build a second code reviewer, it opens the one you already have.
    """
    from majordomo.resume import spawn_detached

    target = Path(args.directory or ".").resolve()
    if not target.is_dir():
        print(f"error: no directory at {target}", file=sys.stderr)
        sys.exit(1)

    safe_print(f"Opening Claude Code in {target}…")
    spawn_detached(["claude", "/code-review"], cwd=str(target))


def cmd_start(args) -> None:
    from majordomo import scaffold

    config = _load_config(args)
    idea = " ".join(args.idea).strip()
    if not idea:
        print("error: start what?", file=sys.stderr)
        sys.exit(1)

    try:
        scaffold.start(idea, config, dry_run=args.dry_run, write=safe_print)
    except scaffold.ScaffoldError as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)


# ---------------------------------------------------------------------------
# mj ask
# ---------------------------------------------------------------------------

def _shell_quote(text: str) -> str:
    """Quote a task so the printed command survives being pasted.

    Interpolating into double quotes broke on any task containing one:

        mj do "find the "TODO" markers"     <- three arguments, not one

    Double quotes with the inner ones escaped, always. The previous version
    reached for single quotes when the text held a double, which is correct in
    bash and PowerShell and **wrong in cmd.exe** — cmd has no single-quote
    syntax and passes them through as literal characters, so the command it
    printed could not be pasted into the shell this project is mostly used from.

    `\\"` is not cmd.exe's own escape either; cmd cannot represent an embedded
    double quote in a way the other two also accept. Rather than pick a form
    that is wrong somewhere and claim otherwise, this picks the one that works
    in two of three and `describe_quoting` says so out loud.
    """
    return '"' + text.replace('"', '\\"') + '"'


def describe_quoting(text: str) -> str:
    """A warning when the printed command will not paste everywhere, else "".

    Said only when it applies. A caveat attached to every command would be
    ignored by the time it mattered.
    """
    if '"' not in text:
        return ""
    return (
        "(the quotes are escaped for bash and PowerShell; cmd.exe cannot "
        "represent an embedded quote — retype it there)"
    )


def cmd_ask(args) -> None:
    """One question, one answer, no conversation state."""
    config = _load_config(args)
    question = " ".join(args.question).strip()
    if not question:
        print("error: ask what?", file=sys.stderr)
        sys.exit(1)
    answer_once(config, question, refresh=not args.no_refresh, explain=args.explain)


def answer_once(config, question: str, *, refresh: bool = True, explain: bool = False) -> None:
    """Ask once, print the answer, return. The whole of ``mj ask``'s body.

    Takes plain values rather than an ``argparse`` namespace, because the front
    door calls this too and its namespace carries none of ``ask``'s flags. A
    namespace parameter here would make the door an ``AttributeError``, and
    defaulting the flags on the root parser would push wrong defaults onto every
    subcommand instead of failing loudly — so: values.
    """
    from majordomo import activity as activity_mod
    from majordomo import context as context_mod
    from majordomo import markers, prompts
    from majordomo.llm import LLMError, MissingApiKey, complete

    # Opportunistic, never blocking: if the cache is old we try to top it up,
    # but a failure here costs freshness, not the answer.
    if refresh and activity_mod.is_stale():
        result = activity_mod.refresh(config)
        if result.error:
            print(f"warning: activity is stale ({result.error})", file=sys.stderr)

    ctx = context_mod.build(config, query=question)
    messages = prompts.build_ask_prompt(ctx.render(), question)

    if explain:
        print(f"context: {ctx.summary()}", file=sys.stderr)

    # The hand-off tool, here too. `mj ask` does not *run* anything -- it
    # prints the `mj do` line -- but the task it prints comes from the same
    # signal, and leaving this one on the marker would mean two ways of
    # proposing work, diverging. `classify_reply` below is still the fallback
    # for a provider with no tool support, which is why both paths stay.
    from majordomo import tools as tools_mod
    from majordomo.llm import complete_detailed

    try:
        completion = complete_detailed(
            messages,
            config.brain,
            config.brain.chat_model,
            tools=tools_mod.chat_schemas(),
        )
        reply = completion.text
    except MissingApiKey as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)
    except LLMError as exc:
        print(f"error: the model call failed ({exc})", file=sys.stderr)
        sys.exit(1)

    from majordomo import render as render_mod

    # The same rule `session.send` applies, for the same reason and in the same
    # order: the model is told to say nothing about a hand-off, so empty text
    # beside a `hand_off` call is correct. Substituting here fed
    # "(empty response)" into `handoff.kept` below and printed it as the model's
    # own prose. Asked of `completion.tool_calls` rather than of the parse
    # further down, because that parse needs `answer` to already exist.
    # The *task*, not merely the call — which is the same question
    # `session.send` asks of `pending_handoff`, and asking a cheaper one here
    # was the third time these two copies disagreed. A `hand_off` with an empty
    # or malformed task extracts to nothing, so there is no offer, nothing
    # stored and no reason given: `mj ask` printed a blank line and exited 0.
    handed_off = any(
        call.name == tools_mod.HANDOFF_TOOL.name
        and tools_mod.as_text(call.arguments.get("task")).strip()
        for call in completion.tool_calls
    )
    answer = (reply or "").strip()
    if not answer and not handed_off:
        answer = "(empty response)"

    # One-shot, so there is nobody to ask — print the command instead of an
    # offer. Anything `/agent` would say here is wrong: there is no chat to stay
    # in, and two different instructions in one output is worse than none.
    #
    # The *parse* is shared with `chat._offer_agent` via `classify_reply`. These
    # two had a copy each and disagreed twice — first about whether a leaked
    # tool call keeps its prose, then about whether the marker branch does. Both
    # times the branch that was already right stayed right and the sibling
    # stayed wrong, because nothing made them one algorithm. Only the "then
    # what" differs now, and it differs for a reason.
    handoff = prompts.classify_reply(answer, question)
    for callsite in completion.tool_calls:
        if callsite.name == tools_mod.HANDOFF_TOOL.name:
            task = tools_mod.as_text(callsite.arguments.get("task")).strip()
            if task:
                handoff = prompts.AgentHandoff(
                    task=task, leaked=False, kept=answer
                )

    if handoff is not None:
        if handoff.kept:
            safe_print(render_mod.render(handoff.kept))
            safe_print("")
        if handoff.leaked:
            safe_print(prompts.NO_TOOLS_HERE)
            safe_print("")

        # From `markers`, where `chat` reads it too. These were two literals and
        # they had already drifted — "files here." against "files:" — which was
        # harmless only while neither was stored. The chat copy has just stopped
        # being stored precisely because a stored sentence became load-bearing,
        # and a near-duplicate left here is how that comes back.
        safe_print(markers.OFFER_SENTENCE)
        safe_print(f"  mj do {_shell_quote(handoff.task)}")
        if handoff.dropped:
            # Same reason as chat's copy, and more pressing here: there is no
            # offer to decline, so the printed command is the only thing the
            # user will ever see of the task.
            safe_print(
                "  "
                + markers.DROPPED_LINES.format(
                    count=handoff.dropped, s="" if handoff.dropped == 1 else "s"
                )
            )
        caveat = describe_quoting(handoff.task)
        if caveat:
            safe_print(f"  {caveat}")
        return

    safe_print(render_mod.render(answer))


# ---------------------------------------------------------------------------
# mj activity
# ---------------------------------------------------------------------------

def cmd_activity(args) -> None:
    """Show what you have been doing on GitHub, from the local cache."""
    from majordomo import activity as activity_mod

    config = _load_config(args)
    # `or` would swallow --days 0, which is a legitimate "just today".
    days = args.days if args.days is not None else config.sources.github.activity_days

    if args.refresh:
        print("Fetching…", file=sys.stderr)
        result = activity_mod.refresh(config)
        # Not exclusive: one search can fail while the others return. Reporting
        # only the error would hide events we did get, and reporting only the
        # count would hide that the picture is incomplete.
        if result.fetched:
            print(f"Fetched {result.fetched}, {result.added} new.", file=sys.stderr)
        if result.error:
            print(f"warning: could not refresh ({result.error})", file=sys.stderr)

    events = activity_mod.recent(days=days)
    if not events:
        safe_print(f"No recorded activity in the last {days} days.")
        if not args.refresh:
            safe_print("(Run `mj activity --refresh` to fetch.)")
        return

    safe_print(activity_mod.digest(events, limit=args.limit))

    newest = activity_mod.newest_at()
    if newest is not None:
        safe_print(f"\nCache newest entry: {newest.date().isoformat()}")

    if args.debug:
        skipped = activity_mod.read_events_detailed().skipped
        if skipped:
            print(f"{skipped} unparseable line(s) in the log.", file=sys.stderr)


# ---------------------------------------------------------------------------
# mj remember
# ---------------------------------------------------------------------------

def _resolve_similar(similar) -> str:
    """Ask what to do about a memory that looks like an existing one.

    Returns "update", "keep" or "cancel".

    This used to refuse outright and tell you to re-run with a flag. But the
    similarity check is a noisy heuristic — see ``memory.find_similar`` — so a
    refusal is wrong often enough that the habit it teaches is reflexive
    ``--force``, which is the same as not having the check at all. A question
    costs one keystroke when it guesses wrong.

    Non-interactive callers still get the old refusal: a script must not block
    on a prompt nobody is there to answer.
    """
    safe_print(f"\n  This looks close to {similar.name!r}:")
    safe_print(f"    {similar.description}")

    if not stdin_is_interactive():
        print(
            f"error: re-run with --update {similar.name} to replace it, "
            f"or --force to keep both",
            file=sys.stderr,
        )
        return "cancel"

    try:
        answer = input("  [u]pdate it, [k]eep both, [c]ancel? ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        safe_print("")
        return "cancel"

    if answer.startswith("u"):
        return "update"
    if answer.startswith("k"):
        return "keep"
    return "cancel"


def cmd_remember(args) -> None:
    """Write, list, or forget one memory.

    Deliberately non-interactive. A prompt-and-confirm flow reads well in a demo
    and is miserable to script, to test, and to run from the tray — so a
    near-duplicate is *refused* with the name of what it collides with, and you
    re-run with --update or --force. The decision is still yours; it just
    happens in argv instead of at a blocking prompt.
    """
    from majordomo import memory as memory_mod

    config = _load_config(args)
    if not config.memory.enabled:
        print("error: memory is disabled in config", file=sys.stderr)
        sys.exit(1)

    if args.forget:
        try:
            existed = memory_mod.delete_memory(args.forget)
        except memory_mod.MemoryError_ as exc:
            print(f"error: {exc}", file=sys.stderr)
            sys.exit(1)
        if existed:
            safe_print(f"Forgot {args.forget}.")
        else:
            print(f"error: no memory named {args.forget!r}", file=sys.stderr)
            sys.exit(1)
        return

    if args.update and not args.text:
        # Silently listing here would look like the update succeeded.
        print(
            f"error: --update {args.update} needs the replacement text",
            file=sys.stderr,
        )
        sys.exit(1)

    if args.update and memory_mod.read_memory(args.update) is None:
        # A typo would otherwise create a *new* memory alongside the one it was
        # meant to replace — the exact duplicate this flag exists to avoid.
        print(f"error: no memory named {args.update!r} to update", file=sys.stderr)
        sys.exit(1)

    if not args.text:
        result = memory_mod.read_all_detailed()
        if not result.memories:
            safe_print("Nothing remembered yet.")
            safe_print('Add one with: mj remember "some fact about you"')
        for item in sorted(result.memories, key=lambda m: m.name):
            safe_print(f"  [{item.type:<10}] {item.name}")
            safe_print(f"               {item.description}")
        if result.skipped:
            print(
                f"\n{result.skipped} unreadable file(s) in the memory directory.",
                file=sys.stderr,
            )
        return

    text = " ".join(args.text).strip()

    if not args.update and not args.force:
        similar = memory_mod.find_similar(text)
        if similar is not None:
            choice = _resolve_similar(similar)
            if choice == "cancel":
                sys.exit(1)
            if choice == "update":
                args.update = similar.name

    try:
        written = memory_mod.write_memory(
            memory_mod.MemoryCandidate(description=text, type=args.type),
            overwrite=args.update,
        )
    except memory_mod.MemoryError_ as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)

    safe_print(f"Remembered as {written.name}.")


# ---------------------------------------------------------------------------
# mj install-hooks / uninstall-hooks
# ---------------------------------------------------------------------------

def cmd_install_hooks(args) -> None:
    from majordomo import install as install_mod

    try:
        result = install_mod.install()
    except install_mod.SettingsUnreadable as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)

    print(f"Wired into {result.settings_path}")
    for entry in result.added:
        print(f"  + {entry}")
    if result.backup:
        print(f"Backed up first to {result.backup}")
    print("\nRestart any running Claude Code sessions to pick the hooks up.")


def cmd_uninstall_hooks(args) -> None:
    from majordomo import install as install_mod

    try:
        result = install_mod.uninstall()
    except install_mod.SettingsUnreadable as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)

    print(f"Removed {result.removed} hook handler(s) from {result.settings_path}")
    if result.backup:
        print(f"Backed up first to {result.backup}")


# ---------------------------------------------------------------------------
# mj tray / mj install-trigger
# ---------------------------------------------------------------------------

def cmd_tray(args) -> None:
    from majordomo import tray

    config = _load_config(args)
    try:
        tray.run(config)
    except tray.TrayUnavailable as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        pass


def cmd_install_trigger(args) -> None:
    from majordomo import trigger

    try:
        registered, warnings = trigger.install()
    except trigger.TriggerError as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)

    print("Registered scheduled tasks:")
    for name in registered:
        print(f"  + {name}")
    for warning in warnings:
        print(f"warning: {warning}", file=sys.stderr)


def cmd_uninstall_trigger(args) -> None:
    from majordomo import trigger

    try:
        removed = trigger.uninstall()
    except trigger.TriggerError as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)
    print(f"Removed {removed} scheduled task(s).")


# ---------------------------------------------------------------------------
# mj hook (invoked by Claude Code, not by you)
# ---------------------------------------------------------------------------

def cmd_hook(args) -> None:
    # The hot path: this runs on every prompt you submit. It must import
    # nothing but the hook itself and the log it writes to.
    from majordomo.hook import run_hook

    # run_hook swallows everything and always returns 0. Anything that escaped
    # to here would still not be allowed to change the exit code.
    sys.exit(run_hook(args.event, args.matcher))


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mj",
        description=(
            "Your assistant, in the terminal. Run `mj` on its own to talk to it; "
            "it already knows what you have been working on."
        ),
        # ASCII only, deliberately: argparse prints this with a plain `print`,
        # not `safe_print`, and the front door prints help on the headless
        # branch — under pythonw, in a scheduled task, on whatever code page the
        # console happens to have. A help text that can raise is a help text
        # that fails exactly when you most need it.
        epilog=(
            "Everything else lives inside the session: run `mj`, then /help. "
            "The commands above are the stable ones - anything not listed here "
            "still works but may move."
        ),
    )
    parser.add_argument("--version", action="version", version=f"mj {__version__}")
    parser.add_argument("--config", help="path to a config file (default: ~/.majordomo/config.yml)")

    # Bare `mj` is the front door. Set as a parent default rather than checked
    # for afterwards: a subparser's own `set_defaults(func=…)` overwrites this
    # one when a subcommand is given, which is what makes the branch unnecessary
    # — and is worth a test rather than a comment, since it was the other way
    # round before Python 3.7.
    parser.set_defaults(func=cmd_door)

    # The metavar is set explicitly because `help=argparse.SUPPRESS` is not
    # enough on its own: it hides a subcommand's *description* but argparse still
    # prints every name in the auto-generated `{brief,sessions,resume,…}` choice
    # list, so a suppressed command is still advertised — the exact thing being
    # suppressed was meant to stop. Naming the stable set here is what actually
    # narrows the promise.
    # Listed in the order argparse prints them below, so the summary line and the
    # list under it read as the same list.
    sub = parser.add_subparsers(
        dest="command",
        metavar="{brief,chat,do,ask,config,setup,help}",
    )

    p_brief = sub.add_parser("brief", help="fetch, fuse, print and speak the briefing")
    p_brief.add_argument("--no-speak", action="store_true", help="text only")
    p_brief.add_argument(
        "--speak-if-needed",
        action="store_true",
        help="speak only when something actually needs you (what the wake trigger uses)",
    )
    p_brief.add_argument(
        "--explain",
        action="store_true",
        help="show which path each source took through the router, and why",
    )
    p_brief.set_defaults(func=cmd_brief)

    p_sessions = sub.add_parser("sessions")
    p_sessions.add_argument("--debug", action="store_true", help="report unparseable log lines")
    p_sessions.set_defaults(func=cmd_sessions)

    p_resume = sub.add_parser("resume")
    p_resume.add_argument("session_id", help="full id or a unique prefix")
    p_resume.add_argument("--dry-run", action="store_true", help="print the command, launch nothing")
    p_resume.set_defaults(func=cmd_resume)

    p_chat = sub.add_parser("chat", help="an interactive session with your context loaded")
    p_chat.add_argument(
        "--resume",
        nargs="?",
        const=True,
        metavar="ID",
        help="continue a conversation: the most recent, or one by id/prefix",
    )
    p_chat.add_argument(
        "--list", action="store_true", help="list saved conversations and exit"
    )
    p_chat.add_argument(
        "--forget",
        # `nargs="?" / const=True` exactly as `--resume` above, so the bare form
        # is the picker rather than an argparse error. It was the one asymmetry
        # left between the two flags, and it cost the two-step the picker was
        # added to remove: `--list`, read an id off the screen, type a second
        # command.
        nargs="?",
        const=True,
        metavar="ID",
        help="delete a conversation: one by id/prefix, or choose from the list",
    )
    p_chat.set_defaults(func=cmd_chat)

    p_do = sub.add_parser("do", help="give the agent a task in this directory")
    p_do.add_argument("task", nargs="+", help="what you want done")
    p_do.add_argument(
        "--directory", "-C", default=None, help="work here instead of the current directory"
    )
    p_do.add_argument(
        "--yes",
        action="store_true",
        help="approve every write and command without asking (careful)",
    )
    p_do.set_defaults(func=cmd_do)

    p_ask = sub.add_parser("ask", help="ask one question, with your context loaded")
    p_ask.add_argument("question", nargs="+", help="what to ask")
    p_ask.add_argument(
        "--no-refresh", action="store_true", help="use the activity cache as-is"
    )
    p_ask.add_argument(
        "--explain", action="store_true", help="report what context was loaded"
    )
    p_ask.set_defaults(func=cmd_ask)

    p_review = sub.add_parser("review")
    p_review.add_argument(
        "directory", nargs="?", default=None, help="the repo (default: here)"
    )
    p_review.set_defaults(func=cmd_review)

    # For `--pick`'s choices. Imported here rather than at module scope, as
    # every other use of `config` in this file is.
    from majordomo.config import MODEL_ROLES

    p_config = sub.add_parser(
        "config", help="show the active configuration, or install the example"
    )
    p_config.add_argument(
        "--init", action="store_true", help="write the annotated example config"
    )
    p_config.add_argument(
        "--force", action="store_true", help="overwrite an existing config file"
    )
    p_config.add_argument(
        "--set",
        metavar="KEY=VALUE",
        dest="set_value",
        help="change one setting, e.g. --set brain.agent_reasoning=false",
    )
    p_config.add_argument(
        "--list",
        action="store_true",
        dest="list_settings",
        help="every setting that --set accepts, with its default",
    )
    p_config.add_argument(
        "--pick",
        metavar="ROLE",
        dest="pick_role",
        # From MODEL_ROLES, so argparse rejects a typo with the real list and
        # there is no second copy of the role names to drift.
        choices=[label for label, _field, _purpose in MODEL_ROLES],
        help="choose a model for one role, with the arrow keys",
    )
    p_config.add_argument(
        "--all",
        action="store_true",
        help=(
            "with --pick, include paid models (free only by default, "
            "where the provider publishes prices at all)"
        ),
    )
    p_config.set_defaults(func=cmd_config)

    p_setup = sub.add_parser("setup", help="configure a key, hooks and the wake briefing")
    p_setup.add_argument(
        "--force", action="store_true", help="go through it again even if already set up"
    )
    p_setup.set_defaults(func=cmd_setup)

    # `mj` used to *be* the help. Something has to still list the commands now
    # that it opens a conversation instead, and `mj help` is what people type.
    sub.add_parser("help", help="list these commands").set_defaults(
        func=lambda _args: build_parser().print_help()
    )

    p_mic = sub.add_parser("mic")
    p_mic.add_argument(
        "--seconds", type=float, default=10.0, help="how long to record (default: 10)"
    )
    p_mic.set_defaults(func=cmd_mic)

    p_start = sub.add_parser("start")
    p_start.add_argument("idea", nargs="+", help="what you want to build")
    p_start.add_argument(
        "--dry-run", action="store_true", help="print what would happen, create nothing"
    )
    p_start.set_defaults(func=cmd_start)

    p_activity = sub.add_parser("activity")
    p_activity.add_argument(
        "--refresh", action="store_true", help="fetch from GitHub before showing"
    )
    p_activity.add_argument(
        "--days", type=int, default=None, help="window to show (default: config)"
    )
    p_activity.add_argument(
        "--limit", type=int, default=60, help="most entries to print (default: 60)"
    )
    p_activity.add_argument(
        "--debug", action="store_true", help="report unparseable log lines"
    )
    p_activity.set_defaults(func=cmd_activity)

    p_remember = sub.add_parser("remember")
    p_remember.add_argument(
        "text", nargs="*", help="the fact to remember; omit to list what is remembered"
    )
    p_remember.add_argument(
        "--type",
        default="user",
        choices=["user", "preference", "project", "reference"],
        help="what kind of fact this is (default: user)",
    )
    p_remember.add_argument(
        "--update", metavar="NAME", help="replace an existing memory instead of adding one"
    )
    p_remember.add_argument(
        "--force", action="store_true", help="write even if it looks like a duplicate"
    )
    p_remember.add_argument("--forget", metavar="NAME", help="delete a memory by name")
    p_remember.set_defaults(func=cmd_remember)

    sub.add_parser("install-hooks").set_defaults(
        func=cmd_install_hooks
    )
    sub.add_parser("uninstall-hooks").set_defaults(
        func=cmd_uninstall_hooks
    )

    sub.add_parser("tray").set_defaults(func=cmd_tray)
    sub.add_parser("install-trigger").set_defaults(func=cmd_install_trigger)
    sub.add_parser("uninstall-trigger").set_defaults(
        func=cmd_uninstall_trigger
    )

    p_hook = sub.add_parser("hook")
    p_hook.add_argument("--event", required=True)
    p_hook.add_argument("--matcher", default=None)
    p_hook.set_defaults(func=cmd_hook)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    # No "did we get a subcommand" branch: bare `mj` dispatches to `cmd_door`
    # through the parser's own default, and a subcommand overwrites it.

    # Fill missing env vars from ~/.majordomo/.env before anything reads them.
    # Real environment variables still win, so this only fills gaps — and it
    # means the tray and the Task Scheduler trigger find the same keys the CLI
    # does, which a shell export would never have reached.
    #
    # Skipped for the hook: it needs no credentials, and it runs on every prompt.
    if args.command != "hook":
        from majordomo import dotenv

        dotenv.load()

    args.func(args)


if __name__ == "__main__":  # pragma: no cover
    main()
