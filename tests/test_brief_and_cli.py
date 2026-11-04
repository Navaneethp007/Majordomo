"""Tests for the pipeline wiring, the CLI's degradation policy, and triggers."""
from __future__ import annotations

import pytest

from majordomo import brief, cli, hook, resume, trigger, tts
from majordomo import config as config_module
from majordomo.llm import LLMError, MissingApiKey
from majordomo.models import Briefing, NeedsYouItem, SourceReport

CFG = config_module.build(config_module.DEFAULTS)


# ---------------------------------------------------------------------------
# brief.gather — the parallel fan-out
# ---------------------------------------------------------------------------

def test_gather_runs_every_enabled_worker(monkeypatch, tmp_path):
    """Gmail ships disabled, so enable it explicitly here."""
    monkeypatch.setattr(brief.github, "run", lambda c: SourceReport("github", True, "gh"))
    monkeypatch.setattr(brief.gmail, "run", lambda c: SourceReport("gmail", True, "mail"))
    data = config_module._deep_merge(
        config_module.DEFAULTS, {"sources": {"gmail": {"enabled": True}}}
    )

    reports = brief.gather(config_module.build(data), tmp_path / "none.jsonl")

    assert {r.source for r in reports} == {"github", "gmail", "sessions"}


def test_gmail_ships_disabled():
    """Nothing provisions Gmail credentials, so left on it would fail every run
    — and a failing source makes the wake trigger speak, which is the noise
    --speak-if-needed exists to prevent."""
    assert CFG.sources.gmail.enabled is False


def test_gather_skips_disabled_sources(monkeypatch, tmp_path):
    data = config_module._deep_merge(
        config_module.DEFAULTS,
        {"sources": {"github": {"enabled": False}, "gmail": {"enabled": False}}},
    )
    reports = brief.gather(config_module.build(data), tmp_path / "none.jsonl")

    assert [r.source for r in reports] == ["sessions"]


def test_a_worker_thread_that_dies_becomes_a_stub(monkeypatch, tmp_path):
    """Workers are contracted not to raise, but a thread that dies anyway must
    not take the whole briefing with it."""
    def boom(config):
        raise RuntimeError("thread died")

    monkeypatch.setattr(brief.github, "run", boom)
    monkeypatch.setattr(brief.gmail, "run", lambda c: SourceReport("gmail", True, "mail"))

    reports = brief.gather(CFG, tmp_path / "none.jsonl")
    github_report = next(r for r in reports if r.source == "github")

    assert github_report.ok is False
    assert "thread died" in github_report.error


def test_explain_names_every_source_and_path():
    result = brief.BriefResult(
        briefing=Briefing("text"),
        reports=[
            SourceReport("github", True, "s", path="escalated", route_reason="too big"),
            SourceReport("sessions", True, "s", path="cheap", route_reason="local"),
        ],
    )
    explained = result.explain()

    assert "github" in explained and "escalated" in explained and "too big" in explained
    assert "sessions" in explained and "cheap" in explained


# ---------------------------------------------------------------------------
# CLI degradation policy
# ---------------------------------------------------------------------------

def test_brief_prints_text_before_speaking(monkeypatch, capsys):
    """Text output is never gated on audio."""
    spoken = []
    monkeypatch.setattr(
        brief, "run",
        lambda c, s=None: brief.BriefResult(briefing=Briefing("All quiet.")),
    )
    monkeypatch.setattr(tts, "speak", lambda t, c: spoken.append(t))

    cli.main(["brief"])

    assert "All quiet." in capsys.readouterr().out
    assert spoken == ["All quiet."]


def test_tts_failure_only_warns(monkeypatch, capsys):
    monkeypatch.setattr(
        brief, "run",
        lambda c, s=None: brief.BriefResult(briefing=Briefing("All quiet.")),
    )

    def boom(text, cfg):
        raise tts.TTSError("no audio device")

    monkeypatch.setattr(tts, "speak", boom)

    cli.main(["brief"])  # must not raise, must not exit non-zero

    captured = capsys.readouterr()
    assert "All quiet." in captured.out
    assert "could not speak" in captured.err


def test_missing_api_key_exits_one(monkeypatch, capsys):
    """Unrecoverable and yours to fix — the one case that stops."""
    def boom(config, state_file=None):
        raise MissingApiKey("Set the OPENROUTER_API_KEY environment variable")

    monkeypatch.setattr(brief, "run", boom)

    with pytest.raises(SystemExit) as exc:
        cli.main(["brief"])

    assert exc.value.code == 1
    assert "OPENROUTER_API_KEY" in capsys.readouterr().err


def test_no_speak_skips_audio(monkeypatch, capsys):
    def boom(text, cfg):
        raise AssertionError("--no-speak must not synthesize")

    monkeypatch.setattr(
        brief, "run", lambda c, s=None: brief.BriefResult(briefing=Briefing("Quiet."))
    )
    monkeypatch.setattr(tts, "speak", boom)

    cli.main(["brief", "--no-speak"])
    assert "Quiet." in capsys.readouterr().out


def test_needs_you_is_printed(monkeypatch, capsys):
    item = NeedsYouItem(
        kind="session_blocked", title="majordomo (vscode)",
        detail="Waiting for your approval.", source="sessions",
    )
    monkeypatch.setattr(
        brief, "run",
        lambda c, s=None: brief.BriefResult(briefing=Briefing("One thing.", [item])),
    )

    cli.main(["brief", "--no-speak"])

    out = capsys.readouterr().out
    assert "majordomo (vscode)" in out
    assert "Waiting for your approval." in out


def test_explain_flag_prints_routing(monkeypatch, capsys):
    monkeypatch.setattr(
        brief, "run",
        lambda c, s=None: brief.BriefResult(
            briefing=Briefing("Quiet."),
            reports=[SourceReport("github", True, "s", path="cheap", route_reason="small")],
        ),
    )

    cli.main(["brief", "--no-speak", "--explain"])

    assert "Routing:" in capsys.readouterr().out


def test_resume_dry_run_launches_nothing(monkeypatch, capsys):
    from majordomo.models import Session

    def boom(cmd):
        raise AssertionError("--dry-run must not launch")

    monkeypatch.setattr(resume, "launch", boom)
    monkeypatch.setattr(
        cli, "_live_sessions",
        lambda c: ([Session("abc-123", "vscode", "c:/x", "blocked", "2026-08-04T09:00:00+00:00")], 0),
    )

    cli.main(["resume", "abc", "--dry-run"])

    assert "vscode://Anthropic.claude-code/open?session=abc-123" in capsys.readouterr().out


def test_resume_unknown_id_exits_one(monkeypatch):
    monkeypatch.setattr(cli, "_live_sessions", lambda c: ([], 0))
    with pytest.raises(SystemExit) as exc:
        cli.main(["resume", "nope"])
    assert exc.value.code == 1


def test_resume_ambiguous_prefix_exits_one(monkeypatch):
    from majordomo.models import Session

    two = [
        Session("abc-1", "vscode", "c:/x", "blocked", "2026-08-04T09:00:00+00:00"),
        Session("abc-2", "vscode", "c:/x", "blocked", "2026-08-04T09:00:00+00:00"),
    ]
    monkeypatch.setattr(cli, "_live_sessions", lambda c: (two, 0))

    with pytest.raises(SystemExit) as exc:
        cli.main(["resume", "abc"])
    assert exc.value.code == 1


def test_hook_subcommand_always_exits_zero(monkeypatch):
    monkeypatch.setattr(hook, "run_hook", lambda e, m: 0)
    with pytest.raises(SystemExit) as exc:
        cli.main(["hook", "--event=SessionStart", "--matcher=startup"])
    assert exc.value.code == 0


# ---------------------------------------------------------------------------
# The front door
#
# Bare `mj` used to print help. It is now the product's single entrance, with
# four branches, because stdin has three states and not two: a terminal, a
# readable pipe, and neither. Under pytest it is the third — `isatty()` is False
# *and* `read()` raises — which is exactly the state a two-branch door gets
# wrong, so the plain `cli.main([])` case below is load-bearing.
# ---------------------------------------------------------------------------

def test_bare_invocation_with_no_readable_stdin_prints_help(capsys):
    """The headless branch: pythonw, a scheduled task, a captured test."""
    with pytest.raises(SystemExit) as exc:
        cli.main([])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "usage: mj" in out


def test_bare_invocation_answers_a_piped_question(monkeypatch, capsys):
    monkeypatch.setattr(cli, "stdin_payload", lambda: "what is on today?\n")
    asked = {}

    def fake_answer(config, question, **kwargs):
        asked["question"] = question
        asked["kwargs"] = kwargs

    monkeypatch.setattr(cli, "answer_once", fake_answer)

    cli.main([])

    assert asked["question"] == "what is on today?"
    # No flags on the door, so the defaults apply and nothing is passed.
    assert asked["kwargs"] == {}


def test_a_piped_empty_question_is_refused(monkeypatch, capsys):
    monkeypatch.setattr(cli, "stdin_payload", lambda: "   \n")
    monkeypatch.setattr(cli, "answer_once", lambda *a, **k: pytest.fail("should not ask"))

    with pytest.raises(SystemExit) as exc:
        cli.main([])
    assert exc.value.code == 1
    assert "ask what?" in capsys.readouterr().err


def test_an_oversized_payload_is_refused_by_size(monkeypatch, capsys):
    """`cat some.log | mj` must not become one enormous request."""
    monkeypatch.setattr(cli, "stdin_payload", lambda: "x" * (cli.MAX_PAYLOAD_BYTES + 1))
    monkeypatch.setattr(cli, "answer_once", lambda *a, **k: pytest.fail("should not ask"))

    with pytest.raises(SystemExit) as exc:
        cli.main([])
    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "limit is" in err
    assert "mj do" in err  # says what to use instead


def test_interactive_stdin_opens_the_session(monkeypatch):
    monkeypatch.setattr(cli, "stdin_payload", lambda: None)
    monkeypatch.setattr(cli, "stdin_is_interactive", lambda: True)
    monkeypatch.setattr(cli, "_enter_session", lambda config, args: None)

    from majordomo import firstrun

    monkeypatch.setattr(firstrun, "needed", lambda: False)

    cli.main([])  # must not raise, and must not print help


def test_the_door_runs_setup_once_then_enters(monkeypatch):
    monkeypatch.setattr(cli, "stdin_payload", lambda: None)
    monkeypatch.setattr(cli, "stdin_is_interactive", lambda: True)

    entered = []
    monkeypatch.setattr(cli, "_enter_session", lambda config, args: entered.append(True))

    from majordomo import firstrun

    ran = []
    monkeypatch.setattr(firstrun, "needed", lambda: True)
    monkeypatch.setattr(
        firstrun, "run", lambda **kw: ran.append(True) or firstrun.Report()
    )

    cli.main([])

    assert ran == [True]
    assert entered == [True]


def test_a_malformed_config_is_a_sentence_not_a_traceback(monkeypatch, capsys, tmp_path):
    """Survivable while every path was an explicit command; not now.

    `config.load` lets `yaml`'s exception through and `_load_config` only caught
    `ConfigFileNotFound`, so an unclosed quote met you with a `ScannerError`
    stack trace — as the first thing bare `mj` does.
    """
    from majordomo import paths

    bad = paths.majordomo_home() / "config.yml"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_text('brain:\n  chat_model: "unclosed\n', encoding="utf-8")

    monkeypatch.setattr(cli, "stdin_payload", lambda: "hello")

    with pytest.raises(SystemExit) as exc:
        cli.main([])

    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "could not read" in err
    assert "config --init" in err  # says what to do about it
    assert "Traceback" not in err


def test_a_malformed_config_stops_setup_cleanly_too(monkeypatch, capsys):
    from majordomo import paths

    bad = paths.majordomo_home() / "config.yml"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_text("brain: [\n", encoding="utf-8")

    monkeypatch.setattr(cli, "stdin_is_interactive", lambda: True)

    with pytest.raises(SystemExit) as exc:
        cli.main(["setup", "--force"])

    assert exc.value.code == 1
    assert "could not read" in capsys.readouterr().err


def test_a_subcommand_still_beats_the_door_default():
    """Pinned deliberately.

    The door is the *parent* parser's default `func`. A subparser's own
    `set_defaults` overwrites it on Python 3.7+, which is what makes the old
    "did we get a subcommand" branch unnecessary — but before 3.7 the parent
    default won, and `mj brief` would have opened a REPL. Worth a test rather
    than a comment.
    """
    parser = cli.build_parser()
    assert parser.parse_args([]).func is cli.cmd_door
    assert parser.parse_args(["brief"]).func is cli.cmd_brief
    assert parser.parse_args(["config"]).func is cli.cmd_config


def test_help_lists_the_stable_commands_and_not_the_rest(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    out = capsys.readouterr().out

    for stable in ("brief", "do", "ask", "chat", "config", "setup", "help"):
        assert stable in out, f"{stable} should be advertised"

    # Still dispatch, no longer advertised — that is what buys the freedom to
    # move them. `hook` was already hidden.
    for internal in ("install-trigger", "uninstall-hooks", "activity"):
        assert internal not in out, f"{internal} should be suppressed"


def test_suppressed_commands_still_work(monkeypatch):
    """Hidden is not removed."""
    parser = cli.build_parser()
    assert parser.parse_args(["activity"]).func is cli.cmd_activity
    assert parser.parse_args(["tray"]).func is cli.cmd_tray


# ---------------------------------------------------------------------------
# Wake / login triggers
# ---------------------------------------------------------------------------

LOGON = next(t for t in trigger.TASKS if t.kind == "logon")
WAKE = next(t for t in trigger.TASKS if t.kind == "wake")

def test_wake_task_uses_the_kernel_power_event():
    """'Woke from sleep' has no first-class trigger — it only exists as an
    event-log record, so it needs an XPath subscription."""
    xml = trigger.build_task_xml(WAKE, "python.exe", "-m majordomo.cli brief")

    assert "EventTrigger" in xml
    assert "Kernel-Power" in xml
    assert "EventID=107" in xml


def test_logon_uses_a_first_class_trigger():
    assert "LogonTrigger" in trigger.build_task_xml(LOGON, "py.exe", "args")


def test_logon_task_is_scoped_to_the_current_user():
    """Without a UserId the trigger covers every account on the machine, which
    needs administrator rights — that was the real cause of the
    `mj install-trigger` "Access is denied." failure."""
    xml = trigger.build_task_xml(LOGON, "py.exe", "args")
    assert f"<UserId>{trigger.current_user()}</UserId>" in xml
    assert xml.count("<UserId>") == 2, "both the trigger and the principal need it"


def test_there_is_no_boot_trigger():
    """A BootTrigger runs before login, so Windows treats it as machine-level
    and refuses without elevation. It also buys nothing: a boot is always
    followed by a logon, so it only ever added a duplicate briefing."""
    kinds = {t.kind for t in trigger.TASKS}
    assert kinds == {"logon", "wake"}
    for spec in trigger.TASKS:
        assert "BootTrigger" not in trigger.build_task_xml(spec, "py.exe", "args")


def test_task_xml_is_wellformed_with_awkward_characters():
    """Built with etree rather than string formatting so an & can't corrupt it."""
    import xml.etree.ElementTree as ET

    spec = trigger.TaskSpec("Majordomo\\Odd", "logon", "Brief me <now> & later")
    xml = trigger.build_task_xml(spec, "c:/py.exe", "-m majordomo.cli brief")

    parsed = ET.fromstring(xml.split("\n", 1)[1])
    assert parsed is not None


def test_task_does_not_wake_the_machine():
    """A briefing must never be the reason a laptop wakes up or stays awake."""
    xml = trigger.build_task_xml(LOGON, "py.exe", "args")
    assert "<StartWhenAvailable>false</StartWhenAvailable>" in xml


# ---------------------------------------------------------------------------
# Import weight — the hook runs on every prompt you submit
# ---------------------------------------------------------------------------

def test_cli_import_does_not_drag_in_the_network_stack():
    """`mj hook` fires on every prompt. Importing httpx and yaml on that path
    cost ~250ms per keystroke-to-response; every heavy import in cli.py is
    deliberately inside the command that needs it. This test is what stops a
    convenient top-level import from quietly putting it back."""
    import subprocess
    import sys

    probe = (
        "import sys, majordomo.cli; "
        "print(','.join(m for m in ('httpx','yaml','ssl') if m in sys.modules))"
    )
    out = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, timeout=60
    )

    assert out.stdout.strip() == "", f"cli.py now imports: {out.stdout.strip()}"


# ---------------------------------------------------------------------------
# should_speak — the wake trigger's voice policy
# ---------------------------------------------------------------------------

class _Args:
    def __init__(self, no_speak=False, speak_if_needed=False):
        self.no_speak = no_speak
        self.speak_if_needed = speak_if_needed


ITEM = NeedsYouItem(kind="session_blocked", title="t", detail="d", source="sessions")


def test_default_always_speaks():
    """You asked for a briefing at the keyboard; you get one aloud."""
    assert cli.should_speak(_Args(), CFG, Briefing("quiet", [])) is True


def test_no_speak_wins_over_everything():
    assert cli.should_speak(_Args(no_speak=True), CFG, Briefing("x", [ITEM])) is False


def test_speak_if_needed_is_silent_when_nothing_needs_you():
    """The whole point: no being told 'nothing is happening' out loud."""
    assert cli.should_speak(_Args(speak_if_needed=True), CFG, Briefing("quiet", [])) is False


def test_speak_if_needed_speaks_when_something_does():
    assert cli.should_speak(_Args(speak_if_needed=True), CFG, Briefing("x", [ITEM])) is True


def test_voice_disabled_in_config_silences_everything():
    data = config_module._deep_merge(config_module.DEFAULTS, {"voice": {"enabled": False}})
    muted = config_module.build(data)
    assert cli.should_speak(_Args(), muted, Briefing("x", [ITEM])) is False


def test_wake_trigger_uses_the_conditional_flag():
    """spec §8 says the wake cycle speaks; speaking unconditionally makes it
    noise. Asserted against the module constant the installer actually uses —
    passing the string into build_task_xml and checking it came back only
    proved the XML builder echoes its input, and stayed green if this reverted
    to --no-speak."""
    assert "--speak-if-needed" in trigger.BRIEF_ARGUMENTS
    assert "--no-speak" not in trigger.BRIEF_ARGUMENTS
    assert trigger.BRIEF_ARGUMENTS.startswith("-m majordomo.cli brief")


def test_task_xml_carries_the_real_arguments():
    xml = trigger.build_task_xml(WAKE, "pythonw.exe", trigger.BRIEF_ARGUMENTS)
    assert trigger.BRIEF_ARGUMENTS in xml


# ---------------------------------------------------------------------------
# Silence must not be ambiguous, and must not repeat forever
# ---------------------------------------------------------------------------

from datetime import datetime, timedelta, timezone  # noqa: E402

T0 = datetime(2026, 8, 8, 9, 0, tzinfo=timezone.utc)
OK_REPORT = SourceReport("github", True, "all fine")
DEAD_REPORT = SourceReport.failed("github", "401 token expired")


def test_a_failed_source_is_worth_speaking(monkeypatch):
    """Under pythonw.exe there is no console — sys.stdout is None and prints go
    nowhere, so audio is the only channel. An expired token producing the same
    silence as a quiet morning is indistinguishable from 'all clear'."""
    assert cli.should_speak(
        _Args(speak_if_needed=True), CFG, Briefing("github is down", []),
        [DEAD_REPORT], now=T0,
    ) is True


def test_all_healthy_and_nothing_pending_stays_silent(monkeypatch):
    assert cli.should_speak(
        _Args(speak_if_needed=True), CFG, Briefing("quiet", []), [OK_REPORT], now=T0,
    ) is False


def test_cold_boot_does_not_speak_twice(monkeypatch):
    """OnLogon fires at once and OnBoot a minute later; MultipleInstancesPolicy
    is per-task and cannot dedupe across them."""
    briefing = Briefing("one blocked session", [ITEM])
    args = _Args(speak_if_needed=True)

    first = cli.should_speak(args, CFG, briefing, [OK_REPORT], now=T0)
    second = cli.should_speak(args, CFG, briefing, [OK_REPORT], now=T0 + timedelta(minutes=1))

    assert first is True
    assert second is False


def test_unchanged_situation_stops_repeating(monkeypatch):
    """Kernel-Power 107 fires on every modern-standby resume. A session blocked
    since morning must not be read out on every lid open."""
    briefing = Briefing("still blocked", [ITEM])
    args = _Args(speak_if_needed=True)

    cli.should_speak(args, CFG, briefing, [OK_REPORT], now=T0)
    for minutes in (5, 30, 90):
        assert cli.should_speak(
            args, CFG, briefing, [OK_REPORT], now=T0 + timedelta(minutes=minutes)
        ) is False


def test_a_new_item_speaks_immediately(monkeypatch):
    """Cooldown must suppress repetition, never news."""
    args = _Args(speak_if_needed=True)
    cli.should_speak(args, CFG, Briefing("x", [ITEM]), [OK_REPORT], now=T0)

    fresh = NeedsYouItem(kind="review_request", title="repo#99", detail="d", source="github")
    assert cli.should_speak(
        args, CFG, Briefing("x", [ITEM, fresh]), [OK_REPORT], now=T0 + timedelta(minutes=2)
    ) is True


def test_the_same_situation_speaks_again_after_the_cooldown(monkeypatch):
    args = _Args(speak_if_needed=True)
    cli.should_speak(args, CFG, Briefing("x", [ITEM]), [OK_REPORT], now=T0)

    assert cli.should_speak(
        args, CFG, Briefing("x", [ITEM]), [OK_REPORT], now=T0 + timedelta(hours=3)
    ) is True


def test_manual_brief_ignores_the_gate_entirely():
    """You typed `mj brief`. You get it aloud, however recently it last spoke."""
    args = _Args()
    assert cli.should_speak(args, CFG, Briefing("x", [ITEM]), [OK_REPORT], now=T0) is True
    assert cli.should_speak(args, CFG, Briefing("x", [ITEM]), [OK_REPORT], now=T0) is True


# ---------------------------------------------------------------------------
# safe_print — a cp1252 console must not be able to kill a briefing
# ---------------------------------------------------------------------------

def test_safe_print_survives_an_unencodable_character():
    """sys.stdout.encoding is cp1252 on a default Windows console, where
    print('\U0001f916') raises UnicodeEncodeError. Marketing subject lines are
    full of emoji, so this would crash mj brief on most runs."""
    import io

    buffer = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", newline="")
    cli.safe_print("Automated run finished \U0001f916", file=buffer)

    buffer.seek(0)
    assert "Automated run finished" in buffer.read()


def test_safe_print_is_a_noop_without_a_console():
    """pythonw.exe under Task Scheduler may have no stdout at all."""
    cli.safe_print("anything", file=None) if False else None
    import majordomo.cli as m
    real, m.sys.stdout = m.sys.stdout, None
    try:
        m.safe_print("must not raise")
    finally:
        m.sys.stdout = real


def test_context_is_printed_under_its_own_heading(monkeypatch, capsys):
    """'Also waiting' must be visually separate from 'Needs you' — merging them
    is how a digest turns into a to-do list."""
    from majordomo.models import ContextItem

    mail = ContextItem(kind="unread_mail", title="Priya: Invoice rounding",
                       detail="Unread.", source="gmail")
    monkeypatch.setattr(
        brief, "run",
        lambda c, s=None: brief.BriefResult(briefing=Briefing("Quiet.", [], [mail])),
    )

    cli.main(["brief", "--no-speak"])
    out = capsys.readouterr().out

    assert "Also waiting" in out
    assert "Needs you" not in out
    assert "Priya: Invoice rounding" in out


# ---------------------------------------------------------------------------
# An unconfigured source is not an outage
# ---------------------------------------------------------------------------

def test_an_unconfigured_source_does_not_make_the_wake_trigger_speak():
    """"You never gave me a Gmail password" is a setup state, not news. Treating
    it as an outage made the trigger talk aloud on every single wake."""
    stub = SourceReport.failed("gmail", "no Gmail credentials", unconfigured=True)

    assert cli.should_speak(
        _Args(speak_if_needed=True), CFG, Briefing("quiet", []), [stub], now=T0
    ) is False


def test_a_genuinely_broken_source_still_speaks():
    """A source that was working and stopped is worth interrupting for."""
    stub = SourceReport.failed("github", "401 token expired")

    assert cli.should_speak(
        _Args(speak_if_needed=True), CFG, Briefing("github is down", []), [stub], now=T0
    ) is True


def test_sessions_and_brief_agree_on_liveness(monkeypatch):
    """_live_sessions used to drop active_timeout_minutes, so `mj sessions` used
    the hardcoded default while `mj brief` used the configured value."""
    captured = {}
    import majordomo.workers.sessions as sessions_mod

    def spy(events, now=None, stale_after_hours=72, active_timeout_minutes=90):
        captured["timeout"] = active_timeout_minutes
        return []

    monkeypatch.setattr("majordomo.workers.sessions.fold", spy)
    data = config_module._deep_merge(
        config_module.DEFAULTS, {"sources": {"sessions": {"active_timeout_minutes": 15}}}
    )
    cli._live_sessions(config_module.build(data))

    assert captured["timeout"] == 15


# ---------------------------------------------------------------------------
# A retired scheduled task must still be removable
# ---------------------------------------------------------------------------

def test_uninstall_sweeps_retired_task_names():
    """Dropping OnBoot from TASKS without this would make it unremovable — a
    live duplicate briefing beyond the reach of the fix that removed it."""
    deleted = []
    import majordomo.trigger as trig

    real = trig._run_schtasks
    trig._run_schtasks = lambda args: (
        deleted.append(args[2]) or type("R", (), {"returncode": 0})()
    )
    try:
        trig.uninstall()
    finally:
        trig._run_schtasks = real

    assert r"Majordomo\OnBoot" in deleted
    assert r"Majordomo\OnLogon" in deleted
    assert r"Majordomo\OnWake" in deleted


def test_safe_print_flushes_the_fallback_branch_too():
    """`flush=True` was on the print inside the try; the UnicodeEncodeError
    fallback did a bare write. That branch exists *for* emoji-bearing lines, so
    the ordering bug survived in exactly the case the flush was added to fix."""
    from unittest import mock

    from majordomo import cli

    stream = mock.MagicMock()
    stream.encoding = "cp1252"
    stream.write.side_effect = None

    with mock.patch("builtins.print", side_effect=UnicodeEncodeError(
        "cp1252", "x", 0, 1, "no")):
        cli.safe_print("a briefing with \U0001f916 in it", file=stream)

    stream.write.assert_called_once()
    stream.flush.assert_called_once()


def test_a_closed_stream_in_the_fallback_does_not_raise():
    from unittest import mock

    from majordomo import cli

    stream = mock.MagicMock()
    stream.encoding = "cp1252"
    stream.flush.side_effect = ValueError("closed")

    with mock.patch("builtins.print", side_effect=UnicodeEncodeError(
        "cp1252", "x", 0, 1, "no")):
        cli.safe_print("\U0001f916", file=stream)


# ---------------------------------------------------------------------------
# mj chat --forget
#
# The matching is `--resume`'s, deliberately: two matching rules over one set
# of files is how you get a command that deletes something other than what you
# just looked at.
# ---------------------------------------------------------------------------


def _saved(tmp_path, monkeypatch, *names):
    from majordomo import session as session_mod

    monkeypatch.setattr(session_mod, "chats_dir", lambda: tmp_path)
    paths = []
    for name in names:
        path = tmp_path / (name + ".jsonl")
        path.write_text("{}\n", encoding="utf-8")
        paths.append(path)
    return paths


def test_forget_by_prefix_deletes_without_asking_when_nothing_can_ask(
    tmp_path, monkeypatch, capsys
):
    """Naming the thing is the authorisation when there is nobody to ask —
    `mj remember --forget` makes the same argument about scripts."""
    from majordomo import cli

    doomed, = _saved(tmp_path, monkeypatch, "20260901-120000")
    monkeypatch.setattr(cli, "stdin_is_interactive", lambda: False)

    cli.main(["chat", "--forget", "20260901"])

    assert not doomed.exists()
    assert "Deleted" in capsys.readouterr().out


def test_forget_asks_when_somebody_is_there(tmp_path, monkeypatch):
    """A mistyped prefix should not be silent when something can come back and
    check — `stdin_is_interactive` is already the predicate for exactly this."""
    from majordomo import cli

    kept, = _saved(tmp_path, monkeypatch, "20260901-120000")
    monkeypatch.setattr(cli, "stdin_is_interactive", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _prompt: "n")

    cli.main(["chat", "--forget", "20260901"])

    assert kept.exists()


def test_an_ambiguous_prefix_says_how_many(tmp_path, monkeypatch, capsys):
    from majordomo import cli

    _saved(tmp_path, monkeypatch, "20260901-120000", "20260901-130000")

    with pytest.raises(SystemExit):
        cli.main(["chat", "--forget", "202609"])

    assert "matches 2" in capsys.readouterr().err
    assert len(list(tmp_path.glob("*.jsonl"))) == 2


def test_a_missing_prefix_says_so_rather_than_deleting_the_nearest(
    tmp_path, monkeypatch, capsys
):
    from majordomo import cli

    _saved(tmp_path, monkeypatch, "20260901-120000")

    with pytest.raises(SystemExit):
        cli.main(["chat", "--forget", "19990101"])

    assert "no saved conversation" in capsys.readouterr().err
    assert len(list(tmp_path.glob("*.jsonl"))) == 1


# ---------------------------------------------------------------------------
# `mj chat --forget` with no id
#
# It was the one asymmetry left with `--resume`: bare `--resume` opens the
# picker, bare `--forget` was an argparse error, so deleting an older
# conversation meant `--list`, reading an id off the screen, and a second
# command. The tests patch `stdin_is_interactive` rather than driving a
# console, because `test_asr_and_keys.py` records that `--resume` with no id
# shipped broken for exactly the reason that guard hides it.
# ---------------------------------------------------------------------------


def test_bare_forget_offers_the_list_and_then_asks(monkeypatch, capsys, tmp_path):
    paths = _saved(tmp_path, monkeypatch, "20260101-000000", "20260202-000000")
    from majordomo import chat as chat_mod

    monkeypatch.setattr(cli, "stdin_is_interactive", lambda: True)
    monkeypatch.setattr(
        chat_mod, "pick_conversation", lambda *_a, **_k: paths[0]
    )
    monkeypatch.setattr("builtins.input", lambda _q: "y")

    cli.main(["chat", "--forget"])

    assert not paths[0].exists()
    assert paths[1].exists(), "only the one that was chosen"
    assert "Deleted" in capsys.readouterr().out


def test_bare_forget_says_what_the_picker_is_for(monkeypatch, tmp_path):
    """Its other caller is `--resume`, and the two lists are otherwise
    identical. A destructive picker that looks non-destructive is a trap."""
    _saved(tmp_path, monkeypatch, "20260101-000000")
    from majordomo import chat as chat_mod

    asked = {}

    def picker(_write, **kwargs):
        asked["prompt"] = kwargs.get("prompt")
        return None            # nothing chosen, so nothing is deleted here

    monkeypatch.setattr(cli, "stdin_is_interactive", lambda: True)
    monkeypatch.setattr(chat_mod, "pick_conversation", picker)

    cli.main(["chat", "--forget"])

    assert "delete" in (asked["prompt"] or "").lower()


def test_bare_forget_with_nobody_to_ask_deletes_nothing(monkeypatch, capsys, tmp_path):
    """**The one place these two flags must not be symmetric.** Bare `--resume`
    takes the newest silently, because a script wants the newest and must not
    block on a picker. Doing that here would delete a conversation nobody
    named, so the bare form has no non-interactive meaning at all."""
    paths = _saved(tmp_path, monkeypatch, "20260101-000000", "20260202-000000")
    monkeypatch.setattr(cli, "stdin_is_interactive", lambda: False)

    with pytest.raises(SystemExit) as caught:
        cli.main(["chat", "--forget"])

    assert caught.value.code == 1
    assert all(path.exists() for path in paths), "nothing was deleted"
    err = capsys.readouterr().err
    assert "needs an id" in err
    assert "--list" in err


def test_cancelling_the_picker_deletes_nothing(monkeypatch, capsys, tmp_path):
    paths = _saved(tmp_path, monkeypatch, "20260101-000000")
    from majordomo import chat as chat_mod

    monkeypatch.setattr(cli, "stdin_is_interactive", lambda: True)
    monkeypatch.setattr(chat_mod, "pick_conversation", lambda *_a, **_k: None)

    cli.main(["chat", "--forget"])

    assert paths[0].exists()
    assert "nothing deleted" in capsys.readouterr().out


def test_declining_after_the_picker_deletes_nothing(monkeypatch, capsys, tmp_path):
    """Two questions, not one: which, then whether. The REPL's `/forget` states
    it — *"Picking is a choice; deleting is an authorisation."*"""
    paths = _saved(tmp_path, monkeypatch, "20260101-000000")
    from majordomo import chat as chat_mod

    monkeypatch.setattr(cli, "stdin_is_interactive", lambda: True)
    monkeypatch.setattr(chat_mod, "pick_conversation", lambda *_a, **_k: paths[0])
    monkeypatch.setattr("builtins.input", lambda _q: "n")

    cli.main(["chat", "--forget"])

    assert paths[0].exists()
    assert "(kept)" in capsys.readouterr().out


def test_a_picked_conversation_is_still_confirmed(monkeypatch, capsys, tmp_path):
    """Two questions, and the second one names the file.

    The first version of this asserted a `must_ask=True` parameter and **passed
    with that parameter removed**, because the picker path is itself behind
    `stdin_is_interactive` and no state exists where the flag changes the
    answer. So the parameter went and this asserts the behaviour instead: an
    arrow key is not an authorisation, and what is confirmed is named.
    """
    paths = _saved(tmp_path, monkeypatch, "20260101-000000")
    from majordomo import chat as chat_mod

    monkeypatch.setattr(cli, "stdin_is_interactive", lambda: True)
    monkeypatch.setattr(chat_mod, "pick_conversation", lambda *_a, **_k: paths[0])
    asked = []
    monkeypatch.setattr("builtins.input", lambda question: asked.append(question) or "y")

    cli.main(["chat", "--forget"])

    assert len(asked) == 1, "asked once, after the picking"
    assert paths[0].name in asked[0], "and said which one"
    assert not paths[0].exists()


def test_forget_with_an_id_does_not_go_through_the_picker(
    monkeypatch, capsys, tmp_path
):
    """An id is already an answer to "which one", and the bare form's whole job
    is asking that question. Routing a named id through the picker would ask it
    again — and, with two conversations saved, would let an arrow key delete the
    other one."""
    paths = _saved(tmp_path, monkeypatch, "20260101-000000", "20260202-000000")
    from majordomo import chat as chat_mod

    monkeypatch.setattr(cli, "stdin_is_interactive", lambda: False)
    monkeypatch.setattr(
        chat_mod,
        "pick_conversation",
        lambda *_a, **_k: pytest.fail("an id must not reach the picker"),
    )

    cli.main(["chat", "--forget", "20260101"])

    assert not paths[0].exists(), "the one that was named"
    assert paths[1].exists(), "and only that one"


@pytest.mark.parametrize("raised", [EOFError, KeyboardInterrupt, UnicodeEncodeError])
def test_an_interrupt_at_the_delete_confirm_is_a_no(
    tmp_path, monkeypatch, capsys, raised
):
    """Ctrl+C is the most natural way to say "no" at a destructive prompt, and
    it was the one answer this prompt could not take: the `input` here was the
    only bare one in `cli.py`, and `main` has no handler, so it escaped to the
    terminal as a traceback. Nothing was deleted either way — the cost was the
    traceback — and `pick_conversation` one branch above already catches the
    same key and answers.

    All three, because a prompt is encoded with the console's codepage and
    `_ask_to_allow`'s docstring records an em dash raising `UnicodeEncodeError`
    here and escaping past a guard written for `KeyboardInterrupt`.
    """
    from majordomo import cli

    kept, = _saved(tmp_path, monkeypatch, "20260901-120000")
    monkeypatch.setattr(cli, "stdin_is_interactive", lambda: True)

    def interrupt(_prompt):
        if raised is UnicodeEncodeError:
            raise UnicodeEncodeError("utf-8", "x", 0, 1, "console codepage")
        raise raised()

    monkeypatch.setattr("builtins.input", interrupt)

    cli.main(["chat", "--forget", "20260901"])          # nothing escapes

    assert kept.exists(), "an interrupt is not an authorisation"
    assert "(kept)" in capsys.readouterr().out, "and it says so"
