"""Tests for the agent loop and its tools.

Most of these are about the safety model rather than the happy path: what the
agent is *refused*, what it must ask before doing, and what stops it going in
circles. Those are the parts where being wrong is expensive.
"""
from __future__ import annotations

import itertools
import json

import os
import shutil
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

from majordomo import agent, tools
from majordomo import config as config_module
from majordomo.llm import LLMError, Reply, ToolCall

CFG = config_module.build(config_module.DEFAULTS)


def _config_with(**brain):
    """CFG with one brain field changed. `BrainConfig` is frozen."""
    from dataclasses import replace

    return replace(CFG, brain=replace(CFG.brain, **brain))


@pytest.fixture
def project(tmp_path):
    (tmp_path / "app.py").write_text('"""An app."""\nVALUE = 1\n', encoding="utf-8")
    (tmp_path / "notes.md").write_text("# Notes\nsomething\n", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "deep.py").write_text("DEEP = True\n", encoding="utf-8")
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "junk.pyc").write_text("x", encoding="utf-8")
    return tmp_path


_next_id = itertools.count(1)


def call(name, **arguments):
    """One tool call, with an id of its own.

    The id used to be the literal `"c1"` for every call, which was fine while
    nothing read it — and is not fine now that compaction has to keep each
    `role: "tool"` message paired with the assistant message that asked for it.
    Two calls in one turn sharing an id made that pairing untestable, and a
    compactor keyed on id uniqueness would have passed against these fixtures
    and produced a 400 in real use.
    """
    return ToolCall(id=f"c{next(_next_id)}", name=name, arguments=arguments)


def replies(*items):
    """A complete_with_tools that returns each item in turn."""
    return mock.Mock(side_effect=list(items))


def tool_reply(*calls):
    """An assistant turn that asks for tools, shaped the way a provider sends it.

    `raw` used to be the stub `{"role": "assistant"}` — with **no `tool_calls`
    key at all**. Every assistant message the agent appended in a test was
    therefore not a message the API would have accepted, and nothing noticed
    because nothing inspected `messages`.

    That mattered the moment compaction arrived: `raw["tool_calls"]` is how you
    find which tool replies belong to which assistant turn, so the stub made
    the one invariant that produces a hard 400 impossible to assert. Built
    properly here — `function.arguments` is a JSON *string*, as providers send
    it, which is also where a `write_file`'s whole payload lives.
    """
    return Reply(
        text="",
        tool_calls=list(calls),
        raw={
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
                }
                for c in calls
            ],
        },
    )


def final(text):
    return Reply(text=text, tool_calls=[], raw={"role": "assistant", "content": text})


# ---------------------------------------------------------------------------
# Path confinement — the property that matters most
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "escape",
    [
        "../outside.txt",
        "../../../../etc/passwd",
        "sub/../../outside.txt",
        # Absolute on both: a leading slash is root-relative on Windows too, so
        # this leaves the project directory either way.
        "/etc/shadow",
    ],
)
def test_paths_outside_the_project_are_refused(project, escape):
    """Resolution happens before the check because that is the only order that
    works — traversal and symlinks both look ordinary until resolved."""
    with pytest.raises(tools.OutsideProject):
        tools.resolve(project, escape)


@pytest.mark.skipif(os.name != "nt", reason="a drive letter is only absolute on Windows")
def test_a_drive_letter_path_is_refused_on_windows(project):
    """Split out because what this asserts is "an absolute path escapes", and
    the spelling of *absolute* is platform-specific.

    `C:/Windows/...` leaves the project on Windows and is an ordinary relative
    directory called `C:` on Linux, where it stays inside and is correctly
    allowed. Parametrised together, the case claimed to be about confinement and
    was really about path syntax — the kind of thing that only shows up on the
    second platform.
    """
    with pytest.raises(tools.OutsideProject):
        tools.resolve(project, "C:/Windows/System32/config/SAM")


def test_paths_inside_the_project_resolve(project):
    assert tools.resolve(project, "app.py").name == "app.py"
    assert tools.resolve(project, "sub/deep.py").name == "deep.py"
    assert tools.resolve(project, "sub/../app.py").name == "app.py"


def test_every_tool_refuses_an_escaping_path(project):
    assert "ERROR" in tools.read_file(project, path="../secret")
    assert "ERROR" in tools.list_files(project, directory="../")
    assert "ERROR" in tools.grep(project, pattern="x", directory="../")
    assert "ERROR" in tools.write_file(project, path="../evil.txt", content="x")
    assert "ERROR" in tools.edit_file(project, path="../evil.txt", old="a", new="b")


# ---------------------------------------------------------------------------
# The read tools
# ---------------------------------------------------------------------------


def test_read_file_numbers_lines(project):
    out = tools.read_file(project, path="app.py")
    assert "1  " in out and "An app." in out


# ---------------------------------------------------------------------------
# Reading part of a file, and why the parameter had to exist
#
# On 2026-10-12 two agent runs looped. `read_file` declared only `path`, while
# the truncation notice said "Narrow the request — a line range, a tighter
# pattern — to see more". The model obeyed, sent `line_range=[220, 280]`, the
# argument fell into `**_ignored`, the whole file came back truncated
# identically, and the model widened the range thirteen times until the turn
# cap. The tool instructed the loop and then hid the evidence.
# ---------------------------------------------------------------------------


@pytest.fixture
def numbered(tmp_path):
    """A 40-line file, so a window is distinguishable from the whole thing."""
    (tmp_path / "f.ts").write_text(
        "\n".join(f"line {n}" for n in range(1, 41)), encoding="utf-8"
    )
    return tmp_path


def test_a_window_is_read_and_numbered_from_its_real_position(numbered):
    """Never renumbered from 1. `edit_file` matches on exact text, so a model
    reasoning about "line 3" of a window would mean a different line to
    everyone else."""
    out = tools.read_file(numbered, path="f.ts", from_line=20, to_line=24)

    assert "   20  line 20" in out
    assert "   24  line 24" in out
    assert "line 19" not in out and "line 25" not in out
    assert "(lines 20-24 of 40)" in out


def test_the_shape_the_model_actually_sends_is_accepted(numbered):
    """`line_range=[220, 280]` is what it sent thirteen times. Coerced for the
    reason `_argv` strips a leading "git" — a model will send it about half the
    time, and a two-element list of numbers has exactly one reading."""
    aliased = tools.read_file(numbered, path="f.ts", line_range=[20, 24])
    declared = tools.read_file(numbered, path="f.ts", from_line=20, to_line=24)

    assert aliased == declared


def test_the_alias_is_not_reported_as_ignored():
    """It is honoured, so correcting it would be a correction of something that
    worked — which is how a useful note becomes noise the model skips."""
    assert tools.unknown_arguments("read_file", {"path": "x", "line_range": [1, 2]}) == []


def test_a_window_past_the_end_says_so(numbered):
    """The loop in one assertion. Widening a range used to return the same
    bytes with nothing saying why."""
    out = tools.read_file(numbered, path="f.ts", from_line=200, to_line=300)

    assert "the file ends at 40" in out


def test_an_open_ended_window_runs_to_the_end(numbered):
    out = tools.read_file(numbered, path="f.ts", from_line=38)

    assert "   40  line 40" in out
    assert "line 37" not in out


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        ({"from_line": "abc"}, "must be a line number"),
        ({"from_line": 0}, "starts at 1"),
        ({"from_line": 10, "to_line": 5}, "is before"),
        ({"line_range": [1]}, "two numbers"),
        ({"line_range": "20-24"}, "two numbers"),
    ],
)
def test_a_bad_window_is_an_error_the_model_can_read(numbered, kwargs, expected):
    """A string, never an exception — `tools.py`'s stated contract. And it names
    the parameter, as `write_file` and `_argv` do."""
    out = tools.read_file(numbered, path="f.ts", **kwargs)

    assert out.startswith("ERROR")
    assert expected in out


def test_a_numeric_string_is_accepted(numbered):
    """A model sends "20" as often as 20, and that has one reading."""
    assert tools.read_file(numbered, path="f.ts", from_line="20", to_line="21") == (
        tools.read_file(numbered, path="f.ts", from_line=20, to_line=21)
    )


def test_no_window_still_reads_the_whole_file(numbered):
    out = tools.read_file(numbered, path="f.ts")

    assert "    1  line 1" in out and "   40  line 40" in out
    assert "(lines" not in out            # no slice note when nothing was sliced


def test_a_document_says_it_has_no_lines_to_range_over(tmp_path):
    """Extracted text is prose with no numbering, so honouring the window is
    impossible — and quietly ignoring it hands back something that looks like
    the slice that was asked for."""
    from unittest import mock as _mock

    (tmp_path / "paper.pdf").write_bytes(b"%PDF-1.4 fake")
    with _mock.patch("majordomo.documents.can_extract", return_value=True):
        out = tools.read_file(tmp_path, path="paper.pdf", from_line=5, to_line=9)

    assert "no line numbers to range over" in out


def test_read_file_reports_a_miss_rather_than_raising(project):
    assert "ERROR: no file" in tools.read_file(project, path="nope.py")


def test_list_files_is_relative_and_skips_noise(project):
    out = tools.list_files(project, directory=".")
    assert "app.py" in out and "sub/deep.py" in out
    assert "__pycache__" not in out          # never worth the model's context


def test_list_files_honours_a_pattern(project):
    out = tools.list_files(project, directory=".", pattern="*.md")
    assert "notes.md" in out and "app.py" not in out


def test_grep_reports_file_and_line(project):
    out = tools.grep(project, pattern="VALUE")
    assert "app.py:2:" in out


def test_grep_reports_a_bad_regex_rather_than_raising(project):
    assert "ERROR: bad regular expression" in tools.grep(project, pattern="[unclosed")


def test_a_long_result_is_truncated_and_says_so(project):
    (project / "big.txt").write_text("x" * 40_000, encoding="utf-8")
    out = tools.read_file(project, path="big.txt")
    assert len(out) < 40_000
    assert "truncated" in out


# ---------------------------------------------------------------------------
# The write tools
# ---------------------------------------------------------------------------


def test_write_file_creates_and_reports(project):
    result = tools.write_file(project, path="new.txt", content="hello")
    assert "Created" in result
    assert (project / "new.txt").read_text(encoding="utf-8") == "hello"


def test_edit_file_replaces_exactly_once(project):
    assert "Edited" in tools.edit_file(project, path="app.py", old="VALUE = 1", new="VALUE = 2")
    assert "VALUE = 2" in (project / "app.py").read_text(encoding="utf-8")


def test_an_ambiguous_edit_is_refused(project):
    """Replacing the first of several is how an edit silently lands on the
    wrong line."""
    (project / "twice.py").write_text("x = 1\nx = 1\n", encoding="utf-8")
    result = tools.edit_file(project, path="twice.py", old="x = 1", new="x = 2")

    assert "appears 2 times" in result
    assert (project / "twice.py").read_text(encoding="utf-8") == "x = 1\nx = 1\n"


def test_an_edit_that_matches_nothing_is_refused(project):
    assert "does not appear" in tools.edit_file(
        project, path="app.py", old="NOT THERE", new="x"
    )


def test_run_command_returns_output_and_exit_code(project):
    out = tools.run_command(project, command=f'"{sys.executable}" -c "print(chr(104)+chr(105))"' )
    assert "exit code 0" in out and "hi" in out


def test_a_failing_command_reports_rather_than_raising(project):
    out = tools.run_command(project, command=f'"{sys.executable}" -c "import sys; sys.exit(3)"' )
    assert "exit code 3" in out


# ---------------------------------------------------------------------------
# The command timeout, and the fix it used to invite
#
# "command exceeded 120s and was stopped" is true and unactionable: the only
# inference available is to bound the runtime, and on cmd.exe `timeout` is a
# sleep with different syntax. Measured — `timeout 60 npm install`, "Invalid
# syntax", `timeout 60s`, step cap. The fourth instance in this module of a
# message implying a remedy the system cannot honour; see `_truncate`, where
# `line_range` was widened thirteen times.
# ---------------------------------------------------------------------------


def _slow(seconds: float) -> str:
    return f'"{sys.executable}" -c "import time; time.sleep({seconds})"'


def test_a_timed_out_command_says_whose_limit_it_was(project):
    """The whole point: not that it was stopped, but that the shell did not do
    it and no wrapper can undo it."""
    runner = tools.command_runner(1)
    out = runner(project, command=_slow(30))

    assert "majordomo" in out
    assert "not by the shell" in out
    assert "`timeout` wrapper cannot change this" in out


def test_the_timeout_actually_stops_the_command(project):
    """The bug under the bug, and the reason the message was the smaller half.

    `subprocess.run(shell=True, capture_output=True, timeout=N)` kills the shell
    and then drains the pipes — which the *grandchild* still holds, so it blocks
    until the command finishes anyway. Measured: a 20s sleep against a 2s limit
    raised TimeoutExpired after 20.2s, while the same call without capture took
    2.0s. So the limit never bounded anything that spawns a process, which
    through `shell=True` is everything: the agent sat through all of
    `npm install` and was then told it had exceeded 120 seconds.
    """
    import time

    start = time.monotonic()
    out = tools.command_runner(1)(project, command=_slow(30))
    elapsed = time.monotonic() - start

    assert "exceeded 1s" in out
    # Generously bounded — the point is "promptly", not a benchmark. Before the
    # tree kill this took the full 30 seconds.
    assert elapsed < 15, f"took {elapsed:.1f}s, so the command was not stopped"


def test_the_timeout_comes_from_the_config(project):
    """`npm install` on a cold cache passes two minutes, so this had to stop
    being a constant."""
    out = tools.command_runner(1)(project, command=_slow(30))
    assert "exceeded 1s" in out

    # Two values, so the number in the message is the configured one rather than
    # a constant that happens to match. Deliberately both small: what is being
    # checked is which number was used, not how long waiting feels.
    out = tools.command_runner(2)(project, command=_slow(30))
    assert "exceeded 2s" in out


def test_the_agent_runs_commands_with_the_configured_timeout(project):
    """Resolved in `agent.run` and handed down, the way `agent_shell` is."""
    seen = []

    def spy(limit):
        seen.append(limit)
        return lambda *_a, **_k: "exit code 0"

    with mock.patch.object(tools, "command_runner", spy):
        with mock.patch(
            "majordomo.llm.complete_with_tools",
            replies(tool_reply(call("run_command", command="echo hi")), final("ok")),
        ):
            agent.run(
                "run it",
                _config_with(agent_command_timeout=321),
                root=project,
                write=lambda *_: None,
                confirm=agent.always_allow,
            )

    assert seen == [321]


def test_the_model_cannot_set_its_own_timeout(project):
    """Handlers are called `handler(project, **call.arguments)` and those
    arguments are the model's — so the limit is captured in a closure rather
    than being a parameter it could pass."""
    runner = tools.command_runner(1)
    out = runner(project, command=_slow(30), timeout=600)

    assert "exceeded 1s" in out


def test_an_interactive_command_cannot_reach_the_users_keyboard(project):
    """Without `stdin=DEVNULL` the child inherits ours, which in `mj chat` is
    the keyboard: an installer's "Ok to proceed?" would eat what the user was
    typing, or block until the kill. Closed, it fails at once."""
    out = tools.run_command(
        project,
        command=f'"{sys.executable}" -c "input()"',
    )

    # It ends, rather than waiting for input that will never come.
    assert "exceeded" not in out
    assert "exit code 0" not in out


# ---------------------------------------------------------------------------
# Path canonicalisation
#
# A real gate line read:
#   write C:\Users\nvps7\escalation-timer\src/lib/escalation.ts (3437 chars)
# which majordomo did not build — `describe_call` prints the argument verbatim
# and `write_file` echoes it back. The model had glued the absolute root it was
# told onto a relative path in its own style. `list_files` and `grep` already
# promise "relative to the project, forward slashes"; the write tools echoed
# whatever they got.
# ---------------------------------------------------------------------------


def test_an_absolute_path_inside_the_project_becomes_relative(project):
    absolute = str(project / "sub") + "/deep.py"

    canonical = tools.canonical_paths(project, {"path": absolute})

    assert canonical["path"] == "sub/deep.py"


def test_the_mixed_separators_from_the_real_transcript_are_normalised(project):
    """The actual string, which is why this reads oddly: a Windows root glued to
    a POSIX-style tail."""
    canonical = tools.canonical_paths(
        project, {"path": f"{project}\\sub/deep.py"}
    )

    assert canonical["path"] == "sub/deep.py"
    assert "\\" not in canonical["path"]


def test_a_relative_path_is_left_exactly_alone(project):
    """Already the form we want — and leaving it untouched is what preserves
    `_relative`'s refusal to rename a symlink to its target."""
    for given in ("sub/deep.py", "app.py", "./app.py", "sub\\deep.py"):
        assert tools.canonical_paths(project, {"path": given})["path"] == given


def test_a_path_outside_the_project_keeps_its_raw_spelling(project):
    """So `resolve` can refuse it quoting what was actually asked for — the one
    message where the literal string is the content."""
    outside = str(Path(project).parent / "evil.txt")

    assert tools.canonical_paths(project, {"path": outside})["path"] == outside


def test_the_directory_argument_is_canonicalised_too(project):
    """list_files and grep take `directory`, not `path`."""
    canonical = tools.canonical_paths(project, {"directory": str(project / "sub")})

    assert canonical["directory"] == "sub"


def test_canonicalising_leaves_every_other_argument_untouched(project):
    arguments = {"path": str(project / "app.py"), "content": "x", "old": "a\\b"}

    canonical = tools.canonical_paths(project, arguments)

    assert canonical["content"] == "x"
    assert canonical["old"] == "a\\b"
    # And the original is not mutated.
    assert arguments["path"].endswith("app.py") and "/" not in arguments["path"][-8:]


def test_the_gate_line_and_the_receipt_agree_on_one_spelling(project):
    """The property the whole change is for: what you approve, what comes back,
    and what is stored all say the same thing."""
    seen = {}

    def confirm(name, arguments):
        seen["described"] = tools.describe_call(name, arguments)
        return True

    with mock.patch(
        "majordomo.llm.complete_with_tools",
        replies(
            tool_reply(
                call(
                    "write_file",
                    path=f"{project}\\sub/new.ts",
                    content="export const x = 1;\n",
                )
            ),
            final("done"),
        ),
    ):
        outcome = agent.run(
            "write it", CFG, root=project, write=lambda *_: None, confirm=confirm
        )

    assert "sub/new.ts" in seen["described"]
    assert str(project) not in seen["described"]
    assert "sub/new.ts" in outcome.steps[0].result
    assert outcome.steps[0].arguments["path"] == "sub/new.ts"
    assert (Path(project) / "sub" / "new.ts").is_file()


def test_the_read_tools_are_announced_readably(project):
    """They had no `describe_call` branch, so they fell through to the generic
    repr — which made `read_file(path='…')` the most frequent path-bearing line
    in the product."""
    assert tools.describe_call("read_file", {"path": "app.py"}) == "read app.py"
    assert "sub" in tools.describe_call("list_files", {"directory": "sub"})
    assert "VALUE" in tools.describe_call("grep", {"pattern": "VALUE"})


def test_the_descriptions_say_what_the_tools_already_do():
    """Phrase assertions, the convention `TOOLS["github"].description` already
    uses. Each of these sentences exists because its absence cost approvals: the
    model ran `mkdir` before a write that creates directories, and `ls -la` and
    `dir` through the gate when list_files is free.
    """
    write = tools.TOOLS["write_file"].description
    assert "parent directories are created" in write.lower()

    run = tools.TOOLS["run_command"].description
    assert "do not cd" in run.lower()
    assert "list_files" in run and "read_file" in run
    assert "cannot answer prompts" in run.lower()
    assert "until stopped" in run.lower()


def test_a_second_identical_failure_says_so():
    """`stopped_because` has always said a run "may be going in circles" and
    nothing checked. Three measured instances, each one message at a time."""
    first = agent.Step("run_command", {"command": "timeout 60 npm i"}, "ERROR: nope")
    second = agent.Step("run_command", {"command": "timeout 60 npm i"}, "ERROR: nope")

    agent._note_if_repeated(second, [first])

    assert agent.REPEATED_CALL in second.result
    assert agent.REPEATED_CALL not in first.result


def test_a_different_failure_is_not_called_a_repeat():
    """A different error from the same tool is progress, and a retry after
    reading something new is working rather than looping."""
    first = agent.Step("run_command", {"command": "a"}, "ERROR: one")
    changed_result = agent.Step("run_command", {"command": "a"}, "ERROR: two")
    changed_args = agent.Step("run_command", {"command": "b"}, "ERROR: one")
    succeeded = agent.Step("run_command", {"command": "a"}, "exit code 0")

    for step in (changed_result, changed_args, succeeded):
        agent._note_if_repeated(step, [first])
        assert agent.REPEATED_CALL not in step.result

    # And the first step of a run has nothing to repeat.
    alone = agent.Step("run_command", {"command": "a"}, "ERROR: one")
    agent._note_if_repeated(alone, [])
    assert agent.REPEATED_CALL not in alone.result


# ---------------------------------------------------------------------------
# The confirmation gate
# ---------------------------------------------------------------------------


def test_reads_are_not_gated(project):
    asked = []

    def confirm(name, args):
        asked.append(name)
        return True

    with mock.patch(
        "majordomo.llm.complete_with_tools",
        replies(tool_reply(call("read_file", path="app.py")), final("done")),
    ):
        agent.run("look", CFG, root=project, confirm=confirm, write=lambda *_: None)

    assert asked == []          # nothing to approve for a read


@pytest.mark.parametrize(
    "name,arguments",
    [
        ("write_file", {"path": "new.txt", "content": "x"}),
        ("edit_file", {"path": "app.py", "old": "VALUE = 1", "new": "VALUE = 2"}),
        ("run_command", {"command": "echo hi"}),
    ],
)
def test_anything_that_changes_the_world_is_gated(project, name, arguments):
    asked = []

    with mock.patch(
        "majordomo.llm.complete_with_tools",
        replies(tool_reply(call(name, **arguments)), final("done")),
    ):
        agent.run(
            "change it",
            CFG,
            root=project,
            confirm=lambda n, a: asked.append(n) or True,
            write=lambda *_: None,
        )

    assert asked == [name]


def test_a_declined_write_does_not_happen(project):
    with mock.patch(
        "majordomo.llm.complete_with_tools",
        replies(
            tool_reply(call("write_file", path="new.txt", content="x")),
            final("understood"),
        ),
    ):
        outcome = agent.run(
            "write it",
            CFG,
            root=project,
            confirm=lambda n, a: False,
            write=lambda *_: None,
        )

    assert not (project / "new.txt").exists()
    assert outcome.steps[0].approved is False
    assert outcome.changed_anything is False


def test_a_decline_returns_a_result_rather_than_aborting(project):
    """The model can then adapt. Aborting would throw away the work so far."""
    with mock.patch(
        "majordomo.llm.complete_with_tools",
        replies(
            tool_reply(call("write_file", path="new.txt", content="x")),
            final("I will not retry that."),
        ),
    ) as called:
        outcome = agent.run(
            "write it", CFG, root=project, confirm=lambda n, a: False, write=lambda *_: None
        )

    assert called.call_count == 2                       # the loop continued
    assert "declined" in outcome.steps[0].result
    assert outcome.answer == "I will not retry that."


# ---------------------------------------------------------------------------
# The loop
# ---------------------------------------------------------------------------


def test_the_loop_runs_tools_then_answers(project):
    with mock.patch(
        "majordomo.llm.complete_with_tools",
        replies(
            tool_reply(call("list_files", directory=".")),
            tool_reply(call("read_file", path="app.py")),
            final("VALUE is 1."),
        ),
    ):
        outcome = agent.run("what is VALUE", CFG, root=project, write=lambda *_: None)

    assert [s.name for s in outcome.steps] == ["list_files", "read_file"]
    assert outcome.answer == "VALUE is 1."
    assert outcome.stopped_because == ""


def test_the_turn_cap_stops_a_model_going_in_circles(project):
    """Not a performance concern — the difference between a wrong answer and an
    unbounded one."""
    forever = mock.Mock(return_value=tool_reply(call("read_file", path="app.py")))

    with mock.patch("majordomo.llm.complete_with_tools", forever):
        outcome = agent.run(
            "loop", CFG, root=project, write=lambda *_: None, max_turns=4
        )

    assert forever.call_count == 4
    assert "4-step limit" in outcome.stopped_because


def test_a_model_failure_keeps_what_was_done(project):
    with mock.patch(
        "majordomo.llm.complete_with_tools",
        replies(tool_reply(call("read_file", path="app.py")), LLMError("503")),
    ):
        outcome = agent.run("read it", CFG, root=project, write=lambda *_: None)

    assert len(outcome.steps) == 1              # the trail survives
    assert "503" in outcome.stopped_because


# ---------------------------------------------------------------------------
# An answer that was never written, and one that was cut off
#
# Seen twice in one real session: nine tool calls, then
# `[no summary — the last thing it got back]` and a dump of babel.config.js.
# The work had happened; the model never wrote it up and nothing said so.
#
# The cause is the reply budget, and reasoning shares it — on a trivial task the
# agent model spent 206 of 347 completion tokens thinking.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# The shell is stated, not inferred from punctuation
#
# Nothing told the model the platform, so it deduced one from the backslashes in
# `Project directory: C:\Users\...`. That worked with one model and had the next
# reach for `tail` — "'tail' is not recognized as an internal or external
# command" — on a Windows box.
# ---------------------------------------------------------------------------


def _seed_of(config, project):
    seen = []

    def capture(messages, *_a, **_kw):
        seen.append(messages)
        return Reply(text="done", tool_calls=[], raw={}, finish_reason="stop")

    with mock.patch("majordomo.llm.complete_with_tools", capture):
        agent.run("fix the parser", config, root=project, write=lambda *_: None)
    return seen[0][1]["content"]


def test_the_seed_names_the_shell(project):
    seed = _seed_of(CFG, project)

    assert f"run_command runs: {tools.shell_name()}" in seed
    assert "fix the parser" in seed          # and the task still arrives


def test_the_stated_shell_is_the_one_that_will_run(project):
    """A stated shell that disagrees with the real one is worse than the
    silence it replaces, so the agent asks the module that runs the command
    rather than deciding for itself."""
    with mock.patch("majordomo.tools.shell_name", return_value="fish"):
        seed = _seed_of(CFG, project)

    assert "run_command runs: fish" in seed


def test_the_config_can_override_what_is_described(project):
    config = _config_with(agent_shell="powershell")

    seed = _seed_of(config, project)

    assert "run_command runs: powershell" in seed


def test_the_shell_is_part_of_the_seed_head_that_survives_a_fold(project):
    """It is in the block `compact` rebuilds, not appended after it — so a long
    task does not forget which shell it is on halfway through."""
    seed = _seed_of(CFG, project)

    assert seed.index("Project directory:") < seed.index("run_command runs:")
    assert seed.index("run_command runs:") < seed.index("fix the parser")


def test_shell_name_matches_what_subprocess_actually_uses():
    """Measured rather than assumed, on whichever platform this runs.

    `shell=True` uses COMSPEC on Windows — cmd.exe, not PowerShell — and
    `/bin/sh` on POSIX, which is not bash.
    """
    import os
    import subprocess

    name = tools.shell_name()
    if os.name == "nt":
        assert name.lower() == "cmd.exe"
        # A cmd builtin works; a PowerShell cmdlet does not.
        assert subprocess.run(
            "ver", shell=True, capture_output=True
        ).returncode == 0
    else:
        assert name == "/bin/sh"


def test_an_empty_answer_says_the_budget_ran_out(project):
    """And does not show the reasoning instead. That text is the model muttering
    to itself — "Let me analyze what this does:" and then trailing off — so
    presenting it as the report would make an unfinished thought look like a
    deliberate answer."""
    cut = Reply(text="", tool_calls=[], raw={}, finish_reason="length")

    with mock.patch("majordomo.llm.complete_with_tools", replies(cut)):
        outcome = agent.run("build it", CFG, root=project, write=lambda *_: None)

    assert outcome.answer == ""
    assert "ran out of reply length" in outcome.stopped_because
    # Says what to do, and says the thing a reader otherwise assumes: the
    # first person to see "budget" asked whether their daily quota was gone.
    assert "nothing is used up" in outcome.stopped_because


def test_an_empty_answer_for_some_other_reason_is_reported_differently(project):
    """`length` is the one finish reason that means "ran out of room". Claiming
    it for a `stop` with empty content would be a confident wrong diagnosis."""
    empty = Reply(text="", tool_calls=[], raw={}, finish_reason="stop")

    with mock.patch("majordomo.llm.complete_with_tools", replies(empty)):
        outcome = agent.run("build it", CFG, root=project, write=lambda *_: None)

    assert outcome.stopped_because.startswith("the model returned an empty answer")


def test_a_partial_answer_is_kept_and_flagged(project):
    """A severed answer is still an answer, so it is not thrown away — but it
    must not read as a finished one."""
    cut = Reply(
        text="Here is what I did: I created src/ml/mod",
        tool_calls=[],
        raw={},
        finish_reason="length",
    )

    with mock.patch("majordomo.llm.complete_with_tools", replies(cut)):
        outcome = agent.run("build it", CFG, root=project, write=lambda *_: None)

    assert outcome.answer.startswith("Here is what I did")
    assert "cut off" in outcome.stopped_because


def test_a_finished_answer_reports_nothing(project):
    """The common case must not grow a complaint."""
    done = Reply(text="All done.", tool_calls=[], raw={}, finish_reason="stop")

    with mock.patch("majordomo.llm.complete_with_tools", replies(done)):
        outcome = agent.run("build it", CFG, root=project, write=lambda *_: None)

    assert outcome.answer == "All done."
    assert outcome.stopped_because == ""


def test_the_dump_of_a_tool_result_is_now_explained(project):
    """What actually went wrong on screen. `agent_report` prefers a salvaged
    tool result over the stop reason, so the babel.config.js listing still
    arrives — but `run_agent` prints the reason beside it, so it reads as "the
    summary is missing" rather than as the agent's considered answer."""
    from majordomo import chat as chat_mod

    cut = Reply(text="", tool_calls=[], raw={}, finish_reason="length")

    with mock.patch(
        "majordomo.llm.complete_with_tools",
        replies(tool_reply(call("read_file", path="app.py")), cut),
    ):
        outcome = agent.run("read it", CFG, root=project, write=lambda *_: None)

    report = chat_mod.agent_report(outcome)
    assert "no summary" in report.text                 # the salvaged result, as before
    assert report.salvaged is True                     # so the screen gets a preview
    assert outcome.stopped_because not in report.text  # so `run_agent` prints it
    assert "ran out of reply length" in outcome.stopped_because


def test_the_stop_reason_is_one_line_and_the_body_goes_beside_it(project):
    """`stopped_because` held two quite different things and every consumer
    formatted both identically: an authored sentence, and an unbounded
    interpolation of a provider failure. One of those consumers writes an
    assistant turn into the saved transcript.

    The headline is read off a field the raising site set — not
    `str(exc).split("\\n")[0]`, which is a second encoding of where the split
    is and silently returns the whole thing the first time a message is
    composed some new way.
    """
    failure = LLMError(
        'HTTP 429: rate limited on a/b\n  the provider said: {"error":{"x":"'
        + "y" * 300,
        429,
        headline="HTTP 429: rate limited on a/b",
    )

    with mock.patch("majordomo.llm.complete_with_tools", replies(failure)):
        outcome = agent.run("read it", CFG, root=project, write=lambda *_: None)

    assert outcome.stopped_because == "the model call failed: HTTP 429: rate limited on a/b"
    assert "\n" not in outcome.stopped_because
    assert "yyyyy" in outcome.stopped_detail        # kept, just not in the headline


def test_a_failure_that_is_already_one_line_gets_no_detail(project):
    """Otherwise the detail is a second copy of the reason, and every surface
    that prints both says the same thing twice."""
    with mock.patch(
        "majordomo.llm.complete_with_tools", replies(LLMError("connection reset"))
    ):
        outcome = agent.run("read it", CFG, root=project, write=lambda *_: None)

    assert "connection reset" in outcome.stopped_because
    assert outcome.stopped_detail == ""


def test_an_unknown_tool_is_reported_to_the_model(project):
    with mock.patch(
        "majordomo.llm.complete_with_tools",
        replies(tool_reply(call("delete_everything", path="/")), final("ok")),
    ):
        outcome = agent.run("do it", CFG, root=project, write=lambda *_: None)

    assert "no tool called" in outcome.steps[0].result
    assert "read_file" in outcome.steps[0].result      # says what does exist


def test_malformed_arguments_are_reported_not_executed(project):
    bad = ToolCall(id="c1", name="write_file", arguments={"__malformed__": "{oops"})

    with mock.patch(
        "majordomo.llm.complete_with_tools", replies(tool_reply(bad), final("ok"))
    ):
        outcome = agent.run("do it", CFG, root=project, write=lambda *_: None)

    assert "not valid JSON" in outcome.steps[0].result


def test_wrong_arguments_for_a_tool_are_reported(project):
    with mock.patch(
        "majordomo.llm.complete_with_tools",
        replies(tool_reply(call("read_file", wrong="x")), final("ok")),
    ):
        outcome = agent.run("do it", CFG, root=project, write=lambda *_: None)

    # read_file tolerates unknown kwargs, so it reports the missing path instead
    assert "ERROR" in outcome.steps[0].result


def test_narration_alongside_tool_calls_is_shown(project):
    """The only window into why it is doing what it does."""
    said = []
    narrated = Reply(
        text="I will look at app.py first.",
        tool_calls=[call("read_file", path="app.py")],
        raw={"role": "assistant"},
    )

    with mock.patch(
        "majordomo.llm.complete_with_tools", replies(narrated, final("done"))
    ):
        agent.run("look", CFG, root=project, write=said.append)

    assert any("look at app.py first" in line for line in said)


def test_changed_anything_tracks_only_approved_changes(project):
    """Reads the gate's recorded decision, not a list of tool names.

    The name list was a second, independent encoding of write-ness and would
    have said "nothing changed" after a `git commit` — so what is asserted here
    is the property, and `gated` is what carries it.
    """
    outcome = agent.Outcome(
        steps=[
            agent.Step("read_file", {}, "ok"),                       # never gated
            agent.Step("write_file", {}, "declined", approved=False, gated=True),
        ]
    )
    assert outcome.changed_anything is False

    outcome.steps.append(agent.Step("edit_file", {}, "Edited x", gated=True))
    assert outcome.changed_anything is True


def test_changed_anything_reads_the_gate_not_the_tool_name(project):
    """An approved ungated call is not a change, whatever it is called.

    The complement of the above: `approved` defaults True for calls nobody was
    asked about, so it cannot stand in for `gated`.
    """
    outcome = agent.Outcome(steps=[agent.Step("write_file", {}, "ok")])
    assert outcome.changed_anything is False   # gated defaults False


def test_an_approved_gated_call_counts_even_when_it_failed(project):
    """The property is "something authorised to change the world ran", not
    "the world changed" — a commit with nothing staged still counts."""
    outcome = agent.Outcome(
        steps=[agent.Step("run_command", {}, "exit code 1", gated=True)]
    )
    assert outcome.changed_anything is True


def test_the_loop_records_what_the_gate_decided(project):
    """End to end, rather than hand-built Steps: the flag must come from the
    real gate, or `changed_anything` is asserting about a field nobody sets."""
    with mock.patch(
        "majordomo.llm.complete_with_tools",
        replies(
            tool_reply(call("read_file", path="app.py")),
            tool_reply(call("write_file", path="new.txt", content="x")),
            final("done"),
        ),
    ):
        outcome = agent.run(
            "do it", CFG, root=project, confirm=agent.always_allow, write=lambda *_: None
        )

    assert [step.gated for step in outcome.steps] == [False, True]
    assert outcome.changed_anything is True


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------


def test_every_tool_has_a_handler():
    assert set(tools.TOOLS) == set(tools.HANDLERS)


def test_every_declared_parameter_is_one_the_handler_accepts():
    """The cross-check that did not exist, and whose absence is why a schema
    could diverge from its handler unnoticed.

    `**_ignored` means a handler never complains about an argument it was
    declared to take and does not use, so this is the only thing that can
    notice. Checked against the signature rather than by calling, because
    calling would need plausible values for nine tools.
    """
    import inspect

    for name, tool in tools.TOOLS.items():
        accepts = set(inspect.signature(tools.HANDLERS[name]).parameters)
        for parameter in tools.declared(name):
            assert parameter in accepts, f"{name} declares {parameter!r} and cannot take it"


def test_an_argument_the_tool_does_not_take_is_named(project):
    """The fix for the *class* of loop rather than for one parameter.

    An unknown argument used to vanish into `**_ignored`, so the call looked
    like it had worked. The model sent `line_range`, got the whole file, decided
    its range was too narrow, and widened it thirteen times.
    """
    with mock.patch(
        "majordomo.llm.complete_with_tools",
        replies(tool_reply(call("read_file", path="app.py", offset=5)), final("ok")),
    ):
        outcome = agent.run("read it", CFG, root=project, write=lambda *_: None)

    result = outcome.steps[0].result
    assert "VALUE = 1" in result                      # the work still happened
    assert "`offset` was ignored" in result           # and the model was told
    assert "read_file takes: path, from_line, to_line" in result


def test_the_names_offered_come_from_the_schema_not_the_signature():
    """The schema is what the model was shown, so an answer about what it
    should have sent has to be about the contract it was given. `read_file`
    accepts `line_range` without declaring it, and must not advertise it."""
    assert tools.declared("read_file") == ["path", "from_line", "to_line"]


def test_a_failed_call_is_not_also_lectured_about_its_arguments(project):
    """An ERROR already says what to fix. Appending a second complaint to it
    buries the first."""
    out = tools.read_file(project, path="nope.py")
    assert out.startswith("ERROR")

    with mock.patch(
        "majordomo.llm.complete_with_tools",
        replies(tool_reply(call("read_file", path="nope.py", offset=5)), final("ok")),
    ):
        outcome = agent.run("read it", CFG, root=project, write=lambda *_: None)

    assert "ignored" not in outcome.steps[0].result


def test_schemas_are_the_shape_the_api_wants():
    for schema in tools.schemas():
        assert schema["type"] == "function"
        function = schema["function"]
        assert function["name"] and function["description"]
        assert function["parameters"]["type"] == "object"


def test_only_world_changing_tools_need_confirmation():
    """A statement about the *predicate*, not a fixed set.

    This used to assert the gated set was exactly
    {write_file, edit_file, run_command}. That was right while gating was a
    per-tool boolean; now some tools are gated by their arguments, so the
    closed-world version would break on every addition while checking nothing
    useful. What matters is unchanged: reads are free, and everything that can
    change the world is either always gated or gated by a predicate.
    """
    free = {name for name, tool in tools.TOOLS.items() if not tool.needs_confirmation}
    assert free == {"read_file", "list_files", "grep"}

    for name, tool in tools.TOOLS.items():
        if name in free:
            # Free means free for every call — no predicate can sneak a gate in.
            assert tool.gate is None, name
            assert tool.requires_approval({}) is False, name
        else:
            # Gated means a human is asked, either always or by the predicate.
            assert tool.needs_confirmation, name


def test_a_tool_with_no_gate_is_always_gated():
    """The three original write tools keep their all-or-nothing behaviour."""
    for name in ("write_file", "edit_file", "run_command"):
        tool = tools.TOOLS[name]
        assert tool.gate is None
        assert tool.requires_approval({}) is True
        assert tool.requires_approval({"anything": "at all"}) is True


def test_a_gate_cannot_ungate_a_tool_that_needs_no_confirmation():
    """`requires_approval` short-circuits on the flag, so a predicate on a read
    tool could never *add* a gate — and, more importantly, a truthy predicate
    could never be mistaken for "always gate". That inversion is why this is a
    method rather than a widened `needs_confirmation` field."""
    free = tools.Tool(
        name="x", description="d", parameters={}, gate=lambda _a: True
    )
    assert free.requires_approval({}) is False


def test_describe_call_shows_what_you_are_approving():
    assert "run: pytest" in tools.describe_call("run_command", {"command": "pytest"})
    assert "app.py" in tools.describe_call(
        "write_file", {"path": "app.py", "content": "x" * 50}
    )


# ---------------------------------------------------------------------------
# The credential denylist
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        ".env",
        ".env.local",
        ".env.production",
        "config/.env",
        ".ssh/id_rsa",
        ".ssh/id_ed25519",
        ".aws/credentials",
        ".gnupg/secring.gpg",
        ".kube/config",
        "certs/server.pem",
        "keys/private.key",
        "app.p12",
        "deploy.pfx",
        ".netrc",
        ".npmrc",
        ".pypirc",
        "secrets.json",
        "service-account.json",
        "secrets.yaml",
        "credentials.toml",
    ],
)
def test_credential_files_are_refused_even_inside_the_project(project, path):
    """Confinement is not enough when the root is a home directory — and a
    project's own .env is exactly as leakable as one in ~."""
    target = project / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("SECRET=hunter2", encoding="utf-8")

    with pytest.raises(tools.Sensitive):
        tools.resolve(project, path)

    result = tools.read_file(project, path=path)
    assert "ERROR" in result and "hunter2" not in result


@pytest.mark.parametrize(
    "path",
    ["app.py", "environment.py", "keyboard.py", "notes.md", "sub/deep.py", "envoy.txt"],
)
def test_ordinary_files_are_not_caught_by_the_denylist(project, path):
    """A denylist that eats environment.py or keyboard.py would be worse than
    none — you would turn it off."""
    target = project / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("x = 1", encoding="utf-8")

    assert tools.resolve(project, path).name == Path(path).name


def test_a_credential_file_cannot_be_written_either(project):
    """Writing .env is how a well-meaning agent overwrites your real keys."""
    assert "ERROR" in tools.write_file(project, path=".env", content="KEY=stolen")
    assert not (project / ".env").exists()


def test_grep_does_not_leak_credentials_line_by_line(project):
    """grep prints matching *lines*, so refusing the directory is not enough."""
    (project / ".env").write_text("OPENROUTER_API_KEY=sk-secret123\n", encoding="utf-8")
    (project / "readme.md").write_text("set OPENROUTER_API_KEY first\n", encoding="utf-8")

    out = tools.grep(project, pattern="OPENROUTER_API_KEY")

    assert "readme.md" in out            # the ordinary mention still found
    assert "sk-secret123" not in out     # the value never printed
    assert ".env" not in out


def test_the_refusal_tells_the_model_what_to_do_instead(project):
    (project / ".env").write_text("KEY=x", encoding="utf-8")
    result = tools.read_file(project, path=".env")

    # Otherwise it hunts for another way in — run_command would find one.
    assert "ask the user" in result


def test_sensitive_and_outside_are_both_caught_as_refused():
    assert issubclass(tools.Sensitive, tools.Refused)
    assert issubclass(tools.OutsideProject, tools.Refused)


# ---------------------------------------------------------------------------
# Arguments that are not the type the schema promised
# ---------------------------------------------------------------------------


def test_describing_a_call_never_raises_on_a_list(project):
    """This runs *before* the tool handler gets a chance to refuse, so it has
    to survive anything the model sends."""
    described = tools.describe_call("write_file", {"path": "a.py", "content": ["x", "y"]})
    assert "a.py" in described

    described = tools.describe_call("edit_file", {"path": "a.py", "old": ["x"], "new": "y"})
    assert "a.py" in described


def test_a_list_content_is_refused_with_a_usable_message(project):
    result = tools.write_file(project, path="new.py", content=["line one", "line two"])

    assert "must be a string" in result
    assert "list" in result
    assert not (project / "new.py").exists()


@pytest.mark.parametrize("field", ["old", "new"])
def test_a_list_edit_argument_is_refused(project, field):
    arguments = {"path": "app.py", "old": "VALUE = 1", "new": "VALUE = 2"}
    arguments[field] = ["VALUE = 1"]

    result = tools.edit_file(project, **arguments)

    assert f"`{field}` must be a string" in result
    assert "VALUE = 1" in (project / "app.py").read_text(encoding="utf-8")


def test_a_malformed_argument_does_not_end_the_run(project):
    """The gate runs outside `_run_one`'s try, so an unchecked splitlines()
    took down the whole run and discarded its trail — over a preview."""
    with mock.patch(
        "majordomo.llm.complete_with_tools",
        replies(
            tool_reply(call("write_file", path="a.py", content=["one", "two"])),
            final("I will send it as a string."),
        ),
    ):
        outcome = agent.run(
            "write it",
            CFG,
            root=project,
            confirm=lambda n, a: True,
            write=lambda *_: None,
        )

    assert "must be a string" in outcome.steps[0].result
    assert outcome.answer == "I will send it as a string."


# ---------------------------------------------------------------------------
# Which model the agent uses
# ---------------------------------------------------------------------------


def model_used(config, project):
    with mock.patch(
        "majordomo.llm.complete_with_tools", replies(final("done"))
    ) as called:
        agent.run("task", config, root=project, write=lambda *_: None)
    return called.call_args[0][2]


def test_the_agent_uses_its_own_model(project):
    """Split from chat_model because the roles want different things: chat wants
    a model that talks like a colleague, the agent wants one that writes code
    and calls tools — and the agent's latency compounds over many turns."""
    config = config_module.build(
        {**config_module.DEFAULTS,
         "brain": {"chat_model": "talker", "agent_model": "coder"}}
    )
    assert model_used(config, project) == "coder"


def test_an_unset_agent_model_falls_back_to_chat(project):
    """So an existing config with no agent_model behaves exactly as before."""
    config = config_module.build(
        {**config_module.DEFAULTS,
         "brain": {"chat_model": "talker", "agent_model": ""}}
    )
    assert model_used(config, project) == "talker"


# ---------------------------------------------------------------------------
# Confinement is checked on what a walk yields, not just where it starts
# ---------------------------------------------------------------------------


@pytest.fixture
def with_neighbour(project):
    """A project with a secret sitting beside it, outside the root."""
    (project.parent / "PRIVATE.txt").write_text("SECRET_TOKEN=abc123", encoding="utf-8")
    return project


def test_a_glob_cannot_walk_out_of_the_project(with_neighbour):
    """`resolve` gates the directory argument; the model-supplied glob went
    straight to rglob, which walks upward happily. No symlink required, and
    list_files is ungated so nothing prompted."""
    out = tools.list_files(with_neighbour, directory=".", pattern="../*")

    assert "PRIVATE" not in out


def test_grep_cannot_print_lines_from_outside_the_project(with_neighbour):
    """The worse half: grep prints matching *lines*, so this shipped the file's
    contents to a model provider with no prompt at all."""
    out = tools.grep(with_neighbour, pattern="SECRET_TOKEN", glob="../*")

    assert "abc123" not in out
    assert "PRIVATE" not in out


def test_ordinary_globs_still_work(project):
    assert "sub/deep.py" in tools.list_files(project, directory=".", pattern="**/*.py")
    assert "app.py:2:" in tools.grep(project, pattern="VALUE", glob="*.py")


def test_within_accepts_inside_and_refuses_outside(project):
    assert tools.within(project, project / "app.py")
    assert tools.within(project, project / "sub" / "deep.py")
    assert not tools.within(project, project.parent / "PRIVATE.txt")
    assert not tools.within(project, project.parent)


# ---------------------------------------------------------------------------
# One bad entry out of a million is not a failed walk
# ---------------------------------------------------------------------------
#
# `os.walk` calls `scandir` per directory and hands an OSError from it to
# `onerror`. Patching `scandir` therefore exercises the real walk and the real
# callback, where patching `os.walk` would only test a stand-in. It is also the
# one technique that runs on CI: a junction or a permission-denied directory
# needs elevation on Windows and does not exist on Linux, which is how this
# whole class of defect went unnoticed.


@pytest.fixture
def scandir_failing_on(monkeypatch):
    """Make `scandir` fail for one directory, by name, with a given error.

    The error *class* is load-bearing here, which is why it is a parameter —
    see the two tests below. `os.walk` is the only consumer that needs
    patching: pathlib binds `scandir` onto its accessor at class-definition
    time, so patching `os.scandir` never reached `rglob` at all.
    """

    def arrange(name, error):
        real = os.scandir

        def failing(path, *args, **kwargs):
            if Path(path).name == name:
                raise error
            return real(path, *args, **kwargs)

        monkeypatch.setattr(os, "scandir", failing)

    return arrange


def test_a_vanishing_directory_does_not_kill_the_whole_listing(
    project, scandir_failing_on
):
    """The live bug, and it was `sorted`, not `rglob`.

    `sorted(target.rglob(...))` materialises the generator, so one unreadable
    entry anywhere below the root raised out of the *entire* listing:
    `ERROR: list_files failed: [WinError 3] The system cannot find the path
    specified: …\\npm-cache\\…`. That string is `agent.py`'s defensive
    catch-all, not an answer, and a home directory has a stale cache entry in
    it somewhere.

    Measured: with this error, `sorted(rglob("*"))` raises and `_walk` returns
    the rest of the tree plus a count. A `try` around the loop *body* could not
    have fixed it, because the raise comes from the iterator.
    """
    scandir_failing_on("sub", FileNotFoundError(2, "The system cannot find the path"))

    out = tools.list_files(project, directory=".")

    assert "app.py" in out                      # the rest of the tree survives
    assert "1 entry could not be read" in out   # and the gap is admitted


def test_a_refused_directory_is_no_longer_passed_over_in_silence(
    project, scandir_failing_on
):
    """The other half, and it is the opposite failure.

    `rglob` *swallows* `PermissionError` — pathlib catches it internally — so
    this case never crashed. It did something quieter and arguably worse:
    returned a listing that was missing a subtree, with nothing anywhere saying
    so. The model then reasons about a project it has been shown an incomplete
    picture of.

    `os.walk`'s default `onerror` reproduces exactly that behaviour, which is
    why a counting callback is passed rather than left at the default.
    """
    scandir_failing_on("sub", PermissionError(13, "Access is denied"))

    out = tools.list_files(project, directory=".")

    assert "deep.py" not in out              # it genuinely cannot be read
    assert "1 entry could not be read" in out    # but that is now stated


def test_grep_also_survives_an_unreadable_directory(project, scandir_failing_on):
    """The sibling. `list_files` and `grep` had already drifted once — only one
    of them guarded `is_dir` — so a walk fix applied to one is the next defect.
    """
    scandir_failing_on("sub", FileNotFoundError(2, "The system cannot find the path"))

    out = tools.grep(project, pattern="VALUE")

    assert "app.py:2:" in out
    assert "1 entry could not be read" in out


@pytest.fixture
def watched_scandir(monkeypatch):
    """Record every directory the walk actually opens."""
    visited: list[str] = []
    real = os.scandir

    def watching(path, *args, **kwargs):
        visited.append(str(path))
        return real(path, *args, **kwargs)

    monkeypatch.setattr(os, "scandir", watching)
    return visited


def test_the_noise_directories_are_never_descended_into(project, watched_scandir):
    """`_NOISE` said "never worth walking" and nothing acted on it: the filter
    ran on paths `rglob` had *already* yielded, so the walk crossed
    `node_modules` in full and only then discarded it. That is how a listing
    reached an npm cache at all.

    Asserted on the directories opened, not on the output — the old code
    produced the same output while doing all the work.
    """
    noise = project / "node_modules" / "left-pad"
    noise.mkdir(parents=True)
    (noise / "index.js").write_text("module.exports = 1\n", encoding="utf-8")

    out = tools.list_files(project, directory=".")

    assert "index.js" not in out
    assert not any("left-pad" in opened for opened in watched_scandir)
    assert any("sub" in opened for opened in watched_scandir)   # the real one still is


def test_grep_prunes_the_same_directories(project, watched_scandir):
    noise = project / "node_modules" / "left-pad"
    noise.mkdir(parents=True)
    (noise / "index.js").write_text("VALUE = 1\n", encoding="utf-8")

    out = tools.grep(project, pattern="VALUE")

    assert "app.py:2:" in out
    assert "index.js" not in out
    assert not any("left-pad" in opened for opened in watched_scandir)


def test_a_walk_stops_at_the_ceiling_and_says_so(project, monkeypatch):
    """Surviving a bad entry is not enough on its own. A home directory holds
    1.1 million files and took 124 seconds to cross even pruned — a dead agent
    turn rather than an answer. This is a limit on the *walk*; `_truncate` is a
    limit on the *output*, and either can bite without the other.
    """
    monkeypatch.setattr(tools, "MAX_WALK_FILES", 3)
    for n in range(10):
        (project / f"f{n}.txt").write_text("x", encoding="utf-8")

    out = tools.list_files(project, directory=".")

    assert "stopped after looking at" in out


def test_the_notice_survives_a_truncated_listing(project, monkeypatch):
    """Appended after `_truncate`, so the part of the answer that explains the
    answer cannot be the part that gets cut."""
    monkeypatch.setattr(tools, "MAX_RESULT_CHARS", 80)
    monkeypatch.setattr(tools, "MAX_WALK_FILES", 3)
    for n in range(20):
        (project / f"a_rather_long_file_name_{n}.txt").write_text("x", encoding="utf-8")

    out = tools.list_files(project, directory=".")

    assert "stopped after looking at" in out


def test_grep_refuses_a_file_as_the_directory(project):
    """The asymmetry itself: `list_files` has had this guard all along. Without
    it, grep walked nothing and reported "(no matches)", which reads as "your
    pattern is wrong" rather than "that is not a directory".
    """
    assert "ERROR: no directory" in tools.grep(
        project, pattern="VALUE", directory="app.py"
    )


def test_a_symlink_is_listed_under_the_name_that_was_asked_for(project):
    """`relative_to` ran on the unresolved path while `within` resolved, so the
    two disagreed. Resolving both — the obvious repair — reports a link under
    its *target's* name, which is not the name the model can then read.
    """
    link = project / "alias.py"
    try:
        link.symlink_to(project / "app.py")
    except (OSError, NotImplementedError):
        pytest.skip("creating a symlink needs privilege on this platform")

    out = tools.list_files(project, directory=".", pattern="alias.py")

    assert "alias.py" in out
    assert "app.py" not in out


def test_a_symlink_out_of_the_project_is_still_refused(with_neighbour):
    """The route `os.walk` does *not* close. Directory links it declines to
    follow; a file link is just an entry, so `within` is what catches this and
    it has to run on every path a walk yields.
    """
    link = with_neighbour / "innocuous.txt"
    try:
        link.symlink_to(with_neighbour.parent / "PRIVATE.txt")
    except (OSError, NotImplementedError):
        pytest.skip("creating a symlink needs privilege on this platform")

    assert "innocuous" not in tools.list_files(with_neighbour, directory=".")
    assert "abc123" not in tools.grep(with_neighbour, pattern="SECRET_TOKEN")


def test_a_home_directory_root_is_the_configuration_this_runs_in(tmp_path):
    """Every other confinement test parametrises the root as a project fixture.
    The default root is the cwd of the `mj` process, which is a home directory
    often enough that `is_sensitive` exists for it — so the combination of a
    huge tree, a credential in it, and an ungated tool needs its own case.
    """
    (tmp_path / ".env").write_text("OPENROUTER_API_KEY=sk-real\n", encoding="utf-8")
    (tmp_path / ".ssh").mkdir()
    (tmp_path / ".ssh" / "id_rsa").write_text("PRIVATE KEY\n", encoding="utf-8")
    (tmp_path / "soundscape").mkdir()
    (tmp_path / "soundscape" / "engine.py").write_text("RATE = 48000\n", encoding="utf-8")

    listed = tools.list_files(tmp_path, directory=".")
    searched = tools.grep(tmp_path, pattern=".")

    assert "soundscape/engine.py" in listed
    assert ".env" not in listed and "id_rsa" not in listed
    assert "sk-real" not in searched and "PRIVATE KEY" not in searched


# ---------------------------------------------------------------------------
# Approved actions are announced
# ---------------------------------------------------------------------------


def announced(project, name, arguments):
    said = []
    with mock.patch(
        "majordomo.llm.complete_with_tools",
        replies(tool_reply(call(name, **arguments)), final("done")),
    ):
        agent.run("go", CFG, root=project, confirm=agent.always_allow, write=said.append)
    return "\n".join(said)


def test_an_approved_write_is_announced(project):
    """The announcement sat in the `else` of the confirmation branch, so reads
    were announced and writes were not — under --yes the agent rewrote files in
    complete silence, the inverse of the intent."""
    assert "new.txt" in announced(project, "write_file", {"path": "new.txt", "content": "x"})


def test_an_approved_command_is_announced(project):
    assert "echo hi" in announced(project, "run_command", {"command": "echo hi"})


def test_an_approved_edit_is_announced(project):
    out = announced(
        project, "edit_file", {"path": "app.py", "old": "VALUE = 1", "new": "VALUE = 2"}
    )
    assert "app.py" in out


def test_reads_are_still_announced(project):
    assert "app.py" in announced(project, "read_file", {"path": "app.py"})


def test_a_declined_action_is_not_announced_as_if_it_ran(project):
    said = []
    with mock.patch(
        "majordomo.llm.complete_with_tools",
        replies(tool_reply(call("write_file", path="new.txt", content="x")), final("ok")),
    ):
        agent.run("go", CFG, root=project, confirm=lambda n, a: False, write=said.append)

    assert not any("new.txt" in line for line in said)


def test_a_list_command_is_refused_like_its_siblings(project):
    result = tools.run_command(project, command=["echo", "hi"])
    assert "must be a string" in result


# ---------------------------------------------------------------------------
# Work already done is not thrown away to report a failure
# ---------------------------------------------------------------------------


def test_the_last_result_survives_a_failed_model_call(project):
    """The exact shape of a real failure: the agent runs a command, gets its
    output, and then loses its next model call. The output is right there."""
    with mock.patch(
        "majordomo.llm.complete_with_tools",
        replies(
            tool_reply(call("run_command", command=f'"{sys.executable}" -c "print(42)"' )),
            LLMError("provider rate-limited"),
        ),
    ):
        outcome = agent.run(
            "count them", CFG, root=project,
            confirm=agent.always_allow, write=lambda *_: None,
        )

    assert outcome.answer == ""                       # it never got to summarise
    assert "42" in agent.last_result(outcome)         # but the answer exists


def test_an_error_result_is_not_offered_as_an_answer(project):
    """A refusal is not a finding."""
    with mock.patch(
        "majordomo.llm.complete_with_tools",
        replies(tool_reply(call("read_file", path="nope.py")), LLMError("down")),
    ):
        outcome = agent.run("read it", CFG, root=project, write=lambda *_: None)

    assert agent.last_result(outcome) == ""


def test_a_declined_step_is_not_offered_as_an_answer(project):
    with mock.patch(
        "majordomo.llm.complete_with_tools",
        replies(
            tool_reply(call("write_file", path="x.txt", content="x")),
            LLMError("down"),
        ),
    ):
        outcome = agent.run(
            "write it", CFG, root=project,
            confirm=lambda n, a: False, write=lambda *_: None,
        )

    assert agent.last_result(outcome) == ""


def test_the_newest_useful_result_wins(project):
    outcome = agent.Outcome(
        steps=[
            agent.Step("read_file", {}, "older content"),
            agent.Step("run_command", {}, "exit code 0\nstdout:\n412"),
        ]
    )
    assert "412" in agent.last_result(outcome)


def test_nothing_to_salvage_from_an_empty_run():
    assert agent.last_result(agent.Outcome()) == ""


# ---------------------------------------------------------------------------
# was_truncated — the fact, not an inference from length
# ---------------------------------------------------------------------------

def test_was_truncated_is_exact_at_the_boundary():
    """`MAX_RESULT_CHARS <= len(body)` was arithmetic about a side effect, and
    claimed a truncation that never happened for a body of exactly the limit."""
    exact = "x" * tools.MAX_RESULT_CHARS
    assert tools._truncate(exact) == exact
    assert tools.was_truncated(exact) is False

    over = "x" * (tools.MAX_RESULT_CHARS + 1)
    assert tools.was_truncated(tools._truncate(over)) is True

    assert tools.was_truncated("short") is False


def test_a_truncated_read_is_detectable_by_its_caller(tmp_path):
    big = tmp_path / "big.txt"
    big.write_text("y" * (tools.MAX_RESULT_CHARS * 2), encoding="utf-8")

    body = tools.read_file(tmp_path, "big.txt")
    assert tools.was_truncated(body)


# ---------------------------------------------------------------------------
# Decoding process output
#
# Measured rather than reasoned about, because the obvious answer is wrong. For
# one em dash on Windows:
#
#   git            emits e2 80 94   — UTF-8, whatever the console code page
#   a python child emits 97         — cp1252, from its own locale
#
# So forcing UTF-8 breaks native commands and keeping the locale codec mangles
# git. UTF-8 being self-validating is the way out: try the checkable codec
# first, fall back to the permissive one.
# ---------------------------------------------------------------------------

EM_DASH = "—"


def test_utf8_output_decodes_as_utf8():
    assert tools._decode_output(EM_DASH.encode("utf-8")) == EM_DASH


def test_locale_encoded_output_falls_back():
    """cp1252's em dash is a single byte and not valid UTF-8 at all, so the
    strict attempt fails cleanly and the fallback gets it right."""
    import locale

    raw = EM_DASH.encode(locale.getpreferredencoding(False))
    assert tools._decode_output(raw) == EM_DASH


def test_undecodable_output_never_raises():
    """A tool result must always be a string the model can read."""
    assert isinstance(tools._decode_output(b"\xff\xfe\x00broken"), str)


def test_run_command_keeps_a_native_commands_non_ascii(project):
    """This mojibaked before: `text=True` decoded with the locale codec, which
    was right here and wrong for git — and the suite had no case either way."""
    out = tools.run_command(project, f'"{sys.executable}" -c "print(chr(0x2014))"')
    assert EM_DASH in out


@pytest.mark.parametrize("stream", ["stdout", "stderr"])
def test_format_result_accepts_bytes_or_text(stream):
    """`_run` captures text, `run_command` captures bytes; one formatter."""
    for payload in (EM_DASH, EM_DASH.encode("utf-8")):
        done = subprocess.CompletedProcess(
            args=["x"],
            returncode=0,
            **{stream: payload, "stdout" if stream == "stderr" else "stderr": None},
        )
        assert EM_DASH in tools._format_result(done)


# ---------------------------------------------------------------------------
# The git tool
#
# Run against a real repository, because a mock of git tests a mock of git —
# and `run_command`'s tests and scaffold's already shell out, so this is the
# house style rather than a new risk.
# ---------------------------------------------------------------------------


@pytest.fixture
def repo(tmp_path):
    """A real git repository, isolated from the developer's own git config.

    The isolation is not optional. Without it the suite inherits whatever is in
    ~/.gitconfig — aliases, hooks, `init.defaultBranch`, `core.autocrlf` — and,
    worst of all, `commit.gpgsign = true`, which blocks on a passphrase prompt
    and would hang the whole run with no indication why. Same reasoning as
    `isolated_home` in conftest; it was simply missing for git.
    """
    work = tmp_path / "work"
    work.mkdir()
    env = {
        **os.environ,
        "GIT_CONFIG_GLOBAL": str(tmp_path / "gitconfig"),
        "GIT_CONFIG_SYSTEM": str(tmp_path / "gitconfig-system"),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_TERMINAL_PROMPT": "0",
    }

    def run(*argv):
        done = subprocess.run(
            ["git", *argv], cwd=work, env=env, capture_output=True, text=True
        )
        assert done.returncode == 0, done.stderr
        return done

    run("init", "-q")
    run("config", "user.name", "Test")
    run("config", "user.email", "test@example.invalid")
    (work / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
    run("add", "app.py")
    run("commit", "-qm", "Add app — with an em dash")

    # The tool shells out itself, so the env has to be in place for *it* too.
    for key, value in env.items():
        if key.startswith("GIT_"):
            os.environ[key] = value
    yield work
    for key in list(os.environ):
        if key.startswith("GIT_CONFIG") or key == "GIT_TERMINAL_PROMPT":
            del os.environ[key]


# --- classification --------------------------------------------------------


@pytest.mark.parametrize(
    "args,gated",
    [
        (["status"], False),
        (["log", "--oneline"], False),
        (["diff", "--stat"], False),
        (["diff", "--name-only"], False),
        (["branch"], False),
        (["branch", "-a"], False),
        (["remote", "-v"], False),
        (["rev-parse", "HEAD"], False),
        # Content-printing: as revealing as read_file, so it asks.
        (["diff"], True),
        (["show", "HEAD"], True),
        (["log", "-p"], True),
        (["log", "--patch"], True),
        # Writes.
        (["commit", "-m", "x"], True),
        (["add", "."], True),
        (["checkout", "main"], True),
        (["branch", "-D", "old"], True),
        (["tag", "v1"], True),
        (["push"], True),
        # Unknown and malformed default to asking.
        (["bisect", "start"], True),
        (["some-future-subcommand"], True),
        ([], True),
    ],
)
def test_git_gating_is_per_call(args, gated):
    assert tools.TOOLS["git"].requires_approval({"args": args}) is gated


def test_a_read_only_git_call_runs_without_asking(repo):
    """The whole point of the classification: no prompt for a look."""
    asked = []
    with mock.patch(
        "majordomo.llm.complete_with_tools",
        replies(tool_reply(call("git", args=["status", "--short"])), final("clean")),
    ):
        outcome = agent.run(
            "what is the state of the repo?",
            CFG,
            root=repo,
            confirm=lambda n, a: asked.append(n) or True,
            write=lambda *_: None,
        )

    assert asked == []                       # nothing was gated
    assert outcome.changed_anything is False
    assert "exit code 0" in outcome.steps[0].result


def test_a_git_commit_is_gated_and_counts_as_a_change(repo):
    (repo / "new.txt").write_text("x", encoding="utf-8")
    asked = []
    with mock.patch(
        "majordomo.llm.complete_with_tools",
        replies(
            tool_reply(call("git", args=["add", "new.txt"])),
            tool_reply(call("git", args=["commit", "-m", "Add new"])),
            final("committed"),
        ),
    ):
        outcome = agent.run(
            "commit it",
            CFG,
            root=repo,
            confirm=lambda n, a: asked.append(n) or True,
            write=lambda *_: None,
        )

    assert asked == ["git", "git"]
    assert outcome.changed_anything is True


# --- the refusals ----------------------------------------------------------


def test_git_cannot_print_a_credential_file(repo):
    """The hole this tool nearly opened, and the test that matters most.

    `read_file` refuses `.env` outright because a read means the contents reach
    a model provider and a leaked key cannot be un-leaked. `git show HEAD:.env`
    prints the same bytes. A free `git show` would have been a brand-new ungated
    path to exactly what the denylist exists to stop.
    """
    secret = repo / ".env"
    secret.write_text("OPENROUTER_API_KEY=sk-or-realkey\n", encoding="utf-8")
    subprocess.run(["git", "add", "-f", ".env"], cwd=repo, capture_output=True)
    subprocess.run(
        ["git", "commit", "-qm", "oops"], cwd=repo, capture_output=True
    )

    for args in (
        ["show", "HEAD:.env"],
        ["log", "-p", "--", ".env"],
        ["diff", "HEAD~1", "--", ".env"],
        ["cat-file", "-p", "HEAD:.env"],
    ):
        result = tools.git(repo, args=args)
        assert result.startswith("ERROR:"), args
        assert "sk-or-realkey" not in result, args
        assert "credential" in result, args


def test_the_credential_refusal_says_what_to_do_instead(repo):
    result = tools.git(repo, args=["show", "HEAD:.env"])
    assert "ask the user" in result.lower()


@pytest.mark.parametrize(
    "flag",
    ["-C", "--git-dir=/elsewhere/.git", "--work-tree=/elsewhere", "-c", "--exec-path=/x"],
)
def test_git_refuses_options_before_the_subcommand(repo, flag):
    """One rule instead of a list: nothing before the subcommand.

    `-C` and `--git-dir` redirect git out of the project entirely, and `-c` is
    arbitrary config injection — `git -c core.fsmonitor='sh -c …' status` is
    command execution through a subcommand classified as a *read*.
    """
    result = tools.git(repo, args=[flag, "status"])
    assert result.startswith("ERROR:")
    assert "before the subcommand" in result


def test_a_config_injection_cannot_ride_along_on_a_read(repo):
    result = tools.git(repo, args=["-c", "core.fsmonitor=echo pwned", "status"])
    assert result.startswith("ERROR:")


@pytest.mark.parametrize("force", ["--force", "-f", "-qf", "-fu"])
def test_force_pushing_is_refused(repo, force):
    result = tools.git(repo, args=["push", force, "origin", "main"])
    assert result.startswith("ERROR:")
    assert "every time" in result            # finality, or the model retries
    assert "--force-with-lease" in result    # and the alternative


@pytest.mark.parametrize(
    "lease", ["--force-with-lease", "--force-with-lease=main", "--force-if-includes"]
)
def test_the_lease_forms_are_allowed(repo, lease):
    """The safe form. Refusing it would push the model toward plain --force,
    which is the opposite of the intent — and a substring test for '--force'
    would have caught it, which is the over-eager detector pre-loaded."""
    assert not _refused(tools.git(repo, args=["push", lease, "origin", "main"]))
    assert tools.TOOLS["git"].requires_approval({"args": ["push", lease]}) is True


@pytest.mark.parametrize("args", [["clean", "-f"], ["branch", "-f", "x"], ["tag", "-f", "v1"]])
def test_local_f_flags_are_gated_not_refused(repo, args):
    """Scoped to push: -f means something harmless-ish and local elsewhere."""
    assert tools.TOOLS["git"].requires_approval({"args": args}) is True
    assert "refused" not in tools.git(repo, args=args)


def _refused(result: str) -> bool:
    """Our refusal, as opposed to git's own non-zero exit."""
    return result.startswith("ERROR:") and "refused" in result


# --- argument shape, decoding, and the shell ------------------------------


def test_git_argument_shape_errors_name_the_shape(repo):
    result = tools.git(repo, args="log --oneline")
    assert result.startswith("ERROR:")
    assert '["log", "--oneline"]' in result   # shows the shape it wants


def test_git_never_splits_a_string_itself(repo):
    """shlex.split would re-guess the quoting the list exists to remove."""
    assert "exit code" not in tools.git(repo, args="status")


def test_git_strips_a_leading_git(repo):
    """Models send it about half the time; erroring would be pedantry."""
    assert "exit code 0" in tools.git(repo, args=["git", "status", "--short"])


def test_git_coerces_a_number(repo):
    """str(5) has exactly one reading, unlike joining a list of lines."""
    assert "exit code 0" in tools.git(repo, args=["log", "-n", 1, "--oneline"])


def test_git_with_no_arguments_asks_what_to_do(repo):
    result = tools.git(repo, args=[])
    assert result.startswith("ERROR:")
    assert "what should git do" in result


def test_git_output_keeps_its_non_ascii(repo):
    """git emits UTF-8 whatever the console code page. Decoded with the locale
    codec — the old behaviour — this came back as three junk characters."""
    result = tools.git(repo, args=["log", "-1", "--format=%s"])
    assert "—" in result        # the em dash from the fixture's commit
    assert "�" not in result


def test_git_takes_no_shell(repo):
    """argv, not a command line: the chaining never reaches a shell."""
    result = tools.git(repo, args=["log", "&&", "echo", "pwned"])
    assert "pwned" not in result
    assert "exit code 0" not in result     # git itself rejects the pathspec


def test_git_is_announced_with_the_argv_that_will_run(repo):
    """The gate must show the normalised argv, or a stripped "git" and a
    coerced number make the display and the command differ."""
    described = tools.describe_call("git", {"args": ["git", "commit", "-m", "Fix the parser"]})
    assert described == 'run: git commit -m "Fix the parser"'


def test_a_repository_above_the_project_root_is_refused(tmp_path):
    """`cwd=root` is not "the repo is the root" — git walks upward. This is
    reachable because chat.run_agent passes no root at all, so it defaults to
    the mj process's working directory."""
    outer = tmp_path / "outer"
    (outer / "inner").mkdir(parents=True)
    subprocess.run(["git", "init", "-q"], cwd=outer, capture_output=True)

    result = tools.git(outer / "inner", args=["status"])
    assert result.startswith("ERROR:")
    assert "outside the project directory" in result


def test_not_being_a_repository_is_left_to_git(tmp_path):
    """git's own message is clearer than anything we would write, and `git init`
    has a real use here."""
    result = tools.git(tmp_path, args=["status"])
    assert not result.startswith("ERROR:")
    assert "not a git repository" in result.lower()


# ---------------------------------------------------------------------------
# Previewing a call at the gate
#
# These moved here with `_edit_preview` when it left `cli` — a preview is a
# property of the call, not of the terminal, and `cli` kept only the
# indentation. Moved rather than aliased: an alias is the drift this project
# keeps warning about.
# ---------------------------------------------------------------------------


def test_an_append_shows_the_appended_lines():
    """The bug this function exists for: showing the first N lines of each side
    made an append look like a no-op, because both sides start the same."""
    old = "def add(a, b):\n    return a + b\n"
    new = old + "\ndef subtract(a, b):\n    return a - b\n"

    preview = "\n".join(tools._edit_preview(old, new))

    assert "+ def subtract(a, b):" in preview
    assert "unchanged line(s)" in preview          # the shared prefix, summarised
    assert "- def add(a, b):" not in preview       # not re-shown as a removal


def test_a_change_in_the_middle_shows_both_sides():
    old = "a\nb\nc\n"
    new = "a\nB\nc\n"

    preview = tools._edit_preview(old, new)

    assert "- b" in preview and "+ B" in preview
    assert preview[0] == "  1 unchanged line(s)"
    assert preview[-1] == "  1 unchanged line(s)"


def test_a_long_change_says_how_much_was_elided():
    """write_file already said '… N more lines'; edit_file silently truncated."""
    preview = "\n".join(tools._edit_preview("x\n", "\n".join(str(i) for i in range(40))))

    assert "more line(s)" in preview
    shown = [line for line in preview.splitlines() if line.startswith("+ ")]
    assert len(shown) == tools.EDIT_PREVIEW_LINES + 1      # +1 for the elision note


def test_a_whitespace_only_edit_says_so_rather_than_printing_nothing():
    assert "no visible change" in "\n".join(tools._edit_preview("a\nb\n", "a\nb"))


# ---------------------------------------------------------------------------
# The github tool
#
# `gh` is never run for real — the conftest guard makes that impossible, and
# the reason is in its docstring: a test reaching real gh does not spend a quota,
# it writes to a third party under the developer's identity. `_run` is the seam.
# ---------------------------------------------------------------------------


def fake_run(stdout="", returncode=0, stderr="", record=None):
    def run(argv, cwd, timeout):
        if record is not None:
            record.append((list(argv), timeout))
        return subprocess.CompletedProcess(argv, returncode, stdout, stderr)

    return run


@pytest.mark.parametrize(
    "args,gated",
    [
        (["pr", "view", "12"], False),
        (["pr", "view", "12", "--comments"], False),
        (["pr", "list"], False),
        (["pr", "diff", "12"], False),
        (["issue", "view", "7"], False),
        (["issue", "list"], False),
        (["repo", "view"], False),
        # Outward facing: other people see these.
        (["pr", "create", "--title", "x", "--body", "y"], True),
        (["pr", "comment", "12", "-b", "hi"], True),
        (["pr", "merge", "12"], True),
        (["pr", "close", "12"], True),
        (["issue", "create", "--title", "x"], True),
        (["issue", "comment", "7", "-b", "hi"], True),
        # Unknown defaults to asking.
        (["project", "item-add"], True),
        ([], True),
    ],
)
def test_gh_gating_is_per_call(args, gated):
    assert tools.TOOLS["github"].requires_approval({"args": args}) is gated


@pytest.mark.parametrize("noun", ["auth", "secret", "ssh-key", "gpg-key", "config"])
def test_gh_credential_nouns_are_refused(tmp_path, noun, monkeypatch):
    """`auth` would print or change a credential through a model, and the rest
    manage secrets and keys — never something to do by proxy.

    `api` is deliberately *not* here any more: see the gh-api tests below.
    """
    monkeypatch.setattr(tools, "_run", fake_run(stdout="gho_secrettoken"))

    result = tools.github(tmp_path, args=[noun, "token"])
    assert result.startswith("ERROR:")
    assert "every time" in result
    assert "gho_secrettoken" not in result     # never ran, so never printed


def test_a_gh_read_runs_and_returns_the_output(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(tools, "_run", fake_run(stdout="Three comments…", record=seen))

    result = tools.github(tmp_path, args=["pr", "view", "12", "--comments"])

    assert "Three comments" in result
    assert seen[0][0] == ["gh", "pr", "view", "12", "--comments"]
    assert seen[0][1] == tools.NETWORK_TIMEOUT    # not the local 120s


def test_a_missing_gh_is_distinct_from_a_logged_out_one(tmp_path, monkeypatch):
    """One message for both sends the model round in circles fixing the wrong
    thing — the lesson read_file's per-failure messages were written for."""
    def absent(argv, cwd, timeout):
        raise tools.ExecutableMissing("gh is not on PATH")

    monkeypatch.setattr(tools, "_run", absent)
    missing = tools.github(tmp_path, args=["pr", "list"])
    assert "not on PATH" in missing
    assert "cli.github.com" in missing

    monkeypatch.setattr(
        tools,
        "_run",
        fake_run(returncode=4, stderr="gh auth login required"),
    )
    logged_out = tools.github(tmp_path, args=["pr", "list"])
    assert "gh auth login" in logged_out
    assert "not on PATH" not in logged_out


def test_a_timed_out_post_says_the_outcome_is_unknown(tmp_path, monkeypatch):
    """The one error here that is NOT safe to retry.

    Every other ERROR string means "that did not happen, try again". A timed-out
    `pr create` may well have succeeded, and a retry opens a second pull
    request — so the vocabulary needs a word for "unknown", which it did not have.
    """
    def slow(argv, cwd, timeout):
        raise subprocess.TimeoutExpired(argv, timeout)

    monkeypatch.setattr(tools, "_run", slow)

    result = tools.github(tmp_path, args=["pr", "create", "--title", "x"])
    assert "UNKNOWN" in result
    assert "Do not retry" in result


def test_a_gh_post_shows_its_body_before_approval():
    """Approving text you cannot see is not approval — and unlike a file, a
    comment under your name cannot be un-posted."""
    body = "This looks wrong because…\nSecond line.\nThird line."
    lines = tools.preview_call(
        "github",
        {"args": ["pr", "create", "--title", "Fix the fuser", "--body", body]},
    )
    joined = "\n".join(lines)

    assert "Fix the fuser" in joined
    assert "This looks wrong because" in joined
    assert "Third line." in joined


def test_a_long_gh_body_is_elided_with_a_count():
    body = "\n".join(f"line {i}" for i in range(40))
    joined = "\n".join(tools.preview_call("github", {"args": ["pr", "create", "-b", body]}))
    assert "more line(s)" in joined


def test_an_inline_body_flag_is_previewed_too():
    joined = "\n".join(
        tools.preview_call("github", {"args": ["pr", "comment", "--body=inline form"]})
    )
    assert "inline form" in joined


def test_previewing_junk_arguments_never_raises():
    """This runs before the handler, on arguments nothing has validated. A gate
    that crashes is worse than one that shows less."""
    for arguments in ({"args": None}, {"args": "a string"}, {"args": [1, 2]}, {}):
        assert isinstance(tools.preview_call("github", arguments), list)


def test_gh_is_announced_with_the_normalised_argv():
    described = tools.describe_call("github", {"args": ["gh", "pr", "comment", "-b", "two words"]})
    assert described == 'run: gh pr comment -b "two words"'


@pytest.mark.skipif(
    shutil.which("gh") is None,
    reason="with no gh to resolve, _resolve_exe refuses before the guard can fire",
)
def test_the_suite_cannot_reach_real_gh_even_by_accident(tmp_path):
    """The belt to the stub's braces.

    A test that forgets to patch `_run` must fail loudly rather than quietly
    opening a pull request. The guard raises past `github`'s `except OSError`
    deliberately — a refusal the tool could catch and report as a string would
    look like an ordinary failure, and the point is that it cannot be mistaken
    for one.
    """
    with pytest.raises(RuntimeError, match="real `gh`"):
        tools.github(tmp_path, args=["pr", "list"])


def test_git_is_not_blocked_by_the_gh_guard(repo):
    """Only gh is refused. Real git is how the git tool is tested."""
    assert "exit code 0" in tools.git(repo, args=["status", "--short"])


# ---------------------------------------------------------------------------
# Two holes the first version of this classification left open
#
# Both found by review, not by the tests above — which is the point worth
# recording: those tests were complete with respect to the threat list I had
# written them from, and the threat list was short. These are written from the
# other direction, by asking what *else* could reach the same outcome.
# ---------------------------------------------------------------------------


@pytest.fixture
def repo_with_secret(repo):
    """A repository whose history contains a committed credential file."""
    (repo / ".env").write_text("OPENROUTER_API_KEY=sk-SUPERSECRET\n", encoding="utf-8")
    subprocess.run(["git", "add", "-f", ".env"], cwd=repo, capture_output=True)
    subprocess.run(["git", "commit", "-qm", "oops"], cwd=repo, capture_output=True)
    return repo


def test_an_object_id_cannot_be_used_to_dodge_the_denylist(repo_with_secret):
    """The hole: `cat-file blob <sha>` names no path, so the path check cannot
    see it. Two free calls — ls-tree for the sha, cat-file for the blob — and
    the key was in a provider's logs with nobody asked.

    The rule that holds is not "does it print file contents" (`blame` does, and
    is free, because `read_file` is free too and the path is checkable). It is
    whether what gets printed can be *reviewed* before it runs. A path can; an
    object id cannot.
    """
    listing = tools.git(repo_with_secret, args=["ls-tree", "HEAD"])
    sha = next(l for l in listing.splitlines() if ".env" in l).split()[2]

    for args in (
        ["cat-file", "blob", sha],
        ["cat-file", "-p", sha],
        ["cat-file", "-t", sha],
        ["diff-tree", sha],
    ):
        assert tools.TOOLS["git"].requires_approval({"args": args}) is True, args


def test_the_protection_does_not_depend_on_one_spelling(repo_with_secret):
    """`cat-file -p` was gated by coincidence — `-p` is in the patch-flag set,
    which exists for `log -p`. The `blob` spelling takes no flag at all, so the
    one form was protected and the obvious adjacent one was not."""
    gated = tools.TOOLS["git"].requires_approval
    assert gated({"args": ["cat-file", "-p", "HEAD"]}) is True
    assert gated({"args": ["cat-file", "blob", "HEAD"]}) is True


def test_listing_object_ids_stays_free_because_it_leads_nowhere(repo):
    """ls-tree is the sha oracle, and that is fine once nothing free resolves a
    sha to content — it leaks names, exactly as the free `list_files` does."""
    assert tools.TOOLS["git"].requires_approval({"args": ["ls-tree", "HEAD"]}) is False
    assert tools.TOOLS["git"].requires_approval({"args": ["rev-parse", "HEAD"]}) is False


def test_a_bare_stash_is_a_write_and_never_runs_unasked(repo):
    """`git stash` with no argument is `git stash push`, not `stash list`.

    It was classified as a listing read, so the agent could silently revert
    uncommitted work — and the inversion was total: `stash pop`, the *recovery*,
    asked permission while the destruction did not.
    """
    (repo / "app.py").write_text("VALUE = 999  # unsaved\n", encoding="utf-8")
    assert tools.TOOLS["git"].requires_approval({"args": ["stash"]}) is True

    # The work is still there, because nothing ran it.
    assert "999" in (repo / "app.py").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "args,gated",
    [
        (["stash"], True),            # = stash push
        (["stash", "push"], True),
        (["stash", "pop"], True),
        (["stash", "drop"], True),
        (["stash", "clear"], True),
        (["stash", "list"], False),   # harmless, and was gated — backwards
        (["stash", "show"], True),    # prints a patch
    ],
)
def test_stash_is_classified_per_subcommand(args, gated):
    assert tools.TOOLS["git"].requires_approval({"args": args}) is gated


@pytest.mark.parametrize("lister", [["branch"], ["tag"], ["remote"], ["config", "--list"]])
def test_the_other_listers_really_do_list_when_bare(lister):
    """The rule `_GIT_LISTERS` states is true for every remaining member —
    which is why `stash` had to leave rather than the rule being rewritten."""
    assert tools.TOOLS["git"].requires_approval({"args": lister}) is False


def test_a_ci_log_is_not_a_free_read():
    """`gh run view --log` dumps a CI log, and CI logs routinely contain tokens
    that the web UI masked and the raw output does not. No local denylist can
    reach remote content, so the classification is the only control."""
    gated = tools.TOOLS["github"].requires_approval
    assert gated({"args": ["run", "view", "--log"]}) is True
    assert gated({"args": ["run", "view", "123"]}) is True
    assert gated({"args": ["run", "list"]}) is False


def test_a_pr_diff_stays_free_as_a_stated_exception():
    """The one deliberate exception to "content-printing reads are gated": it is
    the diff of the change you were asked about, the user already has it in a
    browser, and gating it makes "review this PR" a prompt per file."""
    assert tools.TOOLS["github"].requires_approval({"args": ["pr", "diff", "12"]}) is False


def test_the_toplevel_check_costs_one_process_per_root(repo, monkeypatch):
    """It runs before *every* git call, so uncached it made `git status` two
    processes."""
    calls = []
    real = tools._run

    def counting(argv, cwd, timeout):
        calls.append(list(argv))
        return real(argv, cwd, timeout)

    monkeypatch.setattr(tools, "_run", counting)
    tools._TOPLEVEL_CACHE.clear()

    tools.git(repo, args=["status", "--short"])
    tools.git(repo, args=["log", "--oneline", "-1"])

    rev_parses = [c for c in calls if "rev-parse" in c]
    assert len(rev_parses) == 1          # not one per call


# ---------------------------------------------------------------------------
# Order was part of the policy, and nothing said so
#
# The third defect of this shape in one classifier. `stash list` was added as a
# read *above* the patch-flag gate — while its own comment explained why it
# could not go through the general path — so `git stash list -p` dumped a
# stashed diff for free. The fix was structural: the unconditional gates and
# the allowlist are now separate functions, so a new read cannot be placed
# above a gate even by accident.
# ---------------------------------------------------------------------------


def test_a_patch_flag_gates_whatever_it_is_attached_to():
    """The unconditional rule, asserted against every read that takes -p.

    Written as a sweep rather than a list of known cases, because the three
    defects here were all "the case nobody enumerated".
    """
    gated = tools.TOOLS["git"].requires_approval
    for base in (
        ["log"], ["stash", "list"], ["diff", "--stat"], ["show", "--stat"],
        ["whatchanged"], ["blame"], ["status"],
    ):
        assert gated({"args": base + ["-p"]}) is True, base
        assert gated({"args": base + ["--patch"]}) is True, base


def test_stash_list_is_free_but_its_patch_is_not(repo_with_secret):
    """The reachable leak: a stash holding a credential change, dumped by -p."""
    subprocess.run(["git", "stash", "push", "-u"], cwd=repo_with_secret, capture_output=True)

    gated = tools.TOOLS["git"].requires_approval
    assert gated({"args": ["stash", "list"]}) is False
    assert gated({"args": ["stash", "list", "-p"]}) is True


def test_the_allowlist_cannot_outvote_an_unconditional_gate():
    """Structural, not positional.

    `_git_is_read` can only answer "is this a known read"; the gates live in
    `_git_needs_approval` above it. So even a subcommand the allowlist says yes
    to is still gated when a patch flag is present — which is what the previous
    arrangement got wrong by letting a special case run first.
    """
    assert tools._git_is_read("stash", set(), ["list"]) is True        # allowlisted
    assert tools._git_needs_approval(["stash", "list", "-p"]) is True  # still gated


# ---------------------------------------------------------------------------
# What a real session exposed
#
# From a transcript: the gate asked permission for `git (bad arguments)` and
# then ran nothing, and the agent went hunting the home directory for a
# repository that lives on GitHub. The second was the worse one and it was not
# the model's fault — the tool's own description said "in this repository", so
# it was told the github tool could not do what was being asked.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "arguments",
    [{"args": "status"}, {"args": None}, {"args": {}}, {"command": "git status"}],
)
def test_an_impossible_call_does_not_ask_permission(project, arguments):
    """A prompt that cannot lead anywhere spends the only thing the gate has,
    which is being worth reading."""
    asked = []
    with mock.patch(
        "majordomo.llm.complete_with_tools",
        replies(tool_reply(ToolCall(id="c1", name="git", arguments=arguments)), final("ok")),
    ):
        outcome = agent.run(
            "look at the repo",
            CFG,
            root=project,
            confirm=lambda n, a: asked.append(n) or True,
            write=lambda *_: None,
        )

    assert asked == []                                   # nobody was interrupted
    assert outcome.steps[0].result.startswith("ERROR:")  # and the model was told why
    assert outcome.changed_anything is False


def test_the_rejection_and_the_handler_agree_on_what_is_usable():
    """Skipping the prompt is only safe while the call truly cannot run, so both
    sides go through the same `_argv`."""
    tool = tools.TOOLS["git"]
    for arguments in ({"args": "status"}, {"args": []}, {"args": None}):
        assert tool.unusable(arguments).startswith("ERROR:")
    assert tool.unusable({"args": ["status"]}) == ""


def test_a_validator_that_raises_does_not_take_down_the_gate():
    exploding = tools.Tool(
        name="x", description="d", parameters={}, needs_confirmation=True,
        reject=lambda _a: 1 / 0,
    )
    assert exploding.unusable({}) == ""


def test_the_github_tool_says_it_can_reach_any_repository():
    """It said "in this repository", so asked about a repo on GitHub the agent
    searched the local disk — doing exactly what it had been told."""
    description = tools.TOOLS["github"].description
    assert "--repo" in description
    assert "any" in description
    assert "do not go searching the local disk" in description.lower()


def test_finding_an_unknown_owner_is_a_free_read():
    """The alternative to guessing one, so it has to be cheap enough to use."""
    assert tools.TOOLS["github"].requires_approval({"args": ["search", "repos", "x"]}) is False


def test_the_agent_prompt_routes_github_work_to_the_github_tool():
    assert "--repo owner/name" in agent.SYSTEM
    assert "Do not search the disk" in agent.SYSTEM
    assert "Do not guess an identifier" in agent.SYSTEM


# ---------------------------------------------------------------------------
# A refusal is also a call that cannot run
#
# `unusable`'s docstring said "why this call cannot run" and was wired only to
# the shape errors, so the five outright refusals still prompted. The force-push
# one was the worst: asked to authorise a force push, agreed, then told no —
# which does not merely waste the prompt, it misrepresents what the tool does.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name,args",
    [
        ("git", ["show", "HEAD:.env"]),
        ("git", ["log", "-p", "--", ".env"]),
        ("git", ["push", "--force"]),
        ("git", ["push", "-qf", "origin", "main"]),
        ("git", ["-c", "core.fsmonitor=echo", "status"]),
        ("git", ["-C", "/elsewhere", "status"]),
        ("github", ["api", "user"]),
        ("github", ["auth", "token"]),
        ("github", ["secret", "list"]),
    ],
)
def test_a_refusal_never_asks_permission_first(project, name, args):
    asked = []
    with mock.patch(
        "majordomo.llm.complete_with_tools",
        replies(tool_reply(call(name, args=args)), final("ok")),
    ):
        outcome = agent.run(
            "do it",
            CFG,
            root=project,
            confirm=lambda n, a: asked.append(n) or True,
            write=lambda *_: None,
        )

    assert asked == [], f"{name} {args} asked permission for a refusal"
    assert outcome.steps[0].result.startswith("ERROR:")
    assert outcome.changed_anything is False


def test_what_is_still_gated_is_still_gated(project):
    """The complement: the pre-gate refusals must not have swallowed the gate.
    `--force-with-lease` is the sharp case — allowed, and therefore asked."""
    asked = []
    with mock.patch(
        "majordomo.llm.complete_with_tools",
        replies(
            tool_reply(call("git", args=["push", "--force-with-lease"])), final("ok")
        ),
    ):
        agent.run(
            "push it",
            CFG,
            root=project,
            confirm=lambda n, a: asked.append(n) or False,
            write=lambda *_: None,
        )

    assert asked == ["git"]


def test_the_gate_and_the_handler_agree_on_every_refusal(project):
    """Skipping a prompt is only safe while the call truly cannot execute, so
    both sides go through the same function."""
    for args in (
        ["show", "HEAD:.env"], ["push", "--force"], ["-c", "x=y", "status"], "a string",
    ):
        from_gate = tools.TOOLS["git"].unusable({"args": args})
        from_handler = tools.git(project, args=args)
        assert bool(from_gate) is from_handler.startswith("ERROR:"), args
        if from_gate:
            assert from_gate == from_handler, args


def test_the_foreign_repo_check_stays_after_the_gate(tmp_path):
    """The one refusal that cannot move: it shells out to `git rev-parse`, and
    running git before the user has agreed to anything is a different trade from
    reading the argv."""
    outer = tmp_path / "outer"
    (outer / "inner").mkdir(parents=True)
    subprocess.run(["git", "init", "-q"], cwd=outer, capture_output=True)
    tools._TOPLEVEL_CACHE.clear()

    # Nothing in the argv is wrong, so the pre-gate check passes it...
    assert tools.TOOLS["git"].unusable({"args": ["status"]}) == ""
    # ...and the handler refuses it once it has looked.
    assert "outside the project directory" in tools.git(outer / "inner", args=["status"])


# --- the noun/verb slot ----------------------------------------------------


def test_a_flag_value_cannot_occupy_the_subcommand_slot():
    """`_gh_pair` took the first two non-flag words wherever they sat, so

        ["--repo", "pr", "--template", "view", "issue", "create"]

    classified as `pr view` while the command was `issue create`. Nothing ran,
    because gh rejects that form — but that left the safety resting on an
    external CLI's parser rather than on this classifier, and the description
    actively teaches --repo.
    """
    sneaky = ["--repo", "pr", "--template", "view", "issue", "create"]
    assert tools._gh_pair(sneaky) == ("", "")
    assert tools.TOOLS["github"].requires_approval({"args": sneaky}) is True


@pytest.mark.parametrize(
    "args",
    [
        ["pr", "view", "1", "--repo", "o/n"],
        ["issue", "list", "--repo", "o/n"],
        ["search", "repos", "x"],
        ["pr", "list"],
    ],
)
def test_the_legitimate_forms_still_read_as_reads(args):
    assert tools.TOOLS["github"].requires_approval({"args": args}) is False


def test_the_description_names_exactly_the_searches_that_are_free():
    """It said "search" generally while `search code` and `search commits` are
    gated. Gating is the safe direction, so this was a doc-vs-code mismatch
    rather than a hole — the model would simply be surprised once, which is a
    wasted turn."""
    description = tools.TOOLS["github"].description
    assert "search repos/prs/issues" in description

    gated = tools.TOOLS["github"].requires_approval
    for free in ("repos", "prs", "issues"):
        assert gated({"args": ["search", free, "x"]}) is False, free
    for asks in ("code", "commits"):
        assert gated({"args": ["search", asks, "x"]}) is True, asks


# ---------------------------------------------------------------------------
# gh api — classified, not refused
#
# It was refused on the grounds that it is "an arbitrary HTTP client carrying
# the user's token". That argument does not hold: every gh subcommand carries
# the token, `pr view` as much as `api`, and nothing here can read it either
# way — it belongs to a CLI the user authenticated themselves.
#
# The real distinction is narrower. `api` is the one subcommand whose
# read/write-ness is not in its name, which makes it harder to classify rather
# than impossible. Refusing it also cost something real: reading the files of a
# repository you do not have locally.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "args",
    [
        ["api", "repos/open-gsd/gsd-core"],
        ["api", "repos/open-gsd/gsd-core/readme"],
        ["api", "repos/open-gsd/gsd-core/contents/README.md"],
        ["api", "repos/o/n/git/trees/HEAD?recursive=1"],
        ["api", "--method", "GET", "repos/o/n"],
        ["api", "-X", "GET", "repos/o/n"],
        # --method GET wins over fields: gh then sends them as a query string.
        ["api", "--method", "GET", "-f", "per_page=5", "repos/o/n/issues"],
        ["api", "-X", "HEAD", "repos/o/n"],
    ],
)
def test_reading_through_gh_api_is_free(args):
    assert tools.TOOLS["github"].requires_approval({"args": args}) is False


@pytest.mark.parametrize(
    "args",
    [
        ["api", "-X", "POST", "repos/o/n/issues"],
        ["api", "--method", "PATCH", "repos/o/n"],
        ["api", "--method=DELETE", "repos/o/n"],
        ["api", "-X", "PUT", "repos/o/n/contents/x"],
        # No -X at all, but fields: gh switches to POST by itself, which its own
        # --help states. Absence of a method is NOT enough to call it a read.
        ["api", "repos/o/n/issues", "-f", "title=hi"],
        ["api", "repos/o/n/issues", "--field", "title=hi"],
        ["api", "repos/o/n/issues", "-F", "body=@file"],
        ["api", "repos/o/n/issues", "--raw-field", "title=hi"],
        ["api", "repos/o/n/issues", "--input", "body.json"],
        # The attached form gh also accepts.
        ["api", "repos/o/n/issues", "-ftitle=hi"],
    ],
)
def test_writing_through_gh_api_is_gated(args):
    assert tools.TOOLS["github"].requires_approval({"args": args}) is True


@pytest.mark.parametrize(
    "args",
    [
        ["api", "graphql", "-f", "query=query{viewer{login}}"],
        ["api", "graphql", "--method", "GET", "-f", "query=mutation{...}"],
        ["api", "graphql"],
    ],
)
def test_graphql_is_always_gated_because_the_verb_is_in_the_body(args):
    """The honest exception. A GraphQL mutation lives in the query body, not in
    a flag, so no amount of argv inspection can tell a read from a write — and a
    classifier that cannot state its own rule is what this project keeps getting
    wrong. `--method GET` does not rescue it either."""
    assert tools.TOOLS["github"].requires_approval({"args": args}) is True


def test_an_unknown_method_is_treated_as_a_write():
    """Unknown falls to gated, like every other unrecognised thing here."""
    gated = tools.TOOLS["github"].requires_approval
    assert gated({"args": ["api", "-X", "FROBNICATE", "repos/o/n"]}) is True
    assert gated({"args": ["api", "-X"]}) is True          # method flag, no value


def test_gh_api_is_no_longer_refused(tmp_path, monkeypatch):
    """It must actually run now, not just classify as a read."""
    seen = []
    monkeypatch.setattr(tools, "_run", fake_run(stdout='{"name":"gsd-core"}', record=seen))

    result = tools.github(tmp_path, args=["api", "repos/open-gsd/gsd-core"])

    assert not result.startswith("ERROR:")
    assert "gsd-core" in result
    assert seen[0][0] == ["gh", "api", "repos/open-gsd/gsd-core"]


def test_a_remote_repo_can_now_be_read_without_cloning(tmp_path, monkeypatch):
    """The gap the refusal created, and the reason this was worth changing."""
    monkeypatch.setattr(tools, "_run", fake_run(stdout="# GSD Core\n\nGit. Ship. Done."))
    gated = tools.TOOLS["github"].requires_approval

    for args in (
        ["repo", "view", "open-gsd/gsd-core"],
        ["api", "repos/open-gsd/gsd-core/readme"],
        ["api", "repos/open-gsd/gsd-core/git/trees/HEAD?recursive=1"],
    ):
        assert gated({"args": args}) is False, args
        assert "GSD Core" in tools.github(tmp_path, args=args)


# ---------------------------------------------------------------------------
# gh api — the spellings, enumerated
#
# The first classifier detected dangerous flags instead of allowlisting safe
# ones, and `gh api -XDELETE repos/owner/repo` went through as a *read*: pflag
# accepts an attached value, so `-XDELETE` is `-X DELETE`, matched nothing, and
# fell out the bottom. A repository deleted with no prompt, and `-XPOST
# …/comments` posting under the user's name past the one gate that refuses
# outward posts even under --yes.
#
# It is now an allowlist, so the question stops being "did I think of this
# spelling" — but the spellings are enumerated anyway, because a classifier
# that replaced a refusal is the only thing left between the model and the whole
# API, and this list is what that costs.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "args",
    [
        ["api", "-XDELETE", "repos/owner/repo"],      # the one that got through
        ["api", "-XPOST", "repos/o/n/issues/1/comments"],
        ["api", "-XPUT", "repos/o/n/subscription"],
        ["api", "-XPATCH", "repos/o/n/issues/1"],
        ["api", "-X=DELETE", "repos/owner/repo"],
        ["api", "-X", "DELETE", "repos/owner/repo"],
        ["api", "--method=DELETE", "repos/owner/repo"],
        ["api", "-sXDELETE", "repos/owner/repo"],     # clustered short flags
        ["api", "-X"],                                # flag with no value
        ["api", "--method"],
        ["api", "--frobnicate", "repos/o/n"],         # a flag nobody vouched for
    ],
)
def test_every_write_spelling_of_gh_api_is_gated(args):
    assert tools.TOOLS["github"].requires_approval({"args": args}) is True


@pytest.mark.parametrize(
    "args",
    [
        ["api", "repos/o/n"],
        ["api", "-XGET", "repos/o/n"],
        ["api", "-X", "GET", "repos/o/n"],
        ["api", "-XHEAD", "repos/o/n"],
        # --method GET wins over fields: gh then sends them as a query string,
        # which is documented. A single-pass version got this wrong by returning
        # on the field before it had read the method.
        ["api", "--method", "GET", "-f", "per_page=5", "repos/o/n/issues"],
        ["api", "-H", "Accept: application/vnd.github+json", "repos/o/n"],
        ["api", "--paginate", "--jq", ".[].name", "repos/o/n/issues"],
        ["api", "--cache", "1h", "repos/o/n"],
    ],
)
def test_every_read_spelling_stays_free(args):
    assert tools.TOOLS["github"].requires_approval({"args": args}) is False


def test_an_unrecognised_flag_is_gated_rather_than_guessed_at():
    """The property that makes the -X spellings stop mattering: this is an
    allowlist, so a flag nobody enumerated is a flag nobody vouched for."""
    gated = tools.TOOLS["github"].requires_approval
    for invented in ("--nextyears-flag", "-Z", "--write-everything"):
        assert gated({"args": ["api", invented, "repos/o/n"]}) is True, invented


# --- credential files through the API -------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        "repos/o/n/contents/.env",
        "repos/o/n/contents/.env.production",
        "repos/o/n/contents/.ssh/id_rsa",
        "repos/o/n/contents/config/credentials.yml",
        "repos/o/n/contents/certs/server.pem",
        "repos/o/n/contents/.env?ref=main",            # query string stripped
    ],
)
def test_a_credential_file_is_refused_through_the_api_too(tmp_path, path, monkeypatch):
    """`read_file` refuses it, `git show HEAD:.env` refuses it, and this route
    returned it base64-encoded for free. The denylist had two doors covered and
    a third standing open.

    Refused rather than gated, matching the other two: there is no answer to
    "shall I send your private key to a model provider?" that should be yes.
    """
    monkeypatch.setattr(tools, "_run", fake_run(stdout="BASE64SECRET"))

    result = tools.github(tmp_path, args=["api", path])
    assert result.startswith("ERROR:")
    assert "credential" in result
    assert "BASE64SECRET" not in result          # never ran


def test_the_api_refusal_does_not_ask_first(project, monkeypatch):
    asked = []
    with mock.patch(
        "majordomo.llm.complete_with_tools",
        replies(
            tool_reply(call("github", args=["api", "repos/o/n/contents/.env"])),
            final("ok"),
        ),
    ):
        agent.run(
            "read it", CFG, root=project,
            confirm=lambda n, a: asked.append(n) or True, write=lambda *_: None,
        )
    assert asked == []


@pytest.mark.parametrize(
    "path",
    ["repos/o/n/contents/src/main.go", "repos/o/n/readme", "repos/o/n/contents/README.md"],
)
def test_ordinary_files_still_read_freely(tmp_path, path, monkeypatch):
    monkeypatch.setattr(tools, "_run", fake_run(stdout="# GSD Core"))
    assert tools.TOOLS["github"].requires_approval({"args": ["api", path]}) is False
    assert "GSD Core" in tools.github(tmp_path, args=["api", path])


# ---------------------------------------------------------------------------
# The asset has three routes, not one
#
# The rule was settled locally — not "does it print file contents" but "can
# what it prints be reviewed before it runs" — and then applied to subcommand
# names only. So the same two-step came back over HTTP:
#
#     gh api repos/o/n/git/trees/HEAD?recursive=1   paths and blob shas
#     gh api repos/o/n/git/blobs/<sha>              the file, by sha
#
# which is `ls-tree` -> `cat-file blob` with a different transport. Three fixes
# had each been correct for the route they were written against, while the asset
# was reachable by path, by object id, and by archive.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        "repos/o/n/git/blobs/15f649cedea151e2c781808571d0bbb7f57b2ad6",
        "repos/o/n/tarball/main",
        "repos/o/n/zipball/main",
        "repos/o/n/tarball",
        # The raw endpoint `gh run view --log` wraps. Gating the wrapper and
        # leaving the endpoint free was the same mistake twice in one feature.
        "repos/o/n/actions/runs/123/logs",
        "repos/o/n/actions/jobs/456/logs",
    ],
)
def test_content_with_no_reviewable_address_is_gated(path):
    assert tools.TOOLS["github"].requires_approval({"args": ["api", path]}) is True


def test_the_sha_oracle_stays_free_because_it_leads_nowhere():
    """`git/trees` returns names and shas, no content — exactly as `ls-tree` is
    free locally. An oracle is harmless once nothing free resolves a sha."""
    gated = tools.TOOLS["github"].requires_approval
    assert gated({"args": ["api", "repos/o/n/git/trees/HEAD?recursive=1"]}) is False
    assert gated({"args": ["api", "repos/o/n/git/refs/heads/main"]}) is False


def test_the_blob_route_is_the_cat_file_hole_over_http():
    """Stated as the equivalence, so the next person fixing one route sees the
    other two."""
    assert tools.TOOLS["git"].requires_approval({"args": ["cat-file", "blob", "abc"]}) is True
    assert tools.TOOLS["github"].requires_approval(
        {"args": ["api", "repos/o/n/git/blobs/abc"]}
    ) is True


@pytest.mark.parametrize(
    "path",
    [
        "repos/o/n/contents/%2Eenv",            # GitHub decodes this to .env
        "repos/o/n/contents/%2Essh/id_rsa",
        "repos/o/n/contents/config%2Fcredentials.yml",
    ],
)
def test_percent_encoding_does_not_smuggle_a_credential_path(tmp_path, path, monkeypatch):
    """The check read the literal `%2Eenv`; GitHub reads `.env`. The only
    encoding layer in play, since the rest of these paths arrive literal."""
    monkeypatch.setattr(tools, "_run", fake_run(stdout="BASE64SECRET"))

    result = tools.github(tmp_path, args=["api", path])
    assert result.startswith("ERROR:")
    assert "BASE64SECRET" not in result


@pytest.mark.parametrize(
    "path",
    ["repos/o/n", "repos/o/n/issues", "repos/o/n/readme", "repos/o/n/contents/src/main.go"],
)
def test_ordinary_endpoints_are_untouched(path):
    """The whole point of unrefusing `gh api` — summarising a remote repo
    without cloning it must still work."""
    assert tools.TOOLS["github"].requires_approval({"args": ["api", path]}) is False


@pytest.mark.parametrize(
    "encoded",
    [
        ".env",
        "%2Eenv",          # one layer
        "%2E%65nv",        # one layer, split differently
        "%252Eenv",        # two layers — a single unquote left this free
        "%25%32%45env",
        "%25252Eenv",      # three
    ],
)
def test_no_amount_of_encoding_smuggles_a_credential_path(tmp_path, encoded, monkeypatch):
    """A single decode handled one layer and compared the second literally.

    Whether GitHub itself decodes twice is not establishable without a live API
    call, so the fix removes the question rather than betting on the answer:
    decode to a fixed point. `unquote` is idempotent once no `%` remains, so the
    loop terminates on its own.
    """
    monkeypatch.setattr(tools, "_run", fake_run(stdout="BASE64SECRET"))

    result = tools.github(tmp_path, args=["api", f"repos/o/n/contents/{encoded}"])
    assert result.startswith("ERROR:"), encoded
    assert "BASE64SECRET" not in result


def test_decoding_terminates_and_leaves_ordinary_paths_alone():
    assert tools._fully_unquoted("%25252Eenv") == ".env"
    assert tools._fully_unquoted("src/main.go") == "src/main.go"
    assert tools._fully_unquoted("") == ""
    # A string that never stops producing % would hit the cap rather than spin.
    assert isinstance(tools._fully_unquoted("%25" * 50), str)


# ---------------------------------------------------------------------------
# The agent compacts its own history
#
# Before this, `run` only ever appended: turn 20 still shipped turn 2's whole
# 8,000-character `read_file` result, up to MAX_TURNS = 24 times. Chat had the
# machinery and the agent had none of it.
# ---------------------------------------------------------------------------


def _pairs_are_intact(messages):
    """Every tool reply answers a call that is still in the list, and vice versa.

    The one invariant whose violation is a hard 400 rather than a worse answer,
    so it is asserted structurally rather than by eyeballing a case.
    """
    offered, answered = [], []
    for message in messages:
        for tool_call in message.get("tool_calls") or []:
            offered.append(tool_call["id"])
        if message.get("role") == "tool":
            answered.append(message["tool_call_id"])
    return offered == answered


def _history(groups=6, result_chars=4000):
    """A seed plus `groups` assistant turns, each with one sizeable result."""
    messages = [
        {"role": "system", "content": agent.SYSTEM},
        {
            "role": "user",
            # The real shape, which carries the shell too — the model used to
            # infer the platform from the backslashes in the path alone.
            "content": "Project directory: /p\n"
            "run_command runs: /bin/sh - use its syntax, and no other shell's\n"
            "\nfix the parser",
        },
    ]
    for n in range(groups):
        calls = [call("read_file", path=f"f{n}.py")]
        messages.append(tool_reply(*calls).raw)
        for c in calls:
            messages.append(
                {"role": "tool", "tool_call_id": c.id, "content": "x" * result_chars}
            )
    return messages


def _cfg(threshold):
    return config_module.build(
        config_module._deep_merge(
            config_module.DEFAULTS,
            {"brain": {"agent_compact_threshold_tokens": threshold}},
        )
    )


def test_the_estimator_counts_tool_arguments_not_just_content():
    """A `write_file` ships its whole payload in `function.arguments`, a JSON
    string. Counting only `content` reads the largest message as free."""
    heavy = tool_reply(call("write_file", path="a.py", content="x" * 4000)).raw

    assert agent.estimate_message_tokens([heavy]) > 900


def test_the_estimator_survives_a_null_content():
    """`content` is None on a tool-call-only turn; `len(None)` raises.

    Asserted as "small and does not raise" rather than exactly zero. The
    estimator walks the structure now and counts every string in it, `role`
    included — which is honest, since those are sent and do cost tokens. The
    `== 0` was incidental to what this test is about.
    """
    assert agent.estimate_message_tokens([{"role": "assistant", "content": None}]) < 10


def test_the_estimator_ignores_a_shape_it_has_never_seen():
    """These dicts come straight from a provider. A surprise must not take the
    run down on the way to being measured."""
    assert agent.estimate_message_tokens([{"role": "assistant"}, {}]) < 10


def test_a_group_is_one_assistant_turn_and_its_results():
    messages = _history(groups=2, result_chars=10)
    shapes = [[m.get("role") for m in g] for g in agent._groups(messages)]

    assert shapes == [["system"], ["user"], ["assistant", "tool"], ["assistant", "tool"]]


def _seed_after_run(task, background="", threshold=6000, folds=3, notes="NOTES"):
    """Run the agent past the threshold `folds` times. Returns the seed sent last.

    Driven through `run` rather than `compact`, because `compact` no longer
    touches the seed — asserting against it directly is how two of these tests
    became tautologies that passed while checking nothing.
    """
    seeds = []
    step = 0

    def fake_tools(messages, *_a, **_k):
        # Enough groups must accumulate *before* the threshold trips, or the
        # first fold finds nothing to drop, returns None, and the latch stops it
        # ever trying again — which is how the first version of this helper
        # measured zero folds and looked like a product bug.
        nonlocal step
        seeds.append(messages[1]["content"])
        if step >= folds * 8:
            return final("done")
        step += 1
        return tool_reply(call("read_file", path=f"f{step}.py"))

    def fake_result(_call, *_a, **_k):
        return agent.Step("read_file", {}, "x" * 4000)

    cfg = config_module.build(
        config_module._deep_merge(
            config_module.DEFAULTS,
            {"brain": {"agent_compact_threshold_tokens": threshold}},
        )
    )
    with mock.patch("majordomo.llm.complete_with_tools", fake_tools), \
         mock.patch("majordomo.llm.complete", return_value=notes), \
         mock.patch.object(agent, "_run_one", fake_result):
        outcome = agent.run(
            task, cfg, root=".", write=lambda *_: None, max_turns=200,
            background=background,
        )

    return seeds[-1], outcome


# --- compact, at its own level ---------------------------------------------


def test_compaction_drops_the_old_groups_and_returns_notes():
    messages = _history(groups=6)
    before = len(messages)

    with mock.patch("majordomo.llm.complete", return_value="read f0..f3; nothing changed"):
        notes = agent.compact(messages, _cfg(1000))

    assert notes == "read f0..f3; nothing changed"
    assert len(messages) < before


def test_compaction_does_not_touch_the_seed():
    """It used to write the seed, and parsing it back is what destroyed the task.
    `run` owns the one assembly expression now."""
    messages = _history(groups=6)
    seed_before = messages[1]["content"]

    with mock.patch("majordomo.llm.complete", return_value="notes"):
        agent.compact(messages, _cfg(1000))

    assert messages[1]["content"] == seed_before


def test_no_tool_reply_is_ever_orphaned():
    """The invariant that is a 400 rather than a degraded answer."""
    messages = _history(groups=8)
    assert _pairs_are_intact(messages)

    with mock.patch("majordomo.llm.complete", return_value="notes"):
        agent.compact(messages, _cfg(1000))

    assert _pairs_are_intact(messages)


def test_a_turn_with_several_calls_is_dropped_whole():
    """Each call needs its own reply, so a half-dropped turn is malformed."""
    messages = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "task"},
    ]
    for n in range(5):
        calls = [call("read_file", path=f"a{n}.py"), call("read_file", path=f"b{n}.py")]
        messages.append(tool_reply(*calls).raw)
        for c in calls:
            messages.append({"role": "tool", "tool_call_id": c.id, "content": "y" * 3000})

    with mock.patch("majordomo.llm.complete", return_value="notes"):
        agent.compact(messages, _cfg(1000))

    assert _pairs_are_intact(messages)


def test_the_newest_group_always_survives():
    """It is what the next decision is made from."""
    messages = _history(groups=6)

    with mock.patch("majordomo.llm.complete", return_value="notes"):
        agent.compact(messages, _cfg(1))          # absurdly tight

    assert any(m.get("role") == "tool" for m in messages)


def test_few_but_huge_groups_can_still_compact():
    """The regression `session.compact` already had once: the trigger is in
    tokens, so a guard counting messages means a history of four big diffs
    crosses the threshold, hits the guard, and can never compact again."""
    messages = _history(groups=3, result_chars=20_000)

    with mock.patch("majordomo.llm.complete", return_value="notes"):
        assert agent.compact(messages, _cfg(1000)) == "notes"


def test_a_failed_fold_leaves_the_history_alone():
    """Dropping steps because a summary call failed would lose the work to save
    the budget."""
    messages = _history(groups=6)
    before = list(messages)

    with mock.patch("majordomo.llm.complete", side_effect=LLMError("503")):
        assert agent.compact(messages, _cfg(1000)) is None

    assert messages == before


def test_an_empty_summary_is_not_accepted():
    messages = _history(groups=6)
    before = len(messages)

    with mock.patch("majordomo.llm.complete", return_value="   "):
        assert agent.compact(messages, _cfg(1000)) is None

    assert len(messages) == before


def test_previous_notes_are_handed_to_the_reducer_to_reproduce():
    """Folding a summary back into the body re-compresses it every round — a
    fact stated at the start survived one fold and was gone by the third."""
    messages = _history(groups=6)
    seen = {}

    def capture(msgs, *_a, **_k):
        seen["prompt"] = msgs[0]["content"]
        return "second notes"

    with mock.patch("majordomo.llm.complete", capture):
        agent.compact(messages, _cfg(1000), "first notes")

    assert "first notes" in seen["prompt"]
    assert "Reproduce every fact" in seen["prompt"]


# --- the seed, at run level ------------------------------------------------


def test_the_notes_land_in_the_seed_after_the_task():
    """The task is the instruction and the notes are progress against it."""
    seed, outcome = _seed_after_run("fix the parser", notes="read a, edited b")

    assert outcome.compactions >= 1
    assert "fix the parser" in seed
    assert agent.TASK_SUMMARY_MARKER in seed
    assert seed.index("fix the parser") < seed.index(agent.TASK_SUMMARY_MARKER)
    assert "read a, edited b" in seed


def test_a_task_naming_the_marker_survives_every_fold():
    """The one-line repro for the worst defect in the review.

    `compact` recovered the previous notes by partitioning the seed on
    `TASK_SUMMARY_MARKER` and keeping the head — which worked for the marker it
    had appended and destroyed the seed whenever the literal appeared earlier.
    `mj do "explain what [Earlier in this task, summarised] does"` kept
    "explain what " as the whole task, and handed " does" to the reducer as
    *previous notes*, which that prompt instructs the model to reproduce.
    """
    task = f"explain what {agent.TASK_SUMMARY_MARKER} does in agent.py"

    seed, outcome = _seed_after_run(task)

    assert outcome.compactions >= 1
    assert task in seed


def test_the_background_fence_stays_balanced_across_folds():
    """The half `SYSTEM` actually promises. With the marker arriving in the
    inherited conversation, the opening fence survived and the closing one did
    not — so the notes landed *inside* the region the model is told is context
    rather than instructions. An inverted boundary, not a lost one.
    """
    background = f"Me: what does {agent.TASK_SUMMARY_MARKER} mean?"

    seed, _outcome = _seed_after_run("fix the parser", background=background)

    assert seed.count(agent.BACKGROUND_OPEN) == 1
    assert seed.count(agent.BACKGROUND_CLOSE) == 1
    assert seed.index(agent.BACKGROUND_OPEN) < seed.index(agent.BACKGROUND_CLOSE)


def test_repeated_folds_leave_exactly_one_marker():
    """Otherwise the seed accumulates a marker per fold and the notes nest."""
    seed, outcome = _seed_after_run("fix the parser", folds=4)

    assert outcome.compactions >= 2
    assert seed.count(agent.TASK_SUMMARY_MARKER) == 1


def test_the_seed_stays_the_only_user_message_across_folds():
    """Two consecutive `user` turns are rejected by several local chat
    templates, which is why the seed is one message at all."""
    roles = []

    def fake_tools(messages, *_a, **_k):
        roles.append([m["role"] for m in messages])
        return final("done") if len(roles) > 12 else tool_reply(call("read_file", path="f.py"))

    with mock.patch("majordomo.llm.complete_with_tools", fake_tools), \
         mock.patch("majordomo.llm.complete", return_value="notes"), \
         mock.patch.object(agent, "_run_one", lambda *_a, **_k: agent.Step("read_file", {}, "x" * 4000)):
        agent.run("t", _cfg(1000), root=".", write=lambda *_: None)

    assert all(r.count("user") == 1 for r in roles)


def test_step_results_are_never_shrunk():
    """`messages` shrinks, `Outcome.steps` does not — the `turns`/`log` split
    mapped across. `last_result` salvages from `steps`, so shrinking it hands
    back a placeholder as the agent's answer."""
    with mock.patch(
        "majordomo.llm.complete_with_tools",
        replies(tool_reply(call("list_files", directory=".")), final("done")),
    ):
        outcome = agent.run("x", CFG, root=".", write=lambda *_: None)

    assert outcome.steps[0].result
    assert agent.TASK_SUMMARY_MARKER not in outcome.steps[0].result


# --- the trigger, inside the loop ------------------------------------------


def test_folding_does_not_consume_a_turn():
    """`max_turns` stops a model going in circles. Housekeeping is not the
    model's choice, so charging it would shorten every long task."""
    forever = mock.Mock(return_value=tool_reply(call("list_files", directory=".")))

    with mock.patch.object(agent, "compact", return_value="notes"), \
         mock.patch.object(agent, "estimate_message_tokens", return_value=10**6), \
         mock.patch("majordomo.llm.complete_with_tools", forever):
        agent.run("x", CFG, root=".", write=lambda *_: None, max_turns=4)

    assert forever.call_count == 4


def test_a_failed_fold_is_tried_once_not_every_step():
    """Retrying would spend a model call each remaining step to fail the same
    way, which is the opposite of what compaction is for."""
    attempts = []

    def failing(_messages, _config, _notes=""):
        attempts.append(1)
        return None

    forever = mock.Mock(return_value=tool_reply(call("list_files", directory=".")))

    with mock.patch.object(agent, "compact", failing), \
         mock.patch.object(agent, "estimate_message_tokens", return_value=10**6), \
         mock.patch("majordomo.llm.complete_with_tools", forever):
        outcome = agent.run("x", CFG, root=".", write=lambda *_: None, max_turns=5)

    assert len(attempts) == 1
    assert outcome.compaction_failed is True


def test_a_small_history_is_left_alone(project):
    """The common case must pay nothing — no extra model call, no rewriting."""
    with mock.patch.object(agent, "compact") as compacting, \
         mock.patch(
             "majordomo.llm.complete_with_tools",
             replies(tool_reply(call("list_files", directory=".")), final("done")),
         ):
        outcome = agent.run("x", CFG, root=project, write=lambda *_: None)

    compacting.assert_not_called()
    assert outcome.compactions == 0


# --- Stage 11: the estimator must see everything that is sent --------------


def test_the_estimator_counts_a_reasoning_trace():
    """It counted `content` plus `tool_calls[].function.{name,arguments}` — an
    allowlist of three — and read **zero** for a message carrying 80,000
    characters of `reasoning`, which is where a reasoning model puts its trace
    and which is echoed back on every later request.

    The shipped free model ids are reasoning-capable, so the trigger could fire
    late or never and the request would sail past the context window: the
    provider 400 this whole feature exists to prevent.
    """
    heavy = [{"role": "assistant", "content": None, "reasoning": "r" * 80_000}]

    assert agent.estimate_message_tokens(heavy) > 19_000


def test_the_estimator_counts_block_form_content():
    """`content` can be a list of blocks rather than a string."""
    blocks = [{"role": "user", "content": [{"type": "text", "text": "x" * 4000}]}]

    assert agent.estimate_message_tokens(blocks) > 900


@pytest.mark.parametrize(
    "messages",
    [
        [{"role": "a", "tool_calls": "not a list"}],
        [{"tool_calls": [None]}],
        [{"tool_calls": {"a": 1}}],
        [{"tool_calls": [{"function": "a string"}]}],
        [{"content": 42}],
        [None],
    ],
)
def test_the_estimator_survives_any_shape(messages):
    """These dicts come straight from a provider. Walking the structure has
    nothing to guard — the `or {}` guards it replaced did not cover a non-dict
    `tool_calls` entry."""
    assert agent.estimate_message_tokens(messages) >= 0


def test_nothing_to_fold_is_not_reported_as_a_failure():
    """`compact` returned the same answer for "the reducer failed" and "there
    was nothing worth folding", and the report claimed the first on a run where
    the second was true."""
    messages = _history(groups=1, result_chars=9000)

    with pytest.raises(agent.NothingToFold):
        agent.compact(messages, _cfg(10))


def test_a_reducer_failure_is_still_a_failure():
    messages = _history(groups=6)

    with mock.patch("majordomo.llm.complete", side_effect=LLMError("503")):
        assert agent.compact(messages, _cfg(1000)) is None

# ---------------------------------------------------------------------------
# The step cap bound before the task did
#
# Two runs against the same Next.js project ended at the 24-step limit with
# nothing built. The first spent all 24 steps reading; the second re-read the
# same twelve files and then truncated one of them to zero bytes. Neither was a
# compaction problem, which is what I assumed: the threshold is 128,000 tokens
# and 24 steps of 8,000 characters cannot reach half of it, so no fold ever
# fired. Five separate defects, each with a test below.
# ---------------------------------------------------------------------------


def test_a_truncated_read_says_which_lines_came_back(tmp_path):
    """The measured loop, and the cheapest of the five to fix.

    A 256-line file numbered to 8,113 characters came back cut at 8,000 — lines
    1-210 plus a fragment — and the notice said only how many lines the file
    had. The next offset was there to be inferred from a body cut mid-line, so
    the model inferred it six times. The file needs two reads.
    """
    long_file = tmp_path / "page.tsx"
    # Comfortably over the cap, so the read is genuinely cut rather than
    # happening to fit, and in whole lines so there is an offset to name.
    body = "".join(
        f"  const value{n} = compute(n);  // a line of realistic width\n"
        for n in range(400)
    )
    long_file.write_text(body, encoding="utf-8")

    out = tools.read_file(tmp_path, "page.tsx")

    assert tools.was_truncated(out)
    kept = tools._whole_lines_kept(out)
    assert kept > 0
    # The window it returned, and the exact argument that continues it.
    assert f"lines 1-{kept} of" in out
    assert f"from_line={kept + 1}" in out
    # And that offset is honoured: the continuation starts where it said.
    rest = tools.read_file(tmp_path, "page.tsx", from_line=kept + 1)
    assert f"(lines {kept + 1}-" in rest


def test_an_untruncated_read_grows_no_suffix_it_never_had(tmp_path):
    """The common case stays byte-identical. A whole small file said nothing
    about windows before and must not start."""
    (tmp_path / "small.py").write_text("a = 1\nb = 2\n", encoding="utf-8")

    out = tools.read_file(tmp_path, "small.py")

    assert "lines" not in out
    assert "from_line" not in out


def test_a_line_too_long_for_one_result_points_at_grep(tmp_path):
    """Zero whole lines is a real answer, and an offset would be a lie.

    `from_line=1` on a file whose first line does not fit returns the same cut
    again — the thirteen-times shape the line range was added to stop. The
    message names the tool that can answer instead.
    """
    (tmp_path / "minified.js").write_text("y" * (tools.MAX_RESULT_CHARS * 2), encoding="utf-8")

    out = tools.read_file(tmp_path, "minified.js")

    assert tools.was_truncated(out)
    assert "longer than one result can hold" in out
    assert "grep" in out
    assert "from_line=" not in out


def test_two_reads_of_one_file_look_different_in_the_transcript():
    """My own regression, from the change that gave `read_file` a branch here.

    The branch stopped `read_file` falling through to the generic repr and
    dropped the only argument that tells two reads of one file apart. Six
    legitimate pages rendered as six identical lines, which is why the
    transcript read as a loop to me as well as to the user.
    """
    bare = tools.describe_call("read_file", {"path": "page.tsx"})
    windowed = tools.describe_call("read_file", {"path": "page.tsx", "from_line": 211})
    both = tools.describe_call("read_file", {"path": "page.tsx", "from_line": 1, "to_line": 50})

    assert bare == "read page.tsx"
    assert bare != windowed
    assert "211" in windowed
    assert "1-50" in both
    # The alias the model reaches for is shown rather than hidden.
    assert "1-50" in tools.describe_call(
        "read_file", {"path": "page.tsx", "line_range": "1-50"}
    )


# ---------------------------------------------------------------------------
# Deleting a file
# ---------------------------------------------------------------------------


def test_delete_file_removes_one_file_and_asks_first():
    assert tools.TOOLS["delete_file"].needs_confirmation is True
    assert set(tools.TOOLS) == set(tools.HANDLERS)


def test_delete_file_is_confined_and_refuses_credentials(tmp_path):
    """The same two refusals every path-taking tool here gets, because they come
    from `resolve` rather than from each tool remembering to ask."""
    (tmp_path / "gone.ts").write_text("x = 1", encoding="utf-8")

    assert tools.delete_file(tmp_path, "gone.ts") == "Deleted gone.ts"
    assert not (tmp_path / "gone.ts").exists()
    # Saying so, rather than reporting success for a file that was never there:
    # "already gone" and "wrong path" need different answers.
    assert "no file at" in tools.delete_file(tmp_path, "gone.ts")
    assert "outside the project" in tools.delete_file(tmp_path, "../../secrets.txt")
    assert "credentials" in tools.delete_file(tmp_path, ".env")


def test_delete_file_will_not_take_a_directory(tmp_path):
    """One file at a time is the whole of its safety: a wrong file delete costs
    a file, and a wrong directory delete costs everything under it."""
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "keep.ts").write_text("y = 2", encoding="utf-8")

    out = tools.delete_file(tmp_path, "src")

    assert "is a directory" in out
    assert (tmp_path / "src" / "keep.ts").exists()


def test_write_file_refuses_to_empty_a_file_that_is_not_empty(tmp_path):
    """The measured damage, and the half of Part 3 that would have prevented it.

    Told to delete `src/lib/types.ts` with no tool that deletes, the model tried
    `edit_file` three times and then wrote zero bytes. `audio.ts` still imported
    three names from it, so every import resolved and exported nothing — a worse
    build error than the one it was sent to fix, in a directory that was not a
    repository. `edit_file` has guarded its own empty argument all along.
    """
    target = tmp_path / "types.ts"
    target.write_text("export interface AudioNode {}\n", encoding="utf-8")

    out = tools.write_file(tmp_path, "types.ts", "")

    assert out.startswith("ERROR")
    assert "delete_file" in out
    assert target.read_text(encoding="utf-8") == "export interface AudioNode {}\n"


def test_write_file_still_creates_a_genuinely_empty_file(tmp_path):
    """An empty new file is a real thing to want, and an empty write over an
    already-empty file changes nothing. Only the destructive case is refused."""
    assert "Created" in tools.write_file(tmp_path, "fresh.ts", "")
    assert (tmp_path / "fresh.ts").read_text(encoding="utf-8") == ""
    # And again, over the empty file it just made.
    assert "Replaced" in tools.write_file(tmp_path, "fresh.ts", "")


def test_the_delete_description_says_what_it_is_not_for():
    """Phrase assertions, the convention `TOOLS["github"].description` uses.
    Each sentence here exists because its absence cost something."""
    delete = tools.TOOLS["delete_file"].description
    assert "no undo" in delete.lower()
    assert "edit_file" in delete and "write_file" in delete
    assert "directory" in delete.lower()

    write = tools.TOOLS["write_file"].description
    assert "delete_file" in write


# ---------------------------------------------------------------------------
# The step budget, and what a run spent of it
# ---------------------------------------------------------------------------


def test_the_step_budget_comes_from_config(project):
    """`MAX_TURNS` was a module constant no caller could change, so a job with
    more than two dozen steps of work in it could not be finished at all."""
    with mock.patch(
        "majordomo.llm.complete_with_tools",
        replies(*[tool_reply(call("read_file", path="app.py"))] * 30),
    ) as asked:
        outcome = agent.run(
            "look",
            _config_with(agent_max_steps=5),
            root=project,
            write=lambda *_: None,
        )

    assert asked.call_count == 5
    assert outcome.turns_used == 5
    assert outcome.steps_allowed == 5
    # The resolved number, not the parameter's default: `None` would have stored
    # "reached the None-step limit" into the transcript.
    assert "5-step limit" in outcome.stopped_because


def test_a_configured_zero_falls_back_to_the_shipped_cap(project):
    """Every other agent integer uses 0 to mean "derive it", and there is
    nothing to derive a step count from. 0 here must not mean a zero-iteration
    loop that returns an empty Outcome."""
    with mock.patch("majordomo.llm.complete_with_tools", replies(final("done"))):
        outcome = agent.run(
            "look", _config_with(agent_max_steps=0), root=project, write=lambda *_: None
        )

    assert outcome.steps_allowed == agent.MAX_TURNS
    assert outcome.answer == "done"


def test_an_explicit_argument_still_overrides_config(project):
    """The parameter stays, so the tests that drive short runs keep working —
    and now unambiguously override config rather than shadowing a default that
    was evaluated at def time."""
    with mock.patch(
        "majordomo.llm.complete_with_tools",
        replies(*[tool_reply(call("read_file", path="app.py"))] * 10),
    ):
        outcome = agent.run(
            "look",
            _config_with(agent_max_steps=24),
            root=project,
            max_turns=3,
            write=lambda *_: None,
        )

    assert outcome.steps_allowed == 3


def test_turns_used_counts_model_calls_not_tool_calls(project):
    """The number a reader needs, and the reason it is not `len(steps)`.

    One reply can carry several tool calls, so `len(steps)` routinely exceeds
    the budget — reporting it would say "used 31 of 24 steps".
    """
    with mock.patch(
        "majordomo.llm.complete_with_tools",
        replies(
            tool_reply(
                call("read_file", path="app.py"),
                call("read_file", path="notes.md"),
                call("list_files"),
            ),
            final("done"),
        ),
    ):
        outcome = agent.run("look", CFG, root=project, write=lambda *_: None)

    assert len(outcome.steps) == 3
    assert outcome.turns_used == 2


# ---------------------------------------------------------------------------
# The loop detector, widened to the loops that happened
# ---------------------------------------------------------------------------


def test_an_identical_success_repeated_says_so():
    """The gate was `result.startswith("ERROR")`, so both runs that hit the cap
    were invisible to it: they looped on calls that worked."""
    first = agent.Step("read_file", {"path": "page.tsx"}, "BODY")
    second = agent.Step("read_file", {"path": "page.tsx"}, "BODY")

    agent._note_if_repeated(second, [first])

    assert agent.REPEATED_CALL in second.result
    assert agent.REPEATED_CALL not in first.result


def test_a_repeat_with_another_call_in_between_is_still_caught():
    """The window was `earlier[-1]`. One run made the same failing edit three
    times with a `read_file` between the first and the second, and one
    intervening call was all it took to silence this."""
    first = agent.Step("edit_file", {"path": "types.ts"}, "ERROR: not found")
    between = agent.Step("read_file", {"path": "types.ts"}, "BODY")
    third = agent.Step("edit_file", {"path": "types.ts"}, "ERROR: not found")

    agent._note_if_repeated(third, [first, between])

    assert agent.REPEATED_CALL in third.result


def test_a_read_at_a_different_offset_is_not_a_repeat():
    """Paging through a long file is the opposite of looping, and it is what the
    first defect above made the model do. Byte-identical arguments is the
    narrowing that tells the two apart."""
    first = agent.Step("read_file", {"path": "page.tsx"}, "HEAD")
    paged = agent.Step("read_file", {"path": "page.tsx", "from_line": 211}, "TAIL")

    agent._note_if_repeated(paged, [first])

    assert agent.REPEATED_CALL not in paged.result


def test_two_empty_results_say_nothing_about_each_other():
    """The note would be the only content in either."""
    step = agent.Step("list_files", {"directory": "empty"}, "")

    agent._note_if_repeated(step, [agent.Step("list_files", {"directory": "empty"}, "")])

    assert step.result == ""


# ---------------------------------------------------------------------------
# What the run did, carried to the next one
# ---------------------------------------------------------------------------


def test_the_digest_groups_by_verb_and_deduplicates():
    """A run that read one file six times says so once, and a 24-step run
    collapses to a handful of lines — it travels inside a 6,000-character
    briefing."""
    steps = [
        agent.Step("read_file", {"path": "a.ts"}, "BODY"),
        agent.Step("read_file", {"path": "a.ts"}, "BODY"),
        agent.Step("read_file", {"path": "b.ts"}, "BODY"),
        agent.Step("edit_file", {"path": "a.ts"}, "Replaced a.ts", True, True),
        agent.Step("run_command", {"command": "pytest -q"}, "ok", True, True),
    ]

    out = agent.digest(agent.Outcome(steps=steps))

    assert agent.DIGEST_MARKER in out
    assert out.count("a.ts") == 2          # once under read, once under edited
    assert "read: a.ts, b.ts" in out
    assert "edited: a.ts" in out
    assert "ran: pytest -q" in out
    assert agent.digest(agent.Outcome()) == ""


def test_a_declined_step_is_only_ever_declined():
    """Asked of `step.approved`, not of the tool name. An edit the user refused
    must never read as an edit that happened — the second encoding of
    write-ness that `Outcome.changed_anything` exists to prevent."""
    steps = [agent.Step("write_file", {"path": "x.ts"}, "not run", False, True)]

    out = agent.digest(agent.Outcome(steps=steps))

    assert "declined: 1 action" in out
    assert "wrote" not in out
    assert "x.ts" not in out


def test_the_digest_marks_a_read_that_did_not_finish():
    """The most actionable line in it: "this file has been seen" and "the first
    210 lines of it have" are different things for the next run to inherit. Both
    facts are asked of the result and the arguments, never read back out of the
    notice that formatted them in."""
    cut = "BODY\n" + tools.TRUNCATION_NOTICE
    steps = [agent.Step("read_file", {"path": "page.tsx"}, cut)]

    out = agent.digest(agent.Outcome(steps=steps))

    assert "page.tsx (cut short)" in out


def test_a_failed_step_carries_one_line_of_why():
    """The discipline `stopped_because` keeps against `stopped_detail`: a trail
    carries the headline, not the provider's paragraph."""
    steps = [
        agent.Step(
            "edit_file", {"path": "types.ts"}, "ERROR: the text was not found\nand a\nlot\nmore"
        )
    ]

    out = agent.digest(agent.Outcome(steps=steps))

    assert "failed: edit_file types.ts" in out
    assert "the text was not found" in out
    assert "lot" not in out


def test_the_digest_is_bounded_because_the_briefing_is():
    """1,200 characters of a 6,000-character budget. A trail that filled it
    would push out the conversation it is meant to accompany."""
    steps = [
        agent.Step("read_file", {"path": f"src/module_{n}_with_a_long_name.ts"}, f"BODY{n}")
        for n in range(300)
    ]

    out = agent.digest(agent.Outcome(steps=steps))

    assert len(out) <= agent.MAX_DIGEST_CHARS + len(agent.DIGEST_MARKER) + 40
    assert "more" in out          # the count, rather than a silent cut
