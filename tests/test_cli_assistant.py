"""Tests for the assistant subcommands: ask, activity, remember, start.

These cover the CLI's own decisions — what exits non-zero, what degrades to a
warning, what reaches the model — rather than the modules underneath, which are
tested in test_memory / test_activity / test_chat_and_context.
"""
from __future__ import annotations

import sys

from unittest import mock

import pytest

from majordomo import activity, cli, memory
from majordomo.llm import Completion, LLMError, MissingApiKey


def run(*argv):
    cli.main(list(argv))


# ---------------------------------------------------------------------------
# mj remember
# ---------------------------------------------------------------------------


def test_remember_writes_and_lists(capsys):
    run("remember", "Builds", "for", "Windows", "first", "--type", "preference")
    assert "Remembered as" in capsys.readouterr().out

    run("remember")
    out = capsys.readouterr().out
    assert "preference" in out and "Builds for Windows first" in out


def test_remember_joins_multiple_words():
    run("remember", "Prefers", "concise", "answers")
    assert memory.read_all()[0].description == "Prefers concise answers"


def test_a_near_duplicate_is_refused_when_nobody_can_answer(capsys):
    """Piped or scripted, there is no one to ask, so it must not write blind."""
    run("remember", "Builds for Windows first, cross-platform later")
    with pytest.raises(SystemExit) as exit_info:
        run("remember", "He builds for Windows first; cross-platform later")

    assert exit_info.value.code == 1
    assert "--update" in capsys.readouterr().err
    assert len(memory.read_all()) == 1


def duplicate_answering(reply, monkeypatch):
    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)
    monkeypatch.setattr("builtins.input", lambda _: reply)


def test_a_near_duplicate_offers_to_update_it(monkeypatch):
    """The paraphrase that started this: 'med-dark roast' vs 'medium-dark
    roasted' shared only two literal words and sailed through."""
    run("remember", "I like med-dark roast coffee")
    duplicate_answering("u", monkeypatch)

    run("remember", "I prefer my coffee medium-dark roasted")

    remaining = memory.read_all()
    assert len(remaining) == 1
    assert remaining[0].description == "I prefer my coffee medium-dark roasted"


def test_you_can_keep_both(monkeypatch):
    run("remember", "I like med-dark roast coffee")
    duplicate_answering("k", monkeypatch)

    run("remember", "I prefer my coffee medium-dark roasted")
    assert len(memory.read_all()) == 2


def test_cancelling_writes_nothing(monkeypatch):
    run("remember", "I like med-dark roast coffee")
    duplicate_answering("c", monkeypatch)

    with pytest.raises(SystemExit):
        run("remember", "I prefer my coffee medium-dark roasted")
    assert len(memory.read_all()) == 1


def test_a_different_fact_on_the_same_topic_is_not_flagged():
    """The reason this asks instead of refusing: overlap cannot tell a
    restatement from a contradiction, so the check must not be a verdict."""
    run("remember", "Builds for Windows first")
    run("remember", "Tests on Linux CI")

    assert len(memory.read_all()) == 2


def test_force_keeps_both(capsys):
    run("remember", "Builds for Windows first, cross-platform later")
    run("remember", "He builds for Windows first; cross-platform later", "--force")
    assert len(memory.read_all()) == 2


def test_update_replaces_in_place():
    run("remember", "Builds for Windows first")
    name = memory.read_all()[0].name
    run("remember", "Now builds for Linux first", "--update", name)

    remaining = memory.read_all()
    assert len(remaining) == 1
    assert remaining[0].description == "Now builds for Linux first"


def test_forget_removes_it(capsys):
    run("remember", "A passing thought")
    name = memory.read_all()[0].name

    run("remember", "--forget", name)
    assert "Forgot" in capsys.readouterr().out
    assert memory.read_all() == []


def test_update_with_an_unknown_name_exits_one(capsys):
    """A typo would otherwise create the duplicate this flag exists to avoid."""
    run("remember", "Builds for Windows first")
    with pytest.raises(SystemExit) as exit_info:
        run("remember", "Now builds for Linux", "--update", "typo-in-the-name")

    assert exit_info.value.code == 1
    assert "no memory named" in capsys.readouterr().err
    assert len(memory.read_all()) == 1


def test_update_with_no_text_exits_one(capsys):
    """Silently listing here would look like the update succeeded."""
    run("remember", "Builds for Windows first")
    name = memory.read_all()[0].name

    with pytest.raises(SystemExit) as exit_info:
        run("remember", "--update", name)

    assert exit_info.value.code == 1
    assert "needs the replacement text" in capsys.readouterr().err


def test_forget_an_unknown_name_exits_one(capsys):
    with pytest.raises(SystemExit) as exit_info:
        run("remember", "--forget", "never-existed")

    assert exit_info.value.code == 1
    assert "no memory named" in capsys.readouterr().err


def test_a_refused_write_exits_one(capsys):
    with pytest.raises(SystemExit) as exit_info:
        run("remember", "my key is sk-abcdefghijklmnop1234567890")

    assert exit_info.value.code == 1
    assert "credential" in capsys.readouterr().err


def test_empty_store_says_how_to_start(capsys):
    run("remember")
    assert "Nothing remembered yet" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# mj activity
# ---------------------------------------------------------------------------


def seed():
    activity.append_events(
        [
            activity.ActivityEvent(
                "u1", "pr", "2026-08-28T10:00:00Z", "nav/majordomo", "A pull request", "u1"
            )
        ]
    )


def test_activity_prints_the_cache(capsys):
    seed()
    run("activity")
    out = capsys.readouterr().out
    assert "A pull request" in out
    assert "Cache newest entry: 2026-08-28" in out


def test_days_zero_is_not_swallowed_by_the_default(capsys):
    """`args.days or config...` makes 0 mean 90 — a legitimate 'just today'."""
    activity.append_events(
        [
            activity.ActivityEvent(
                "old", "pr", "2026-01-02T10:00:00Z", "nav/majordomo", "Ancient", "old"
            )
        ]
    )
    run("activity", "--days", "0")
    assert "No recorded activity in the last 0 days" in capsys.readouterr().out


def test_a_partial_refresh_reports_both_the_count_and_the_gap(capsys):
    with mock.patch.object(
        activity,
        "refresh",
        return_value=activity.RefreshResult(fetched=2, added=2, error="commits: 403"),
    ):
        run("activity", "--refresh")

    err = capsys.readouterr().err
    assert "Fetched 2, 2 new." in err      # what we did get
    assert "403" in err                    # and that it is incomplete


def test_activity_on_an_empty_cache_suggests_refresh(capsys):
    run("activity")
    out = capsys.readouterr().out
    assert "No recorded activity" in out
    assert "--refresh" in out


def test_refresh_failure_warns_but_still_prints(capsys):
    """A GitHub outage costs freshness, not the answer."""
    seed()
    with mock.patch.object(
        activity, "refresh", return_value=activity.RefreshResult(error="no token")
    ):
        run("activity", "--refresh")

    captured = capsys.readouterr()
    assert "could not refresh" in captured.err
    assert "A pull request" in captured.out


def test_refresh_reports_what_it_added(capsys):
    with mock.patch.object(
        activity, "refresh", return_value=activity.RefreshResult(fetched=7, added=3)
    ):
        run("activity", "--refresh")

    assert "Fetched 7, 3 new." in capsys.readouterr().err


# ---------------------------------------------------------------------------
# mj ask
# ---------------------------------------------------------------------------


def test_ask_sends_context_and_prints_the_reply(capsys):
    run("remember", "Builds for Windows first")
    seed()

    with mock.patch("majordomo.llm.complete_detailed", return_value=Completion(text="You built things.")) as called:
        run("ask", "what", "have", "I", "been", "doing?", "--no-refresh")

    messages = called.call_args[0][0]
    assert messages[0]["role"] == "system"
    # the question is last, and the context precedes it
    assert messages[-1]["content"].rstrip().endswith("what have I been doing?")
    assert "Windows first" in messages[-1]["content"]
    assert "A pull request" in messages[-1]["content"]
    assert "You built things." in capsys.readouterr().out


def test_ask_uses_the_chat_model_not_the_fuser():
    with mock.patch("majordomo.llm.complete_detailed", return_value=Completion(text="ok")) as called:
        run("ask", "anything", "--no-refresh")

    from majordomo import config as config_module

    assert called.call_args[0][2] == config_module.build(
        config_module.DEFAULTS
    ).brain.chat_model


def test_ask_works_with_no_context_at_all(capsys):
    """General chat is a byproduct of the same path and must not need context."""
    with mock.patch("majordomo.llm.complete_detailed", return_value=Completion(text="A light roast is milder.")):
        run("ask", "difference", "between", "light", "and", "dark", "roast?", "--no-refresh")

    assert "milder" in capsys.readouterr().out


def test_ask_exits_one_on_a_missing_key(capsys):
    with mock.patch("majordomo.llm.complete_detailed", side_effect=MissingApiKey("set OPENROUTER_API_KEY")):
        with pytest.raises(SystemExit) as exit_info:
            run("ask", "anything", "--no-refresh")

    assert exit_info.value.code == 1
    assert "OPENROUTER_API_KEY" in capsys.readouterr().err


def test_ask_exits_one_on_a_model_failure(capsys):
    with mock.patch("majordomo.llm.complete_detailed", side_effect=LLMError("503")):
        with pytest.raises(SystemExit) as exit_info:
            run("ask", "anything", "--no-refresh")

    assert exit_info.value.code == 1
    assert "503" in capsys.readouterr().err


def test_ask_refreshes_a_stale_cache_by_default():
    with mock.patch.object(activity, "is_stale", return_value=True), mock.patch.object(
        activity, "refresh", return_value=activity.RefreshResult()
    ) as refreshed, mock.patch("majordomo.llm.complete_detailed", return_value=Completion(text="ok")):
        run("ask", "anything")

    assert refreshed.called


def test_no_refresh_leaves_the_cache_alone():
    with mock.patch.object(activity, "refresh") as refreshed, mock.patch(
        "majordomo.llm.complete_detailed", return_value=Completion(text="ok")
    ):
        run("ask", "anything", "--no-refresh")

    assert not refreshed.called


def test_explain_reports_what_was_loaded(capsys):
    run("remember", "Builds for Windows first")
    with mock.patch("majordomo.llm.complete_detailed", return_value=Completion(text="ok")):
        run("ask", "windows", "--no-refresh", "--explain")

    assert "memories indexed" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# mj start
# ---------------------------------------------------------------------------


def test_start_dry_run_creates_nothing(tmp_path, capsys, monkeypatch):
    config = tmp_path / "config.yml"
    config.write_text(f"scaffold:\n  root: {tmp_path.as_posix()}/projects\n", encoding="utf-8")

    run("--config", str(config), "start", "a", "JSON", "differ", "--dry-run")

    assert "Would create" in capsys.readouterr().out
    assert not (tmp_path / "projects").exists()


def test_start_exits_one_when_the_target_is_occupied(tmp_path, capsys):
    projects = tmp_path / "projects" / "a-json-differ"
    projects.mkdir(parents=True)
    (projects / "existing.txt").write_text("x", encoding="utf-8")

    config = tmp_path / "config.yml"
    config.write_text(f"scaffold:\n  root: {tmp_path.as_posix()}/projects\n", encoding="utf-8")

    with pytest.raises(SystemExit) as exit_info:
        run("--config", str(config), "start", "a", "JSON", "differ")

    assert exit_info.value.code == 1
    assert "not empty" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# mj do / mj review
# ---------------------------------------------------------------------------


def test_do_turns_a_missing_key_into_an_error_not_a_traceback(capsys, tmp_path):
    """Found by running it: agent.run swallows LLMError so a half-finished task
    keeps its trail, but MissingApiKey went straight through as a traceback."""
    from majordomo.llm import MissingApiKey

    with mock.patch(
        "majordomo.agent.run", side_effect=MissingApiKey("Set the OPENROUTER_API_KEY")
    ):
        with pytest.raises(SystemExit) as exit_info:
            run("do", "something", "-C", str(tmp_path))

    assert exit_info.value.code == 1
    assert "OPENROUTER_API_KEY" in capsys.readouterr().err


def test_do_with_no_task_exits_one(capsys, tmp_path):
    with pytest.raises(SystemExit):
        run("do", "   ", "-C", str(tmp_path))
    assert "do what?" in capsys.readouterr().err


def test_do_reports_declined_actions(capsys, tmp_path):
    from majordomo import agent

    outcome = agent.Outcome(
        answer="I did not change it.",
        steps=[agent.Step("write_file", {}, "declined", approved=False)],
    )
    with mock.patch("majordomo.agent.run", return_value=outcome):
        run("do", "write", "something", "-C", str(tmp_path))

    captured = capsys.readouterr()
    assert "I did not change it." in captured.out
    assert "1 action(s) declined" in captured.err


def test_yes_warns_that_it_skips_every_prompt(capsys, tmp_path):
    from majordomo import agent

    with mock.patch("majordomo.agent.run", return_value=agent.Outcome(answer="ok")) as ran:
        run("do", "something", "--yes", "-C", str(tmp_path))

    # No longer `always_allow`: --yes still refuses to post to GitHub
    # unattended, so the confirmer has one exception in it.
    assert ran.call_args.kwargs["confirm"] is cli._approve_everything
    err = capsys.readouterr().err
    assert "approves every write" in err
    assert "GitHub still needs a terminal" in err


def test_yes_approves_local_writes_without_asking(tmp_path):
    """The thing --yes is for, unchanged."""
    for name, arguments in (
        ("write_file", {"path": "x", "content": "y"}),
        ("edit_file", {"path": "x", "old": "a", "new": "b"}),
        ("run_command", {"command": "pytest"}),
        ("git", {"args": ["commit", "-m", "x"]}),
    ):
        assert cli._approve_everything(name, arguments) is True


def test_yes_does_not_post_to_github_unattended(capsys, monkeypatch):
    """The hole --yes opened once `github` existed.

    `confirm_action`'s non-interactive branch actively recommends --yes, so the
    scheduled and piped paths are the likeliest to carry it — and a comment goes
    out under your name and cannot be withdrawn. A flat refusal rather than a
    prompt, the same shape as the credential denylist.
    """
    monkeypatch.setattr(cli, "stdin_is_interactive", lambda: False)

    assert cli._approve_everything("github", {"args": ["pr", "create", "--title", "x"]}) is False
    assert "cannot be withdrawn" in capsys.readouterr().err

    # Reads are unaffected — they were never gated in the first place.
    assert cli._approve_everything("github", {"args": ["pr", "view", "12"]}) is True


def test_yes_still_posts_when_someone_is_watching(monkeypatch):
    monkeypatch.setattr(cli, "stdin_is_interactive", lambda: True)
    assert cli._approve_everything("github", {"args": ["pr", "comment", "-b", "hi"]}) is True


def test_review_opens_claude_code_in_the_repo(tmp_path):
    """Majordomo cannot read code; it opens the reviewer you already have."""
    with mock.patch("majordomo.resume.spawn_detached") as spawned:
        run("review", str(tmp_path))

    argv, kwargs = spawned.call_args
    assert argv[0] == ["claude", "/code-review"]
    assert kwargs["cwd"] == str(tmp_path.resolve())


def test_review_of_a_missing_directory_exits_one(capsys, tmp_path):
    with pytest.raises(SystemExit):
        run("review", str(tmp_path / "nope"))
    assert "no directory" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# The edit preview
# ---------------------------------------------------------------------------


def test_the_preview_reaches_the_prompt(capsys, monkeypatch):
    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)
    monkeypatch.setattr("builtins.input", lambda _: "n")

    cli.confirm_action(
        "edit_file",
        {"path": "adder.py", "old": "def add():\n    pass\n",
         "new": "def add():\n    pass\n\ndef sub():\n    pass\n"},
    )

    assert "+ def sub():" in capsys.readouterr().out


def test_do_refuses_a_directory_that_does_not_exist(capsys, tmp_path):
    """write_file creates parents, so an unvalidated -C typo would silently
    build a whole tree in the wrong place rather than erroring."""
    with pytest.raises(SystemExit) as exit_info:
        run("do", "say hello", "-C", str(tmp_path / "typo"))

    assert exit_info.value.code == 1
    assert "no directory" in capsys.readouterr().err


def test_do_refuses_a_file_as_the_project_root(capsys, tmp_path):
    target = tmp_path / "notes.md"
    target.write_text("x", encoding="utf-8")

    with pytest.raises(SystemExit):
        run("do", "say hello", "-C", str(target))
    assert "no directory" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# mj config --pick
#
# `--set` works only if you already know an id to type. Nothing listed what was
# available, what it cost, whether it did tool calling, or when it was due to be
# withdrawn — while the registry publishes all four.
#
# Driven by patching `keys.choose` to return an index rather than by scripting
# keystrokes, which is the pattern `pick_conversation`'s tests established: the
# picker's own key handling is tested in test_asr_and_keys.py, and what matters
# here is what the chosen index *does*.
# ---------------------------------------------------------------------------


CATALOGUE = {
    "vendor/current:free": {"context": 256_000, "prompt": 0.0, "completion": 0.0,
                            "tools": True, "text": True},
    "vendor/roomy:free": {"context": 1_000_000, "prompt": 0.0, "completion": 0.0,
                          "tools": True, "text": True},
    "vendor/small:free": {"context": 8_000, "prompt": 0.0, "completion": 0.0,
                          "tools": True, "text": True},
    "vendor/no-tools:free": {"context": 512_000, "prompt": 0.0, "completion": 0.0,
                             "tools": False, "text": True},
    "vendor/paid": {"context": 512_000, "prompt": 2e-6, "completion": 1e-5,
                    "tools": True, "text": True},
    "vendor/sings": {"context": 512_000, "prompt": 0.0, "completion": 0.0,
                     "tools": True, "text": False},
    "vendor/expiring:free": {"context": 262_000, "prompt": 0.0, "completion": 0.0,
                             "tools": True, "text": True,
                             "expires": "2099-01-01"},
}


def _picking(
    monkeypatch,
    tmp_path,
    index,
    role="agent",
    extra=(),
    catalogue=None,
    ids=None,
    verdict="",
    brain=None,
    health=True,
):
    """Run `mj config --pick ROLE` with the registry stubbed and a chosen index.

    ``index`` may be a list, for the rounds a rejected pick now causes: each
    call to ``choose`` takes the next one, and the last repeats.

    ``ids`` is the *bare* listing, for a provider that publishes names and no
    capabilities — pass ``catalogue={}`` with it, since that is the condition
    the picker branches on. ``verdict`` is what the verification request would
    have said; empty means the model did the job.
    """
    import yaml
    from majordomo import keys, limits as limits_mod, llm as llm_mod

    target = tmp_path / "config.yml"
    target.write_text(
        yaml.safe_dump({"brain": brain or {"agent_model": "vendor/current:free"}}),
        encoding="utf-8",
    )
    asked = []
    monkeypatch.setattr(
        limits_mod,
        "catalogue",
        lambda base_url="", *_a, **_k: (
            asked.append(("catalogue", base_url)) or dict(
                CATALOGUE if catalogue is None else catalogue
            )
        ),
    )
    monkeypatch.setattr(
        limits_mod,
        "model_ids",
        lambda base_url="", *_a, **_k: (
            asked.append(("model_ids", base_url)) or list(ids or [])
        ),
    )
    # Health is a separate request for the one chosen model; green unless a
    # test says otherwise.
    monkeypatch.setattr(limits_mod, "endpoint_health", lambda *_a, **_k: health)
    # And the verification is a real model call, so it is a seam for the same
    # reason health is: green unless a test is about it being otherwise.
    verified = []
    monkeypatch.setattr(
        llm_mod,
        "verify_model",
        lambda _brain, _leg, model, want_tools: (
            verified.append((model, want_tools)) or verdict
        ),
    )
    offered = {}
    rounds = list(index) if isinstance(index, list) else [index]

    def choose(prompt, options, stream=None):
        offered["prompt"] = prompt
        offered["options"] = options
        offered.setdefault("rounds", []).append(list(options))
        return rounds[min(len(offered["rounds"]) - 1, len(rounds) - 1)]

    monkeypatch.setattr(keys, "choose", choose)
    # The guard that makes `--pick` safe for scripts is the guard that keeps a
    # test harness out — the `--resume` picker shipped broken for exactly this
    # reason, so these tests patch it the way that test does.
    monkeypatch.setattr(cli, "stdin_is_interactive", lambda: True)
    run("--config", str(target), "config", "--pick", role, *extra)
    offered["after"] = yaml.safe_load(target.read_text(encoding="utf-8"))["brain"]
    offered["asked"] = asked
    offered["verified"] = verified
    return offered


def test_the_current_model_is_offered_first_so_enter_changes_nothing(
    monkeypatch, tmp_path, capsys
):
    """`keys.choose` starts on index 0 and Enter is the easiest key there is, so
    whatever leads is what a mis-keystroke picks. Sorting by context would put
    `thinkingmachines/inkling:free` there — which answers 403, and which this
    project has already been caught by."""
    offered = _picking(monkeypatch, tmp_path, 0)

    assert offered["options"][0].startswith("vendor/current:free")
    assert "(current)" in offered["options"][0]
    assert offered["after"]["agent_model"] == "vendor/current:free"
    assert "already" in capsys.readouterr().out


def test_choosing_another_model_writes_it(monkeypatch, tmp_path, capsys):
    offered = _picking(monkeypatch, tmp_path, 1)

    assert offered["after"]["agent_model"] == "vendor/roomy:free"
    assert "vendor/roomy:free" in capsys.readouterr().out


def test_cancelling_writes_nothing(monkeypatch, tmp_path, capsys):
    offered = _picking(monkeypatch, tmp_path, None)

    assert offered["after"]["agent_model"] == "vendor/current:free"
    assert "nothing changed" in capsys.readouterr().out


def test_the_agent_role_is_offered_only_tool_calling_models(monkeypatch, tmp_path):
    """A model without tool calling cannot do anything at all as the agent,
    which is worth preventing at the point of choosing rather than discovering
    mid-task."""
    offered = _picking(monkeypatch, tmp_path, 0)

    assert not any("no-tools" in label for label in offered["options"])


def test_the_reducer_is_offered_only_long_context_models(monkeypatch, tmp_path):
    """It exists *because* a payload was too big, so a small window is the one
    disqualifying property."""
    offered = _picking(monkeypatch, tmp_path, 0, role="reducer")

    assert not any("vendor/small" in label for label in offered["options"])
    # And it does not demand tool calling, which the reducer never uses.
    assert any("no-tools" in label for label in offered["options"])


def test_a_model_that_answers_in_audio_is_not_a_candidate(monkeypatch, tmp_path):
    """`mj config --pick chat` offered `google/lyria-3-clip-preview` — a music
    generator — because it publishes no price and so looked free."""
    offered = _picking(monkeypatch, tmp_path, 0)

    assert not any("sings" in label for label in offered["options"])


def test_paid_models_are_withheld_until_asked_for(monkeypatch, tmp_path):
    """Every shipped default is a `:free` id, and 399 entries in a window with
    no search is not a real interface."""
    free_only = _picking(monkeypatch, tmp_path, 0)
    assert not any("vendor/paid" in label for label in free_only["options"])

    with_paid = _picking(monkeypatch, tmp_path, 0, extra=("--all",))
    assert any("vendor/paid" in label for label in with_paid["options"])


def test_a_price_is_shown_per_million_tokens(monkeypatch, tmp_path):
    """Per-token decimal strings are six leading zeros of nothing anyone can
    read."""
    offered = _picking(monkeypatch, tmp_path, 0, extra=("--all",))
    paid = next(l for l in offered["options"] if "vendor/paid" in l)

    assert "$2.00/$10.00 per M" in paid
    assert any("free" in label for label in offered["options"])


def test_every_label_fits_a_narrow_terminal_and_encodes_as_cp1252(
    monkeypatch, tmp_path
):
    """`choose` truncates at the terminal width and writes straight to the
    stream, so there is nothing to catch a UnicodeEncodeError — and a default
    Windows console is cp1252."""
    offered = _picking(monkeypatch, tmp_path, 0, extra=("--all",))

    for label in offered["options"]:
        assert len(label) <= 74, label
        label.encode("cp1252")
    offered["prompt"].encode("cp1252")


def test_an_expiring_model_says_so_briefly(monkeypatch, tmp_path):
    offered = _picking(monkeypatch, tmp_path, 0, extra=("--all",))
    expiring = next(l for l in offered["options"] if "expiring" in l)

    assert "expires" in expiring
    # Not `_expiry_note`'s 48-character form, which would eat the row.
    assert "may stop answering" not in expiring


def test_a_dead_endpoint_is_refused_before_it_is_written(monkeypatch, tmp_path, capsys):
    """The `nemotron-3-super-120b-a12b` case: free, no expiry, 262,144 context,
    and `404 Not found for account` because every endpoint reports status -5. It
    sat in the shipped defaults for weeks."""
    from majordomo import limits as limits_mod

    import yaml
    target = tmp_path / "config.yml"
    target.write_text(
        yaml.safe_dump({"brain": {"agent_model": "vendor/current:free"}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(limits_mod, "catalogue", lambda *_a, **_k: dict(CATALOGUE))
    monkeypatch.setattr(limits_mod, "endpoint_health", lambda *_a, **_k: False)
    from majordomo import keys
    monkeypatch.setattr(keys, "choose", lambda *_a, **_k: 1)
    monkeypatch.setattr(cli, "stdin_is_interactive", lambda: True)

    run("--config", str(target), "config", "--pick", "agent")

    after = yaml.safe_load(target.read_text(encoding="utf-8"))["brain"]
    assert after["agent_model"] == "vendor/current:free"
    assert "nothing is serving it" in capsys.readouterr().out


def test_an_unknown_endpoint_health_does_not_block_a_choice(monkeypatch, tmp_path):
    """None means "cannot ask", and an unanswerable question must not stop
    someone choosing."""
    from majordomo import limits as limits_mod

    monkeypatch.setattr(limits_mod, "endpoint_health", lambda *_a, **_k: None)
    offered = _picking(monkeypatch, tmp_path, 1)

    assert offered["after"]["agent_model"] == "vendor/roomy:free"


def test_a_provider_with_no_registry_says_so_and_points_at_set(
    monkeypatch, tmp_path, capsys
):
    from majordomo import limits as limits_mod

    monkeypatch.setattr(limits_mod, "catalogue", lambda *_a, **_k: {})
    import yaml
    target = tmp_path / "config.yml"
    target.write_text(yaml.safe_dump({"brain": {}}), encoding="utf-8")

    run("--config", str(target), "config", "--pick", "agent")

    out = capsys.readouterr().out
    assert "No model registry" in out
    assert "--set brain.agent_model" in out


def test_pick_refuses_rather_than_dumping_the_list_to_a_pipe(
    monkeypatch, tmp_path, capsys
):
    """`keys.choose`'s no-raw-reads fallback prints the list *unwindowed* — fine
    for 17 free models, 399 lines with `--all`. And this guard is the one that
    kept the `--resume` picker's crash invisible for a release, so it gets a
    test of its own rather than only being patched around."""
    import yaml
    from majordomo import keys, limits as limits_mod

    target = tmp_path / "config.yml"
    target.write_text(yaml.safe_dump({"brain": {}}), encoding="utf-8")
    monkeypatch.setattr(limits_mod, "catalogue", lambda *_a, **_k: dict(CATALOGUE))
    monkeypatch.setattr(cli, "stdin_is_interactive", lambda: False)
    monkeypatch.setattr(
        keys, "choose", lambda *_a, **_k: pytest.fail("should not open a picker")
    )

    run("--config", str(target), "config", "--pick", "agent")

    out = capsys.readouterr().out
    assert "needs a terminal" in out
    assert "--set brain.agent_model" in out


def test_an_unknown_role_is_rejected_with_the_real_list(capsys):
    with pytest.raises(SystemExit):
        run("config", "--pick", "nonsense")

    assert "agent" in capsys.readouterr().err


def test_the_role_needs_cover_every_role():
    """Two tables over one set of keys — the derived-not-duplicated discipline
    without widening the tuple, which would break all three unpack sites."""
    from majordomo import config as config_module

    labels = {label for label, _f, _p in config_module.MODEL_ROLES}
    assert set(config_module.ROLE_NEEDS) == labels


def test_do_says_so_when_the_root_is_your_home_directory(capsys, tmp_path, monkeypatch):
    """`mj do -C ~` used to warn about nothing, while the REPL's directory
    question is the same decision. One predicate, both entry points — the
    asymmetry `chat.is_home` exists to close.
    """
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))

    with mock.patch("majordomo.agent.run", side_effect=SystemExit(0)):
        with pytest.raises(SystemExit):
            run("do", "say hello", "-C", str(tmp_path))

    assert "home directory" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# mj mic
# ---------------------------------------------------------------------------


def measured(**overrides):
    base = {
        "threshold": 200.0, "min": 10.0, "p10": 30.0, "p50": 400.0,
        "p90": 900.0, "max": 2000.0, "quiet_fraction": 0.3,
        "longest_quiet_ms": 600, "stops_at_ms": 1800,
    }
    base.update(overrides)
    return base


def test_mic_says_nothing_is_wrong_when_nothing_is(capsys):
    with mock.patch("majordomo.asr.measure", return_value=measured()):
        run("mic")
    assert "healthy" in capsys.readouterr().out


def test_mic_spots_a_threshold_above_your_voice(capsys):
    """The reported symptom: recording stopped after exactly the trailing pause
    however you spoke, because nothing ever cleared the threshold."""
    with mock.patch("majordomo.asr.measure", return_value=measured(threshold=1500.0)):
        run("mic")

    out = capsys.readouterr().out
    assert "cut you off" in out
    assert "silence_rms: 164" in out          # between the pauses and the speech


def test_mic_spots_a_threshold_below_the_room(capsys):
    with mock.patch("majordomo.asr.measure", return_value=measured(threshold=5.0)):
        run("mic")

    out = capsys.readouterr().out
    assert "never stop" in out
    assert "silence_rms:" in out


def test_mic_does_not_invent_a_number_when_nobody_spoke(capsys):
    """Suggesting a threshold from room tone alone is how you get told to set
    one below your own noise floor."""
    flat = measured(p10=30.0, p50=35.0, p90=45.0, max=90.0, threshold=250.0)
    with mock.patch("majordomo.asr.measure", return_value=flat):
        run("mic")

    out = capsys.readouterr().out
    assert "Nothing here looks like speech" in out
    assert "silence_rms:" not in out


def test_mic_reports_a_missing_microphone_and_exits_one(capsys):
    from majordomo import asr

    with mock.patch("majordomo.asr.measure", side_effect=asr.MicrophoneUnavailable("no mic")):
        with pytest.raises(SystemExit) as exit_info:
            run("mic")

    assert exit_info.value.code == 1
    assert "no mic" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# mj config
# ---------------------------------------------------------------------------


def test_config_shows_every_role_and_what_it_is_for(capsys):
    """The models were always config, but nothing said so — they were only
    visible by reading config.py."""
    run("config")
    out = capsys.readouterr().out

    for role in ("worker", "fuser", "reducer", "chat", "agent", "fallback"):
        assert role in out
    assert "write the spoken briefing" in out      # not just the role names
    assert "https://openrouter.ai/api/v1" in out


def test_config_says_whether_the_key_is_set(capsys, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    run("config")
    assert "NOT SET" in capsys.readouterr().out


def test_config_init_writes_the_annotated_example(capsys, tmp_path):
    target = tmp_path / "nested" / "config.yml"

    run("--config", str(target), "config", "--init")

    assert "fuser_model" in target.read_text(encoding="utf-8")
    assert "Wrote" in capsys.readouterr().out


def test_config_init_refuses_to_clobber(capsys, tmp_path):
    target = tmp_path / "config.yml"
    target.write_text("brain:\n  chat_model: mine\n", encoding="utf-8")

    with pytest.raises(SystemExit) as exit_info:
        run("--config", str(target), "config", "--init")

    assert exit_info.value.code == 1
    assert "already exists" in capsys.readouterr().err
    assert "mine" in target.read_text(encoding="utf-8")


def test_config_init_force_overwrites(tmp_path):
    target = tmp_path / "config.yml"
    target.write_text("brain:\n  chat_model: mine\n", encoding="utf-8")

    run("--config", str(target), "config", "--init", "--force")

    assert "fuser_model" in target.read_text(encoding="utf-8")


def test_what_init_writes_is_loadable(tmp_path):
    """An example that does not parse is worse than no example."""
    from majordomo import config as config_module

    target = tmp_path / "config.yml"
    run("--config", str(target), "config", "--init")

    assert config_module.load(str(target)).brain.fuser_model


def test_a_non_interactive_run_says_so_instead_of_declining_everything(capsys, monkeypatch):
    """Piped, nobody can answer, so every gated call was declined and the agent
    spent its whole turn budget being told no — for no visible reason."""
    monkeypatch.setattr("sys.stdin.isatty", lambda: False, raising=False)

    with pytest.raises(SystemExit) as exit_info:
        cli.confirm_action("write_file", {"path": "a.txt", "content": "x"})

    assert exit_info.value.code == 1
    assert "--yes" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# The gate's memory, for one run
#
# Measured: eight approval prompts for two commands. `npm install`,
# `timeout 60 npm install` twice, `npm install --legacy-peer-deps`, then
# `npm run build` four times. Approving one `npm install` covered nothing, and a
# command the user had already refused was asked about again from scratch.
#
# `a` answers five of those eight, and auto-declining answers two. The
# cheap-sounding half is the smaller half.
# ---------------------------------------------------------------------------


def _gate(monkeypatch, *answers):
    """A `Gate` wired to a terminal that types `answers` in order.

    Returns the gate and the list of prompts it put up, because the prompt that
    does *not* happen is what most of these tests are about.
    """
    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)
    typed = iter(answers)
    asked = []

    def fake_input(prompt):
        asked.append(prompt)
        return next(typed)

    monkeypatch.setattr("builtins.input", fake_input)
    return cli.Gate(), asked


def _ran(gate, command):
    return gate("run_command", {"command": command})


def test_stopping_the_wait_does_not_stop_the_conversation(monkeypatch):
    """Measured before the guard: Ctrl+C here escaped `_run_command` before the
    kill, so the process tree survived holding the pipes, and nothing upstream
    caught it either -- a `mj chat` run lost its outcome, its report and both
    turns after the user had already spent approvals on it. `read_line` states
    the rule: "stop listening" must not mean "goodbye"."""

    def interrupted(_prompt):
        raise KeyboardInterrupt

    monkeypatch.setattr("builtins.input", interrupted)

    assert cli._asked_at_the_terminal("still running after 1s — keep waiting? ") is False


def test_a_killed_command_is_killed_by_the_code_that_knows_how(monkeypatch, tmp_path):
    """The half that mattered: a decline, however it was typed, has to come back
    as `False` so `tools` reaches its own kill path."""
    from majordomo import tools

    def interrupted(_prompt):
        raise KeyboardInterrupt

    monkeypatch.setattr("builtins.input", interrupted)
    sleeper = f'"{sys.executable}" -c "import time; time.sleep(30)"'

    out = tools.command_runner(1, cli._asked_at_the_terminal)(tmp_path, command=sleeper)

    assert "exceeded 1s and was stopped by majordomo" in out


def test_a_piped_chat_is_not_asked_whether_to_keep_waiting(monkeypatch):
    """`cmd_do` guards this with `stdin_is_interactive()` and says why -- a pipe
    has nobody to ask. `chat` used to pass it unconditionally, and there
    `terminal.ask` would have read the next line of the script as the answer to
    a question nobody wrote it for, consuming that message."""
    monkeypatch.setattr("sys.stdin.isatty", lambda: False, raising=False)

    assert cli.terminal().keep_waiting is None

    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)

    # The same function `mj do` passes, so the two paths cannot disagree about
    # the identical call.
    assert cli.terminal().keep_waiting is cli._asked_at_the_terminal


def test_an_always_does_not_follow_the_program_out_of_the_directory(monkeypatch):
    """The gate counted an unseen *program* and exempted an unseen *location*.
    `npm run` is arbitrary code, and a different directory is a different
    `package.json` outside the project."""
    gate, asked = _gate(monkeypatch, "a", "n")

    assert _ran(gate, "cd app && npm install") is True
    assert _ran(gate, "cd app && npm run build") is True
    assert len(asked) == 1

    assert _ran(gate, r"cd C:\\elsewhere && npm run whatever") is False
    assert len(asked) == 2


def test_always_covers_the_program_for_the_rest_of_the_run(monkeypatch):
    """One `a` on `npm install`, and the two commands the measured run was asked
    about separately go through without a prompt."""
    gate, asked = _gate(monkeypatch, "a")

    assert _ran(gate, "npm install") is True
    assert _ran(gate, "npm install --legacy-peer-deps") is True
    assert _ran(gate, "npm run build") is True

    assert len(asked) == 1, f"asked {len(asked)} times, not once: {asked}"


def test_always_is_keyed_on_the_program_and_not_on_cd(monkeypatch):
    """Every one of the eight measured commands began `cd escalation-timer &&`,
    because the agent was rooted above the project. Keyed on the first word,
    this would have been an `a` on `cd`, which is most of a shell."""
    gate, asked = _gate(monkeypatch, "a", "n")

    assert _ran(gate, "cd app && npm install") is True
    assert _ran(gate, "cd app && npm test") is True
    # `dir` is a different program, so it is still shown and confirmed.
    assert _ran(gate, "cd app && dir") is False
    assert len(asked) == 2


def test_always_never_covers_a_line_that_runs_more_than_one_thing(monkeypatch):
    """The blast radius, and the only part of this that could hurt someone: an
    `a` the user gave for one program must not run a command they never read."""
    gate, asked = _gate(monkeypatch, "a", "n")

    assert _ran(gate, "npm install") is True
    assert _ran(gate, "npm install && rm -rf dist") is False

    assert len(asked) == 2
    # And it is not even offered for a chained line, because it cannot apply.
    assert "[y/N/a]" in asked[0]
    assert "[y/N]" in asked[1] and "[y/N/a]" not in asked[1]


def test_a_write_is_not_offered_an_always(monkeypatch):
    """Nothing to generalise over, and a third option that behaves exactly like
    `y` is worse than no third option."""
    gate, asked = _gate(monkeypatch, "y")

    assert gate("write_file", {"path": "a.txt", "content": "x"}) is True
    assert "[y/N]" in asked[0] and "[y/N/a]" not in asked[0]


def test_an_always_on_something_that_cannot_have_one_is_still_a_decline(monkeypatch):
    """`a` is only ever offered where it means something. Typed anywhere else it
    is an unrecognised letter, and those decline."""
    gate, _asked = _gate(monkeypatch, "a")

    assert gate("write_file", {"path": "a.txt", "content": "x"}) is False


def test_a_declined_call_is_not_asked_about_twice(capsys, monkeypatch):
    """`requires_approval` is a question about the call and never about the run,
    so the same refused command was put up again from scratch. The second
    prompt is the one that should not exist."""
    gate, asked = _gate(monkeypatch, "n")

    assert _ran(gate, "npm run build") is False
    assert _ran(gate, "npm run build") is False

    assert len(asked) == 1
    # Said rather than done silently: the user is owed the reason their agent
    # has stopped getting things.
    assert "declined already" in capsys.readouterr().out


def test_a_decline_does_not_block_anything_else(monkeypatch):
    """Matched on the exact arguments. Widening a refusal to the program would
    block commands nobody refused -- which is why this is not symmetrical with
    `a`, where the user chose to generalise."""
    gate, asked = _gate(monkeypatch, "n", "y")

    assert _ran(gate, "npm run build") is False
    assert _ran(gate, "npm run build -- --verbose") is True
    assert len(asked) == 2


def test_a_bare_enter_is_still_a_decline(monkeypatch):
    """A stray Enter should not authorise a change to your files, and that is
    unchanged by there being a third answer."""
    gate, _asked = _gate(monkeypatch, "", "q")

    assert _ran(gate, "npm install") is False
    assert _ran(gate, "npm test") is False


def test_forgetting_ends_the_grant_and_the_refusal(monkeypatch):
    """One run's worth of memory, not one conversation's: `cli.terminal()`
    builds its gate once per `mj chat` session."""
    gate, asked = _gate(monkeypatch, "a", "n", "y", "y")

    assert _ran(gate, "npm install") is True
    assert _ran(gate, "pytest") is False
    gate.forget()
    # Both answers are gone, so both commands are asked about again.
    assert _ran(gate, "npm install") is True
    assert _ran(gate, "pytest") is True
    assert len(asked) == 4


def test_the_terminal_hands_chat_a_gate_rather_than_a_bare_prompt(monkeypatch):
    """`mj chat` reaches the gate through `terminal()`, so the memory has to be
    there and not only in `mj do`."""
    assert isinstance(cli.terminal().confirm, cli.Gate)


def test_do_says_so_when_the_agent_says_nothing(capsys, tmp_path):
    """No answer, no error, exit 0 — indistinguishable from a task that needed
    no output. On stdout rather than stderr now, because it is part of the one
    report that is both shown and stored."""
    from majordomo import agent

    with mock.patch("majordomo.agent.run", return_value=agent.Outcome()):
        run("do", "something", "-C", str(tmp_path))

    assert "without saying anything" in capsys.readouterr().out


def test_ask_prints_the_command_instead_of_offering(capsys):
    """One-shot, so there is nobody to ask — and a raw marker line is not
    something the user was ever meant to see."""
    with mock.patch("majordomo.llm.complete_detailed", return_value=Completion(text="NEEDS_AGENT: review the repo")):
        run("ask", "review", "this", "repo", "--no-refresh")

    out = capsys.readouterr().out
    assert 'mj do "review the repo"' in out
    assert "NEEDS_AGENT" not in out


def test_ask_replaces_leaked_tool_markup(capsys):
    with mock.patch("majordomo.llm.complete_detailed", return_value=Completion(text="<tool_call>ls -la</tool_call>")):
        run("ask", "what", "is", "in", "that", "folder", "--no-refresh")

    out = capsys.readouterr().out
    assert "tool_call" not in out
    assert "mj do" in out


def test_ask_leaves_an_ordinary_answer_alone(capsys):
    with mock.patch("majordomo.llm.complete_detailed", return_value=Completion(text="Coffee is a matter of taste.")):
        run("ask", "coffee?", "--no-refresh")

    out = capsys.readouterr().out
    assert "Coffee is a matter of taste." in out
    assert "mj do" not in out


@pytest.mark.parametrize(
    "task,expected",
    [
        ('find the "TODO" markers', 'mj do "find the \\"TODO\\" markers"'),
        ("it's here", 'mj do "it\'s here"'),
        ("plain task", 'mj do "plain task"'),
    ],
)
def test_the_printed_command_can_actually_be_pasted(task, expected, capsys):
    """Interpolated into double quotes, any task containing one broke:
    `mj do "find the "TODO" markers"` is three arguments, not one."""
    with mock.patch(
        "majordomo.llm.complete_detailed",
        return_value=Completion(text=f"NEEDS_AGENT: {task}"),
    ):
        run("ask", "do", "it", "--no-refresh")

    assert expected in capsys.readouterr().out


def test_ask_does_not_advertise_a_chat_it_is_not_in(capsys):
    """NO_TOOLS_HERE used to say "without leaving this chat" — but `mj ask` is
    one-shot, and two different instructions in one output is worse than none."""
    with mock.patch("majordomo.llm.complete_detailed", return_value=Completion(text="<tool_call>ls</tool_call>")):
        run("ask", "what", "is", "in", "there", "--no-refresh")

    out = capsys.readouterr().out
    assert "/agent" not in out
    assert out.count("mj do") == 1


def test_ask_keeps_the_prose_that_came_with_a_leaked_block(capsys):
    reply = "Here is what I can tell you.\n\n<tool_call>ls</tool_call>"
    with mock.patch("majordomo.llm.complete_detailed", return_value=Completion(text=reply)):
        run("ask", "look", "--no-refresh")

    out = capsys.readouterr().out
    assert "Here is what I can tell you." in out
    assert "tool_call" not in out


def test_do_sends_the_providers_own_words_to_stderr(capsys, tmp_path):
    """The chat path shows the detail on screen and stores nothing; here it goes
    to stderr, because this is the scripted path and a script redirecting
    stderr to a log is exactly the reader who wants the provider's body."""
    from majordomo import agent

    outcome = agent.Outcome(
        stopped_because="the model call failed: HTTP 503: upstream is busy",
        stopped_detail='  the provider said: {"error":{"code":503}}',
    )
    with mock.patch("majordomo.agent.run", return_value=outcome):
        run("do", "anything", "-C", str(tmp_path))

    captured = capsys.readouterr()
    assert "upstream is busy" in captured.err
    assert '{"error":{"code":503}}' in captured.err
    assert '{"error"' not in captured.out        # never on the answer surface


def test_do_prints_what_the_agent_found_when_it_stops_early(capsys, tmp_path):
    """Printing only `answer` discarded work the tool had already done — a
    command was run, its output captured, and then a failure reported instead."""
    from majordomo import agent

    outcome = agent.Outcome(
        steps=[agent.Step("run_command", {}, "exit code 0\nstdout:\n412\n268\n93")],
        stopped_because="the model call failed: rate-limited",
    )
    with mock.patch("majordomo.agent.run", return_value=outcome):
        run("do", "count the lines", "-C", str(tmp_path))

    captured = capsys.readouterr()
    assert "412" in captured.out                  # you get the numbers
    assert "rate-limited" in captured.err         # and still hear why it stopped


def test_do_prefers_a_real_answer_over_a_salvaged_result(capsys, tmp_path):
    from majordomo import agent

    outcome = agent.Outcome(
        answer="There are 773 lines in total.",
        steps=[agent.Step("run_command", {}, "raw tool output")],
    )
    with mock.patch("majordomo.agent.run", return_value=outcome):
        run("do", "count", "-C", str(tmp_path))

    out = capsys.readouterr().out
    assert "773 lines" in out
    assert "raw tool output" not in out


def test_the_quoting_caveat_appears_only_when_it_applies(capsys):
    """A caveat on every command would be ignored by the time it mattered."""
    with mock.patch("majordomo.llm.complete_detailed", return_value=Completion(text="NEEDS_AGENT: plain task")):
        run("ask", "do", "it", "--no-refresh")
    assert "cmd.exe" not in capsys.readouterr().out

    with mock.patch(
        "majordomo.llm.complete_detailed",
        return_value=Completion(text='NEEDS_AGENT: find the "TODO" markers'),
    ):
        run("ask", "do", "it", "--no-refresh")
    assert "cmd.exe" in capsys.readouterr().out


def test_single_quotes_are_never_used(capsys):
    """Correct in bash and PowerShell, and wrong in cmd.exe, which has no
    single-quote syntax and passes them through literally."""
    from majordomo import cli as cli_mod

    quoted = cli_mod._shell_quote('find the "TODO" markers')
    assert not quoted.startswith("'")
    assert quoted.startswith('"') and quoted.endswith('"')


def test_the_stop_reason_is_not_said_twice(capsys, tmp_path):
    """With nothing to salvage the report *is* the stop message, and printing
    it on both streams reads as two separate problems."""
    from majordomo import agent

    outcome = agent.Outcome(stopped_because="reached the 24-step limit")
    with mock.patch("majordomo.agent.run", return_value=outcome):
        run("do", "loop", "-C", str(tmp_path))

    captured = capsys.readouterr()
    assert "24-step limit" in captured.out
    assert "24-step limit" not in captured.err


def test_the_stop_reason_still_reaches_stderr_when_there_is_other_output(capsys, tmp_path):
    """The exit status is 0 either way, so stderr is how a script notices."""
    from majordomo import agent

    outcome = agent.Outcome(
        steps=[agent.Step("run_command", {}, "412")],
        stopped_because="the model call failed",
    )
    with mock.patch("majordomo.agent.run", return_value=outcome):
        run("do", "count", "-C", str(tmp_path))

    captured = capsys.readouterr()
    assert "412" in captured.out
    assert "the model call failed" in captured.err


def test_ask_keeps_prose_written_before_the_marker(capsys):
    """Fixed in chat.py a round earlier; cli.py never used strip_needs_agent,
    so the two paths disagreed in the same way a second time."""
    reply = "Here is some context.\n\nNEEDS_AGENT: list the api folder"
    with mock.patch("majordomo.llm.complete_detailed", return_value=Completion(text=reply)):
        run("ask", "look", "--no-refresh")

    out = capsys.readouterr().out
    assert "Here is some context." in out
    assert "NEEDS_AGENT" not in out
    assert "mj do" in out


def test_an_interrupt_is_not_an_answer(monkeypatch):
    """Swallowing Ctrl+C in `ask` collapsed "declined" and "interrupted" into
    one value, and a loop then declined one item and asked about the next."""
    from majordomo import cli as cli_mod

    monkeypatch.setattr("builtins.input", mock.Mock(side_effect=KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):
        cli_mod.ask("well? ")


def test_end_of_input_still_is_an_answer(monkeypatch, capsys):
    """Nobody is there, which every caller treats as a refusal."""
    from majordomo import cli as cli_mod

    monkeypatch.setattr("builtins.input", mock.Mock(side_effect=EOFError))
    assert cli_mod.ask("well? ") == ""


# ---------------------------------------------------------------------------
# mj config — the voice section
#
# It printed the brain section and stopped, so the only way to learn whether
# speech was set up was to press Ctrl+N and read an error.
# ---------------------------------------------------------------------------


def test_config_reports_whether_speech_can_speak_and_listen(capsys, monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "nv")
    run("config")
    out = capsys.readouterr().out

    assert "Speech:" in out
    assert "speaking" in out and "listening" in out
    assert "NVIDIA_API_KEY  (set)" in out


def test_config_says_when_the_voice_key_is_missing(capsys, monkeypatch):
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    run("config")

    assert "NVIDIA_API_KEY  (NOT SET)" in capsys.readouterr().out


def test_config_names_the_function_id_only_for_riva(capsys, monkeypatch):
    """Naming `asr_function_id` to someone pointed at Groq would be noise."""
    from majordomo import paths
    import yaml

    monkeypatch.setenv("NVIDIA_API_KEY", "nv")
    paths.ensure_home()
    paths.default_config_path().write_text(
        yaml.safe_dump({"voice": {
            "asr_provider": "openai",
            "asr_base_url": "http://localhost:8000/v1",
            "asr_model": "small",
        }}),
        encoding="utf-8",
    )

    run("config")
    out = capsys.readouterr().out

    assert "asr_function_id" not in out
    assert "localhost:8000" in out
    assert "model small" in out


def test_config_reports_speech_switched_off(capsys):
    from majordomo import paths
    import yaml

    paths.ensure_home()
    paths.default_config_path().write_text(
        yaml.safe_dump({"voice": {"enabled": False}}), encoding="utf-8"
    )

    run("config")

    assert "voice.enabled is false" in capsys.readouterr().out


def test_both_sections_report_a_key_the_same_way(capsys, monkeypatch):
    """One vocabulary — "set", "NOT SET", "none needed" — learned once. Two
    copies would eventually teach two."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk")
    monkeypatch.setenv("NVIDIA_API_KEY", "nv")
    run("config")
    out = capsys.readouterr().out

    # brain, the fallback's own provider, speaking, listening. The number is
    # incidental; what it checks is that every section goes through `_key_state`
    # rather than growing its own wording — so a new section raises this count
    # and must not introduce a fourth vocabulary.
    assert out.count("key from   ") == 4


# ---------------------------------------------------------------------------
# Ctrl+N is offered only when it can work
# ---------------------------------------------------------------------------


def test_the_trigger_key_is_withheld_without_a_key(monkeypatch):
    """What replaced writing `voice.enabled: false` at setup. Also covers the
    case setup never could: the key being removed afterwards."""
    from majordomo import chat
    from majordomo import config as config_module

    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    assert chat._can_listen(config_module.build(config_module.DEFAULTS)) is False


def test_the_trigger_key_is_offered_with_a_key(monkeypatch):
    from majordomo import chat
    from majordomo import config as config_module

    monkeypatch.setenv("NVIDIA_API_KEY", "nv")
    assert chat._can_listen(config_module.build(config_module.DEFAULTS)) is True


def test_an_explicit_off_still_wins(monkeypatch):
    """`voice.enabled` is the deliberate "off", and it governs speaking too."""
    from majordomo import chat
    from majordomo import config as config_module

    monkeypatch.setenv("NVIDIA_API_KEY", "nv")
    cfg = config_module.build(
        config_module._deep_merge(config_module.DEFAULTS, {"voice": {"enabled": False}})
    )
    assert chat._can_listen(cfg) is False


def test_a_keyless_listener_is_offered(monkeypatch):
    """A local whisper server needs no key, so requiring one would withhold
    Ctrl+N from exactly the setup the HTTP adapter exists for."""
    from majordomo import chat
    from majordomo import config as config_module

    cfg = config_module.build(
        config_module._deep_merge(
            config_module.DEFAULTS,
            {"voice": {"api_key_env": "", "asr_provider": "openai"}},
        )
    )
    assert chat._can_listen(cfg) is True


# --- Stage 7: mj config must not report the unusable as ready --------------


def _with_voice(**over):
    from majordomo import paths
    import yaml

    paths.ensure_home()
    paths.default_config_path().write_text(yaml.safe_dump({"voice": over}), encoding="utf-8")


def test_an_unknown_listening_provider_is_named_as_unknown(capsys, monkeypatch):
    """`elevenlabs` is a real speech provider — for *speaking*. It printed as a
    configured listener, and `_can_listen` then bound Ctrl+N, which errored the
    moment you pressed it. This command exists precisely because "the only way
    to find out was to press Ctrl+N and read an error"."""
    monkeypatch.setenv("EL_KEY", "x")
    _with_voice(provider="elevenlabs", api_key_env="EL_KEY")

    run("config")
    out = capsys.readouterr().out

    assert "UNKNOWN" in out
    assert "nvidia" in out and "openai" in out       # and what it could be


def test_a_capitalised_provider_is_still_recognised(capsys, monkeypatch):
    """`asr.listen` lowercases before looking up the adapter; this did not, so
    `asr_provider: NVIDIA` fell through *both* branches and the mandatory,
    hand-filled `asr_function_id` was never reported missing."""
    monkeypatch.setenv("NVIDIA_API_KEY", "x")
    _with_voice(asr_provider="NVIDIA")

    run("config")
    out = capsys.readouterr().out

    assert "UNKNOWN" not in out
    assert "asr_function_id NOT SET" in out


def test_the_function_id_is_named_only_where_it_is_needed(capsys, monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "x")
    _with_voice(asr_provider="openai", asr_base_url="http://x/v1", asr_model="m")

    run("config")
    out = capsys.readouterr().out

    assert "asr_function_id" not in out
    assert "model m" in out


def test_the_provider_names_come_from_the_adapter_tables(capsys, monkeypatch):
    """The gate was a literal `("nvidia", "riva")` — a second copy of the
    aliasing `asr.ADAPTERS` owns. A third alias for the same engine would have
    needed an edit in `cli` too.

    Asserted behaviourally rather than by substring-matching the source: the
    first version of this test checked that `"riva"` did not appear, and failed
    on the *comment* explaining the literal it had replaced. Searching a
    function's text finds its prose as readily as its code.
    """
    from majordomo import asr as asr_mod

    # Every alias of the Riva engine needs a function id; nothing else does. A
    # third alias added to `ADAPTERS` is covered without touching `cli`.
    riva_aliases = [
        name for name, fn in asr_mod.ADAPTERS.items() if fn is asr_mod._transcribe_nvidia
    ]
    assert len(riva_aliases) >= 2                      # nvidia and riva, today
    assert all(asr_mod.needs_function_id(name) for name in riva_aliases)
    assert not asr_mod.needs_function_id("openai")


# ---------------------------------------------------------------------------
# `mj do` says what a stopped run spent
#
# The exit status is 0 either way, so stderr is how a script notices — the rule
# the declined-action count beside it already follows. Nothing reported the step
# count on any path, so a run that spent five steps and one that spent
# twenty-three were indistinguishable from outside.
# ---------------------------------------------------------------------------


def test_mj_do_reports_the_steps_a_stopped_run_spent(tmp_path, capsys):
    from unittest import mock

    from majordomo import agent as agent_mod, cli

    stopped = agent_mod.Outcome(
        steps=[agent_mod.Step("read_file", {"path": "a.ts"}, "BODY")],
        stopped_because="reached the 24-step limit without finishing",
        turns_used=24,
        steps_allowed=24,
    )

    with mock.patch("majordomo.agent.run", return_value=stopped):
        cli.main(["do", "rewrite it", "-C", str(tmp_path)])

    captured = capsys.readouterr()
    assert "24 of 24 steps used" in captured.err
    # The stop line keeps working: the trail is chat-only, so nothing has put
    # the reason into the report text on this path and the guard still fires.
    assert "reached the 24-step limit" in captured.err


def test_mj_do_stays_quiet_about_steps_when_the_run_finished(tmp_path, capsys):
    """A run that finished has answered the question this line exists for, and
    stdout is a contract: a script piping it wants the tool output."""
    from unittest import mock

    from majordomo import agent as agent_mod, cli

    finished = agent_mod.Outcome(answer="Done.", turns_used=3, steps_allowed=24)

    with mock.patch("majordomo.agent.run", return_value=finished):
        cli.main(["do", "rewrite it", "-C", str(tmp_path)])

    captured = capsys.readouterr()
    assert "steps used" not in captured.err
    assert "Done." in captured.out


# ---------------------------------------------------------------------------
# A provider that publishes names and nothing else
#
# `--pick fallback` printed "No model registry for this provider (nvidia)" out
# of the box, because the shipped fallback leg is NVIDIA and only OpenRouter has
# a rich registry here. The one field most likely to need changing was the one
# the picker could not help with.
# ---------------------------------------------------------------------------


BARE = ["nvidia/one", "nvidia/two", "nvidia/three"]


def test_a_provider_that_names_models_offers_all_of_them(monkeypatch, tmp_path):
    """Unfiltered on purpose. `_candidates` reads `entry.get("tools")`, so a
    listing with no capabilities would have every model excluded from the roles
    that need them — a filter answering "nothing matches" where the truth is
    "nobody said".

    The current value still leads, for the reason `_candidates` gives: Enter is
    the easiest key in the world to press, so whatever is first is what a
    mis-keystroke selects.
    """
    offered = _picking(monkeypatch, tmp_path, 1, catalogue={}, ids=BARE)

    assert [label.split()[0] for label in offered["options"]] == [
        "vendor/current:free"
    ] + sorted(BARE)
    assert offered["after"]["agent_model"] == sorted(BARE)[0]


def test_the_bare_list_says_the_capabilities_are_unknown(monkeypatch, tmp_path, capsys):
    """Every mark the rich path shows is about to be missing, and a silent
    absence reads as "free, no expiry, no tool calling" rather than as
    "unknown"."""
    _picking(monkeypatch, tmp_path, 0, catalogue={}, ids=BARE)

    out = capsys.readouterr().out
    assert "names only" in out
    assert "tried once before it is written" in out


def test_a_bare_label_carries_no_marks_it_cannot_support(monkeypatch, tmp_path):
    """No context length, no price, no expiry. A `free` label would be the
    visible lie `_price_label`'s docstring is about — nothing published a price,
    and "free" beside a paid model is the error somebody notices.

    Asserted on the listed models rather than on every label, because the
    current value is carried over from the config and `vendor/current:free` has
    the word in its *name* — which is what made the first version of this test
    fail for a reason that had nothing to do with the code.
    """
    offered = _picking(monkeypatch, tmp_path, 1, catalogue={}, ids=BARE)

    listed = [label for label in offered["options"] if label.startswith("nvidia/")]
    assert len(listed) == len(BARE)
    for label in listed:
        assert label.strip() in BARE, f"a bare label is the id alone: {label!r}"


def test_a_rich_registry_is_untouched_by_the_bare_path(monkeypatch, tmp_path):
    """The rich path keeps its filtering, its ordering and its marks. Two paths
    rather than one degraded path, which is the point."""
    offered = _picking(monkeypatch, tmp_path, 1, ids=BARE)

    assert not any(name in " ".join(offered["options"]) for name in BARE)
    assert "vendor/no-tools:free" not in " ".join(offered["options"])
    assert offered["asked"] == [("catalogue", "https://openrouter.ai/api/v1")]


def test_with_no_registry_at_all_the_old_message_stands(monkeypatch, tmp_path, capsys):
    """Ollama with its server down, or a provider that publishes nothing. The
    sentence `limits.describe` already uses, and the `--set` that still works."""
    _picking(monkeypatch, tmp_path, 0, catalogue={}, ids=[])

    out = capsys.readouterr().out
    assert "No model registry" in out
    assert "--set brain.agent_model" in out


def test_the_fallback_roles_ask_the_fallback_legs_registry(monkeypatch, tmp_path):
    """`FALLBACK_FIELDS` rather than `field == "fallback_model"`. The second such
    field would otherwise have been pointed at the primary's catalogue, and
    offered models its own provider has never heard of."""
    for role in ("fallback", "agent-fallback"):
        offered = _picking(monkeypatch, tmp_path, 0, role=role, catalogue={}, ids=BARE)

        assert offered["asked"][0][1] == "https://integrate.api.nvidia.com/v1"


# ---------------------------------------------------------------------------
# The chosen model is tried before it is written
#
# Closing a gap `_endpoint_serves` already named: "`status` means the endpoint
# serves, not that you may use it. Only calling it reveals that."
# ---------------------------------------------------------------------------


def test_a_model_that_cannot_do_the_job_is_not_written(monkeypatch, tmp_path, capsys):
    offered = _picking(
        monkeypatch,
        tmp_path,
        1,
        catalogue={},
        ids=BARE,
        verdict="it answered in prose instead of calling the tool",
    )

    assert offered["after"]["agent_model"] == "vendor/current:free", "unchanged"
    out = capsys.readouterr().out
    assert "cannot do this job" in out
    assert "in prose" in out, "the provider's own words, not 'it did not work'"


#: Longer than `_PICK_ATTEMPTS`, so a test about the bound is about the bound
#: and not about the list running out first.
MANY = [f"nvidia/model-{index:02d}" for index in range(cli._PICK_ATTEMPTS + 4)]


def test_a_rejected_pick_is_dropped_and_the_list_comes_back(monkeypatch, tmp_path):
    """Measured on NVIDIA's 85 ids: several answer `404 Not found for account`,
    some are not on the chat route, one cannot call tools. Offering a rejected
    model again would be the picker's only useless question."""
    offered = _picking(
        monkeypatch, tmp_path, 1, catalogue={}, ids=MANY, verdict="nope"
    )

    rounds = offered["rounds"]
    assert len(rounds) > 1, "the list comes back"
    assert len(rounds[1]) == len(rounds[0]) - 1
    assert rounds[0][1] not in rounds[1], "the one that failed is gone"


def test_a_pick_that_keeps_failing_gives_up_rather_than_walking_the_list(
    monkeypatch, tmp_path, capsys
):
    """A loop guard first: a chooser that keeps answering the same way would
    otherwise walk all 85 ids a request at a time."""
    offered = _picking(
        monkeypatch, tmp_path, 1, catalogue={}, ids=MANY, verdict="nope"
    )

    assert len(offered["verified"]) == cli._PICK_ATTEMPTS
    assert "to try again" in capsys.readouterr().out


def test_the_bound_is_loose_enough_for_a_listing_full_of_dead_models(
    monkeypatch, tmp_path
):
    """Was three, and running it showed that to be too few. NVIDIA's first
    three ids alphabetically — `01-ai/yi-large`, `adept/fuyu-8b`,
    `ai21labs/jamba-1.5-large-instruct` — all answer `Not found for account`, so
    pressing the down arrow once got "Nothing written" having never reached a
    model that works.

    The argument for three was that each rejected pick costs a real model call.
    It does, and that call returns in 0.2 seconds because the common rejection
    is an instant 404 — so the spending it guarded against was not where the
    cost is.
    """
    assert cli._PICK_ATTEMPTS >= 4, "enough to get past NVIDIA's dead prefix"


def test_a_list_that_runs_out_says_so_rather_than_asking_again(
    monkeypatch, tmp_path, capsys
):
    """The only model offered is rejected, so there is nothing left to ask
    about. Not the bound — re-offering an empty list would be the picker asking
    a question with no answers, and the loop is written to notice.

    Starts with no current value, because the current value is never verified
    and so can never be the thing that runs out.
    """
    _picking(
        monkeypatch,
        tmp_path,
        0,
        catalogue={},
        ids=["a/one"],
        verdict="nope",
        brain={"agent_model": ""},
    )

    out = capsys.readouterr().out
    assert "Nothing left" in out


def test_an_index_that_outlived_its_list_is_not_an_indexerror(
    monkeypatch, tmp_path, capsys
):
    """Unreachable through `keys.choose`, which is handed this round's labels
    and answers with an index into them. Guarded because the retry loop made it
    *representable*: before the retry, one call meant one list — and a config
    command raising `IndexError` is a poor way to find that out.

    This is also what a pre-existing test tripped over on the way in:
    `test_a_dead_endpoint_is_refused_before_it_is_written` scripts a fixed index
    and used to be asked once.
    """
    _picking(
        monkeypatch, tmp_path, 9, catalogue={}, ids=["a/one", "a/two"], verdict="nope"
    )

    assert "nothing changed" in capsys.readouterr().out


def test_the_current_value_is_not_verified(monkeypatch, tmp_path):
    """Enter changes nothing, so there is nothing to verify — and a real request
    spent confirming the status quo would make the safest keystroke in the
    picker the one that costs something."""
    offered = _picking(monkeypatch, tmp_path, 0)

    assert offered["options"][0].startswith("vendor/current:free")
    assert offered["verified"] == []


def test_a_role_that_needs_tools_asks_for_tools(monkeypatch, tmp_path):
    """And one that does not, does not. `worker` answering in prose is correct
    behaviour, so demanding a tool call of it would reject every candidate."""
    picked = _picking(monkeypatch, tmp_path, 1, role="agent", catalogue={}, ids=BARE)
    assert picked["verified"][0][1] is True

    picked = _picking(monkeypatch, tmp_path, 1, role="worker", catalogue={}, ids=BARE)
    assert picked["verified"][0][1] is False


def test_a_dead_endpoint_costs_no_model_call(monkeypatch, tmp_path):
    """One cheap registry read before one real request, in that order. The
    registry can rule a model out for nothing, and `nemotron-3-super-120b` —
    free, 262,144 context, every endpoint reporting `status: -5` — is the case
    it rules out."""
    offered = _picking(monkeypatch, tmp_path, 1, catalogue={}, ids=BARE)
    assert offered["verified"], "the control: verification does happen"

    offered = _picking(
        monkeypatch, tmp_path, 1, catalogue={}, ids=BARE, health=False
    )
    assert offered["verified"] == [], "nothing is spent on a model nothing serves"
    assert offered["after"]["agent_model"] == "vendor/current:free"


# ---------------------------------------------------------------------------
# The seventh role
# ---------------------------------------------------------------------------


def test_agent_fallback_is_a_role_you_can_pick(monkeypatch, tmp_path):
    offered = _picking(
        monkeypatch,
        tmp_path,
        1,
        role="agent-fallback",
        catalogue={},
        ids=BARE,
        brain={"agent_fallback_model": "nvidia/one"},
    )

    assert offered["after"]["agent_fallback_model"] == sorted(BARE)[1]


def test_the_report_names_the_agents_own_fallback(monkeypatch, tmp_path, capsys):
    """One id had to stand in for five roles. The report is where somebody
    finds out it no longer does."""
    import yaml

    target = tmp_path / "config.yml"
    target.write_text(yaml.safe_dump({"brain": {}}), encoding="utf-8")

    run("--config", str(target), "config")

    out = capsys.readouterr().out
    assert "agent-fallback" in out
    assert "when the agent's model fails" in out
    assert "nvidia/nemotron-3.5-super-vl-120b-a12b" in out


def test_the_role_column_still_lines_up(monkeypatch, tmp_path, capsys):
    """`agent-fallback` is 14 characters and the gutter was 9, shared with three
    pseudo-rows below it. Widening one of them and not the others breaks the
    alignment in a way no string assertion would have caught."""
    import yaml

    target = tmp_path / "config.yml"
    target.write_text(yaml.safe_dump({"brain": {}}), encoding="utf-8")

    run("--config", str(target), "config")

    out = capsys.readouterr().out
    body = out.split("Models, by role:")[1].split("History folding:")[0]
    # Every value in the column starts in the same place, roles and pseudo-rows
    # alike.
    starts = {
        len(line) - len(line.lstrip())
        for line in body.splitlines()
        if line.strip() and not line.startswith("      ")
    }
    assert len(starts) == 1, starts
    values = [
        line.split(None, 1)[1]
        for line in body.splitlines()
        if line.startswith("    ") and not line.startswith("      ")
    ]
    assert values, "the column was found"


def test_the_bare_message_does_not_promise_a_price_filter(
    monkeypatch, tmp_path, capsys
):
    """`--all`'s help says "free only by default", and on a bare listing that
    default is void: the guard is `listing.get(chosen, {}).get("prompt")` and a
    bare entry is `{}`, so nothing can fire whatever a model costs. Measured @
    `--pick` with `all_models=False` wrote a model called
    `zz/expensive-model` with no price check.

    It cannot be *fixed* here, because there is no price to read. So the
    message says the filter does not apply rather than letting the help text
    speak for code that cannot keep it.
    """
    _picking(monkeypatch, tmp_path, 1, catalogue={}, ids=BARE)

    out = capsys.readouterr().out
    assert "nothing published a price" in out
    assert "none of them are filtered" in out


def test_the_bare_message_does_not_promise_to_verify_the_row_enter_lands_on(
    monkeypatch, tmp_path, capsys
):
    """"whichever you pick is tried once before it is written" was false for the
    first row, which is the one Enter lands on: the current value is
    deliberately exempt, and the sentence was printed above the list that
    exempts it.

    Skipping the request is still right — nothing is changing, and a real call
    spent confirming the status quo would make the safest keystroke the one that
    costs something. The sentence is what had to change.
    """
    _picking(monkeypatch, tmp_path, 0, catalogue={}, ids=BARE)

    out = capsys.readouterr().out
    assert "any model you change to is tried once" in out
    assert "whichever you pick" not in out


def test_ctrl_c_at_the_gate_is_not_a_decline(monkeypatch):
    """The production half of this, and the test that was missing.

    `_ask_to_allow` caught `KeyboardInterrupt` and returned "n", so Ctrl+C at
    `allow this? [y/N]` was byte-for-byte identical to typing no: one call
    refused, the key remembered in `Gate._declined`, and the loop straight on to
    the next tool call. Fourteen of twenty-four steps went that way in one
    measured run.

    Asserted through `Gate` rather than by raising `StopRun` from a test's own
    `confirm` -- which is how the first version of this test managed to pass
    with the change reverted, since it never reached this module at all.
    """
    from majordomo import tools

    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)

    def interrupted(_prompt):
        raise KeyboardInterrupt

    monkeypatch.setattr("builtins.input", interrupted)
    gate = cli.Gate()

    with pytest.raises(tools.StopRun):
        gate("write_file", {"path": "x.txt", "content": "hi"})


def test_a_stopped_run_does_not_poison_the_gate(monkeypatch):
    """The raise happens inside `_ask_to_allow`, before `Gate` records anything,
    so the call it refused is not remembered as declined. Otherwise stopping one
    run would silently refuse that call for the rest of the session."""
    from majordomo import tools

    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)
    answers = iter(["y"])

    def once_interrupted(_prompt):
        if not hasattr(once_interrupted, "done"):
            once_interrupted.done = True
            raise KeyboardInterrupt
        return next(answers)

    monkeypatch.setattr("builtins.input", once_interrupted)
    gate = cli.Gate()
    arguments = {"path": "x.txt", "content": "hi"}

    with pytest.raises(tools.StopRun):
        gate("write_file", arguments)

    # The identical call, asked again: it must reach a prompt rather than be
    # auto-declined out of `_declined`.
    assert gate("write_file", arguments) is True


def test_stdin_closing_at_the_gate_is_still_a_no(monkeypatch):
    """`EOFError` is not the same thing as a person deciding to stop. Nobody
    answered, which is what no has always meant here -- and treating it as a
    stop would end a run because a pipe ran dry."""
    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)

    def closed(_prompt):
        raise EOFError

    monkeypatch.setattr("builtins.input", closed)

    assert cli.confirm_action("write_file", {"path": "x.txt", "content": "hi"}) is False


def test_ask_does_not_print_an_empty_response_over_a_handoff(capsys):
    """`session.send`'s defect, in the sibling that had its own copy. The model
    is told to say nothing about a hand-off, so empty text beside a `hand_off`
    call is correct -- and the substitution fed "(empty response)" into
    `handoff.kept`, which printed it as the model's own prose above the
    `mj do` line."""
    from majordomo.llm import ToolCall

    seed()
    completion = Completion(
        text="",
        tool_calls=(ToolCall(id="h1", name="hand_off", arguments={"task": "read api/"}),),
    )

    with mock.patch("majordomo.llm.complete_detailed", return_value=completion):
        run("ask", "look", "in", "api", "--no-refresh")

    out = capsys.readouterr().out
    assert "(empty response)" not in out
    assert "read api/" in out, "the task still reaches the mj do line"


def test_ask_still_says_something_when_a_handoff_carries_no_task(capsys):
    """**The two guards asked different questions, and that is the third time
    these copies have disagreed.** `session.send` tests `pending_handoff` -- the
    extracted *task*; this one tested only whether a `hand_off` call was
    present. They diverge on exactly the case `send`'s comment anticipates: an
    empty or malformed task, where nothing is stored, nothing is offered and no
    reason is given, so `mj ask` printed a blank line and exited 0."""
    from majordomo.llm import ToolCall

    seed()
    for arguments in ({"task": "   "}, {"__malformed__": "[]"}):
        completion = Completion(
            text="",
            tool_calls=(ToolCall(id="h1", name="hand_off", arguments=arguments),),
        )

        with mock.patch("majordomo.llm.complete_detailed", return_value=completion):
            run("ask", "look", "in", "api", "--no-refresh")

        assert "(empty response)" in capsys.readouterr().out, arguments
