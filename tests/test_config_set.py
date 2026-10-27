"""Tests for `mj config --set` — changing one setting without losing the file.

Editing the YAML by hand was the only way to change any of this, and the cost
was concrete rather than theoretical: a user's `agent_model` stayed pinned to a
model three weeks from withdrawal while the default had already moved, and
nothing in the tool could have told them apart.

The hard requirement is that **the comments survive**. In `config.example.yml`
the comments *are* the documentation — what each model role optimises for, the
measurements behind the reasoning default — so `yaml.safe_load` plus
`yaml.safe_dump` is not available: it round-trips the data and discards every
one of them. These tests exist mostly to hold that line.
"""
from __future__ import annotations

import pytest

from majordomo import config as config_module
from majordomo.config import NoSuchSetting, set_in_file

EXAMPLE = "majordomo/config.example.yml"


@pytest.fixture
def annotated(tmp_path):
    """A copy of the real shipped example, comments and all."""
    target = tmp_path / "config.yml"
    target.write_text(
        open(EXAMPLE, encoding="utf-8").read(), encoding="utf-8"
    )
    return target


def _comments(path) -> int:
    return sum(
        1
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip().startswith("#")
    )


def _loaded(path):
    return config_module.load(str(path))


# ---------------------------------------------------------------------------
# The line this module exists to hold
# ---------------------------------------------------------------------------


def test_every_comment_survives_an_edit(annotated):
    before = _comments(annotated)
    assert before > 200        # the example really is mostly documentation

    set_in_file(annotated, "brain.agent_reasoning", "true")

    assert _comments(annotated) == before


def test_the_comments_around_the_changed_line_are_untouched(annotated):
    """Not just the count — the specific note explaining the value being
    changed, which is the one a reader is most likely to want next."""
    set_in_file(annotated, "brain.agent_reasoning", "true")

    text = annotated.read_text(encoding="utf-8")
    assert "reasoning spends the reply budget" in text or "717 reasoning" in text
    assert "agent_reasoning: true" in text
    assert "agent_reasoning: false" not in text


def test_five_edits_in_a_row_lose_nothing(annotated):
    before = _comments(annotated)

    for dotted, raw in (
        ("sources.github.enabled", "false"),
        ("brain.agent_model", "nvidia/nemotron-3-super-120b-a12b:free"),
        ("brain.timeout", "60.0"),
        ("voice.enabled", "false"),
        ("brain.chat_compact_threshold_tokens", "64000"),
    ):
        set_in_file(annotated, dotted, raw)

    assert _comments(annotated) == before
    config = _loaded(annotated)
    assert config.sources.github.enabled is False
    assert config.brain.agent_model == "nvidia/nemotron-3-super-120b-a12b:free"
    assert config.brain.timeout == 60.0
    assert config.voice.enabled is False
    assert config.brain.chat_compact_threshold_tokens == 64_000


# ---------------------------------------------------------------------------
# Nesting, where the first version was wrong twice and silently
# ---------------------------------------------------------------------------


def test_a_nested_key_goes_under_its_own_subsection(tmp_path):
    """It wrote `enabled:` straight under `sources:` — valid YAML meaning
    something else entirely."""
    target = tmp_path / "config.yml"

    set_in_file(target, "sources.github.enabled", "false")

    assert target.read_text(encoding="utf-8").splitlines() == [
        "sources:",
        "  github:",
        "    enabled: false",
    ]


def test_a_sibling_subsection_is_not_mistaken_for_the_one_asked_for(tmp_path):
    """The silent one. `github` and `gmail` both have `enabled`, and searching
    the whole of `sources:` for a bare `enabled:` found whichever came first.
    """
    target = tmp_path / "config.yml"
    set_in_file(target, "sources.github.enabled", "false")
    set_in_file(target, "sources.gmail.enabled", "true")

    set_in_file(target, "sources.gmail.enabled", "false")

    config = _loaded(target)
    assert config.sources.github.enabled is False    # still, and untouched
    assert config.sources.gmail.enabled is False


def test_a_second_key_joins_an_existing_section(tmp_path):
    target = tmp_path / "config.yml"
    set_in_file(target, "brain.agent_model", "a/b")

    set_in_file(target, "brain.agent_reasoning", "true")

    config = _loaded(target)
    assert config.brain.agent_model == "a/b"
    assert config.brain.agent_reasoning is True


def test_a_commented_out_setting_is_not_matched(tmp_path):
    """Overwriting it would lose the note *and* leave the real setting unset."""
    target = tmp_path / "config.yml"
    target.write_text(
        "brain:\n"
        "  # agent_reasoning: false   <- the documented default\n"
        "  agent_model: a/b\n",
        encoding="utf-8",
    )

    set_in_file(target, "brain.agent_reasoning", "true")

    text = target.read_text(encoding="utf-8")
    assert "# agent_reasoning: false" in text        # the note survives
    assert _loaded(target).brain.agent_reasoning is True


# ---------------------------------------------------------------------------
# What it refuses, and why refusing beats writing
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# A value is stored as the value, or not at all
#
# Strings were written bare, and bare is not a format — it is the absence of
# one. Every row below was measured against a config holding two other
# settings, and the last two are the serious ones.
# ---------------------------------------------------------------------------


@pytest.fixture
def two_settings(tmp_path):
    """A small config, so "did the other setting survive" is answerable."""
    target = tmp_path / "config.yml"
    target.write_text(
        "brain:\n  agent_model: keep/me\n  chat_model: a/b\n", encoding="utf-8"
    )
    return target


@pytest.mark.parametrize(
    "raw",
    [
        "vendor/m # free",   # was truncated at the comment
        "yes",               # was retyped to a bool
        "null",              # was retyped to None
        "[a, b]",            # became a list
        "{a: 1}",            # became a dict
        "*ref",              # became an undefined alias; the file stopped parsing
        "&anchor",
        "no",
        "~",
        "0755",
        ":colon",
        "- dash",
        '"quoted"',
    ],
)
def test_a_string_is_stored_as_that_exact_string(two_settings, raw):
    """`yaml.safe_dump` quotes it, rather than a blocklist of metacharacters —
    which would be a list to keep correct forever."""
    _before, after = set_in_file(two_settings, "brain.chat_model", raw)

    assert after == raw
    assert _loaded(two_settings).brain.agent_model == "keep/me"


def test_an_undefined_alias_no_longer_breaks_the_whole_file(two_settings):
    """The serious one. `chat_model: *ref` made the file unparseable, and
    `load_data` swallows a YAMLError and merges over DEFAULTS — so every other
    setting silently reverted to its default. The models, the key variable
    names and the voice configuration all stopped being read, and `--set` was
    what did it.
    """
    set_in_file(two_settings, "brain.chat_model", "*ref")

    config = _loaded(two_settings)       # raises if the YAML broke
    assert config.brain.chat_model == "*ref"
    assert config.brain.agent_model == "keep/me"


def test_a_value_cannot_inject_yaml(two_settings):
    """Worse in kind than corruption: this one *succeeded*. A newline injected a
    second `brain:` block that parsed, and the injected `chat_model` won.

    It is now stored rather than refused, which is the better of the two
    outcomes: the payload contains `: `, which forces double-quoted style, so
    `safe_dump` escapes the newlines and the whole thing becomes one string on
    one line. Neutralised rather than rejected — the user gets the odd value
    they asked for and the file keeps meaning what it meant.
    """
    payload = "a\nbrain:\n  chat_model: evil/model"

    _before, after = set_in_file(two_settings, "brain.chat_model", payload)

    assert after == payload                 # a string, not structure
    config = _loaded(two_settings)
    assert config.brain.agent_model == "keep/me"
    assert isinstance(config.brain.chat_model, str)
    # One real section. The literal text appears inside the quoted scalar, so
    # the count is taken on lines that actually open a block.
    opens = [
        line
        for line in two_settings.read_text(encoding="utf-8").splitlines()
        if line.rstrip() == "brain:"
    ]
    assert len(opens) == 1


@pytest.mark.parametrize("raw", ["a\nb", "a: b\nc: d", "one\ntwo\nthree"])
def test_a_multi_line_value_is_refused_with_the_file_intact(two_settings, raw):
    """`safe_dump` folds these across lines, which cannot be spliced in as one —
    and splicing it anyway is how arbitrary YAML gets into the file."""
    original = two_settings.read_text(encoding="utf-8")

    with pytest.raises(NoSuchSetting) as caught:
        set_in_file(two_settings, "brain.chat_model", raw)

    assert "one line" in str(caught.value)
    assert two_settings.read_text(encoding="utf-8") == original


def test_a_refusal_leaves_no_file_behind_when_there_was_none(tmp_path):
    """Restoring means restoring, including to "it did not exist"."""
    target = tmp_path / "config.yml"

    with pytest.raises(NoSuchSetting):
        set_in_file(target, "brain.chat_model", "a\nb")

    assert not target.exists()


def test_the_round_trip_is_checked_at_the_yaml_layer(tmp_path):
    """Not against the built `Config`. Found by this check firing on a *correct*
    write: `scaffold.root` goes through `expanduser` in `build` and `Path`
    normalises the separators, so the effective value legitimately differs from
    what was stored. "Did the file store what I asked" is a question about the
    file; what `build` makes of it afterwards is a separate, intended layer.
    """
    target = tmp_path / "config.yml"

    _before, after = set_in_file(target, "scaffold.root", "/tmp/projects")

    assert after.endswith("projects")           # build's own normalisation
    assert _loaded(target).scaffold.root == after


def test_whitespace_around_a_value_is_trimmed(two_settings):
    _before, after = set_in_file(two_settings, "brain.chat_model", "  spaced  ")

    assert after == "spaced"


def test_a_typo_is_refused_rather_than_written(tmp_path):
    """`build` ignores unknown keys by design, so a written typo would look
    like it had worked and change nothing — the worst of the three outcomes."""
    target = tmp_path / "config.yml"

    with pytest.raises(NoSuchSetting) as caught:
        set_in_file(target, "brain.agent_resoning", "false")

    assert "agent_resoning" in str(caught.value)
    assert not target.exists()        # nothing was written at all


@pytest.mark.parametrize("raw", ["maybe", "", "2", "yes please"])
def test_a_value_that_is_not_a_bool_is_refused(tmp_path, raw):
    """`bool("false")` is `True`, so a naive cast would turn "off" into "on" —
    and a bool is the setting most likely to be typed by hand here."""
    with pytest.raises(NoSuchSetting):
        set_in_file(tmp_path / "c.yml", "brain.agent_reasoning", raw)


@pytest.mark.parametrize("raw,expected", [("true", True), ("on", True),
                                          ("1", True), ("false", False),
                                          ("off", False), ("no", False)])
def test_the_spellings_of_a_bool_that_are_accepted(tmp_path, raw, expected):
    target = tmp_path / "config.yml"

    set_in_file(target, "brain.agent_reasoning", raw)

    assert _loaded(target).brain.agent_reasoning is expected


def test_a_number_that_is_not_a_number_is_refused(tmp_path):
    with pytest.raises(NoSuchSetting):
        set_in_file(tmp_path / "c.yml", "brain.chat_compact_threshold_tokens", "lots")


def test_a_top_level_key_with_no_section_is_refused(tmp_path):
    with pytest.raises(NoSuchSetting):
        set_in_file(tmp_path / "c.yml", "timeout", "60")


# ---------------------------------------------------------------------------
# The settable list, derived rather than written down
# ---------------------------------------------------------------------------


def test_the_settable_keys_come_from_the_defaults():
    """A second list is a second thing to forget — the lesson this package has
    recorded for `MODEL_ROLES`, the marker registry and the defang loop."""
    keys = config_module.settable()

    assert "brain.agent_model" in keys
    assert "brain.agent_reasoning" in keys
    assert "sources.github.enabled" in keys       # nesting is walked
    assert keys["brain.agent_reasoning"] is False  # the default comes with it


def test_a_non_scalar_is_not_offered():
    """A list or a block cannot be replaced one line at a time, and pretending
    otherwise would corrupt the file it was asked to edit."""
    keys = config_module.settable()

    assert "sources" not in keys
    assert "sources.github" not in keys
    assert all(
        isinstance(value, (str, int, float, bool)) or value is None
        for value in keys.values()
    )


def test_every_settable_key_can_actually_be_set(tmp_path):
    """The property, rather than one case. If a key is offered and writing it
    does not take effect, the offer is a lie — and this catches a whole class
    of nesting and quoting faults in one test.
    """
    target = tmp_path / "config.yml"
    sample = {
        "brain.agent_model": "a/b",
        "brain.agent_reasoning": "true",
        "brain.agent_command_timeout": "600",
        "brain.agent_max_steps": "40",
        "brain.timeout": "45.0",
        "brain.chat_compact_threshold_tokens": "1234",
        "voice.enabled": "false",
        "sources.github.enabled": "false",
        "sources.gmail.enabled": "false",
        "sources.sessions.enabled": "false",
        "router.size_threshold_tokens": "9999",
        "memory.enabled": "false",
        "scaffold.root": "/tmp/projects",
    }
    for dotted, raw in sample.items():
        assert dotted in config_module.settable(), dotted
        _before, after = set_in_file(target, dotted, raw)
        assert after is not None, dotted

    config = _loaded(target)
    assert config.brain.timeout == 45.0
    assert config.router.size_threshold_tokens == 9999
    assert config.memory.enabled is False
    assert config.scaffold.root.endswith("projects")


# ---------------------------------------------------------------------------
# Reading the result back, rather than trusting the write
# ---------------------------------------------------------------------------


def test_before_and_after_are_read_from_the_file(tmp_path):
    """A surgical line edit that matched the wrong line, or no line, would
    otherwise report success for a file that still says what it said."""
    target = tmp_path / "config.yml"

    before, after = set_in_file(target, "brain.agent_reasoning", "true")

    assert before is False      # the default, since the file did not exist
    assert after is True


def test_setting_a_value_it_already_has_reports_no_change(tmp_path):
    target = tmp_path / "config.yml"
    set_in_file(target, "brain.agent_reasoning", "true")

    before, after = set_in_file(target, "brain.agent_reasoning", "true")

    assert before == after is True


def test_the_file_stays_loadable_after_every_edit(annotated):
    """The one failure that would matter most: a malformed file means `mj`
    refuses to start, and the thing that broke it was a command for making
    small safe changes."""
    for dotted, raw in (
        ("brain.agent_reasoning", "true"),
        ("brain.agent_model", "x/y:free"),
        ("sources.github.enabled", "false"),
    ):
        set_in_file(annotated, dotted, raw)
        config = _loaded(annotated)          # raises if the YAML broke
        assert config.brain is not None


# ---------------------------------------------------------------------------
# "nothing changed" on the write that changed everything
#
# `_keep_fallback_together` treats the presence of `fallback_base_url` as the
# opt-in to a second provider, so writing the *default* value is the whole of
# the change. `--set` compared the built value either side of the write, found
# the default on both sides, and said "was already 'nvidia' - nothing changed"
# on the write that moved every role onto another provider. Measured on
# 2026-10-27 by doing it and then not believing the output.
# ---------------------------------------------------------------------------


def test_names_setting_asks_the_file_not_what_is_in_force(tmp_path):
    from majordomo.config import names_setting

    target = tmp_path / "config.yml"
    target.write_text("brain:\n  chat_model: a/b\n", encoding="utf-8")

    assert names_setting(target, "brain.chat_model") is True
    # In force via DEFAULTS, and the file says nothing about it.
    assert names_setting(target, "brain.agent_max_steps") is False
    assert names_setting(tmp_path / "absent.yml", "brain.chat_model") is False
    # A nested section, and a key whose section is not there at all.
    assert names_setting(target, "sources.github.enabled") is False


def test_naming_a_setting_at_its_default_is_reported_as_a_change(tmp_path, capsys):
    """The defect. Writing the default is a no-op to `build` and the whole of
    the change to `_keep_fallback_together`, so "nothing changed" was wrong in
    the one case where the message mattered most."""
    from majordomo import cli

    target = tmp_path / "config.yml"
    target.write_text("brain:\n  chat_model: a/b\n", encoding="utf-8")

    cli._apply_setting(target, "brain.agent_max_steps=24")
    out = capsys.readouterr().out

    assert "nothing changed" not in out
    assert "now set to 24 in the file" in out
    assert "relying on the default" in out


def test_setting_a_named_value_it_already_has_still_says_nothing_changed(
    tmp_path, capsys
):
    """The case the old message was written for keeps its wording: the file
    named it, it said that, and it still says that."""
    from majordomo import cli

    target = tmp_path / "config.yml"
    target.write_text("brain:\n  agent_max_steps: 24\n", encoding="utf-8")

    cli._apply_setting(target, "brain.agent_max_steps=24")

    assert "nothing changed" in capsys.readouterr().out


def test_a_no_op_set_leaves_no_backup_behind(tmp_path, capsys):
    """Every no-op `--set` left a dated `.bak` that differed from the original
    in nothing at all, which makes a real backup harder to find among them."""
    from majordomo import cli

    target = tmp_path / "config.yml"
    target.write_text("brain:\n  agent_max_steps: 24\n", encoding="utf-8")

    cli._apply_setting(target, "brain.agent_max_steps=24")

    assert list(tmp_path.glob("*.bak")) == []


def test_a_real_change_still_keeps_its_backup(tmp_path, capsys):
    from majordomo import cli

    target = tmp_path / "config.yml"
    target.write_text("brain:\n  agent_max_steps: 24\n", encoding="utf-8")

    cli._apply_setting(target, "brain.agent_max_steps=40")

    assert len(list(tmp_path.glob("*.bak"))) == 1
    assert "24 -> 40" in capsys.readouterr().out


def test_opting_into_a_second_provider_is_not_reported_as_a_no_op(tmp_path, capsys):
    """End to end, on the keys that produced the defect. The file pins the
    primary and says nothing about the fallback's endpoint, so the fallback
    inherits it; naming `fallback_base_url` at its default value is what stops
    that, and the output has to say so."""
    from majordomo import cli, config as config_module

    target = tmp_path / "config.yml"
    target.write_text(
        "brain:\n"
        "  provider: openrouter\n"
        "  base_url: https://openrouter.ai/api/v1\n"
        "  api_key_env: OPENROUTER_API_KEY\n"
        "  fallback_model: nvidia/nemotron-3-ultra-550b-a55b\n",
        encoding="utf-8",
    )
    inherited = config_module.load(target).brain
    assert config_module.fallback_leg(inherited).provider == "openrouter"

    default_url = config_module.DEFAULTS["brain"]["fallback_base_url"]
    cli._apply_setting(target, f"brain.fallback_base_url={default_url}")
    out = capsys.readouterr().out

    assert "nothing changed" not in out
    # And the behaviour really did change, which is the point of the message.
    assert config_module.fallback_leg(config_module.load(target).brain).provider == "nvidia"
