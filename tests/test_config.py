"""Tests for majordomo.config — no file I/O beyond tmp_path, no network."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from majordomo import config as config_module
from majordomo.config import Config, ConfigFileNotFound


# ---------------------------------------------------------------------------
# Loading with no config file at all
# ---------------------------------------------------------------------------

def test_load_missing_default_path_uses_defaults(tmp_path, monkeypatch):
    """Majordomo must run with zero setup — every knob has a default."""
    monkeypatch.setattr(config_module, "default_config_path", lambda: tmp_path / "nope.yml")

    cfg = config_module.load(None)

    assert isinstance(cfg, Config)
    assert cfg.brain.provider == "openrouter"
    assert cfg.voice.provider == "nvidia"
    assert cfg.router.size_threshold_tokens > 0
    assert cfg.sources.github.enabled is True


def test_load_explicit_missing_path_raises(tmp_path):
    """An explicitly-named config that isn't there is a typo, not a default."""
    with pytest.raises(ConfigFileNotFound):
        config_module.load(str(tmp_path / "absent.yml"))


# ---------------------------------------------------------------------------
# Merging
# ---------------------------------------------------------------------------

def test_file_values_win_over_defaults(tmp_path):
    path = tmp_path / "config.yml"
    path.write_text(
        "brain:\n"
        "  fuser_model: some/model-v2\n"
        "router:\n"
        "  size_threshold_tokens: 42\n",
        encoding="utf-8",
    )

    cfg = config_module.load(str(path))

    assert cfg.brain.fuser_model == "some/model-v2"
    assert cfg.router.size_threshold_tokens == 42


def test_merge_is_deep_not_shallow(tmp_path):
    """Setting one key in a section must not wipe that section's siblings.

    A shallow merge would leave brain.base_url unset the moment the user
    overrides brain.fuser_model — the exact bug that makes config feel cursed.
    """
    path = tmp_path / "config.yml"
    path.write_text("brain:\n  fuser_model: only/this\n", encoding="utf-8")

    cfg = config_module.load(str(path))

    assert cfg.brain.fuser_model == "only/this"
    assert cfg.brain.base_url == config_module.DEFAULTS["brain"]["base_url"]
    assert cfg.brain.api_key_env == "OPENROUTER_API_KEY"


def test_empty_file_is_all_defaults(tmp_path):
    path = tmp_path / "config.yml"
    path.write_text("", encoding="utf-8")

    cfg = config_module.load(str(path))

    assert cfg.brain.provider == "openrouter"


def test_unknown_keys_are_ignored_not_fatal(tmp_path):
    """A stale key from an older version must not brick the whole app."""
    path = tmp_path / "config.yml"
    path.write_text("brain:\n  wat: 1\nnonsense: true\n", encoding="utf-8")

    cfg = config_module.load(str(path))

    assert cfg.brain.provider == "openrouter"


# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------

def test_numeric_strings_are_coerced(tmp_path):
    """YAML quoting accidents shouldn't produce a str where an int is compared."""
    path = tmp_path / "config.yml"
    path.write_text("router:\n  size_threshold_tokens: '4096'\n", encoding="utf-8")

    cfg = config_module.load(str(path))

    assert cfg.router.size_threshold_tokens == 4096
    assert isinstance(cfg.router.size_threshold_tokens, int)


def test_config_sections_are_frozen():
    cfg = config_module.build(config_module.DEFAULTS)
    with pytest.raises(Exception):
        cfg.router.size_threshold_tokens = 1  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Empty sections — the shape a plausible hand-edit produces
# ---------------------------------------------------------------------------

def test_empty_section_does_not_crash(tmp_path):
    """`brain:` with nothing indented under it parses to {"brain": None}. A
    .get() default only applies when the key is ABSENT, so this produced an
    AttributeError traceback — and _load_config catches only ConfigFileNotFound."""
    path = tmp_path / "config.yml"
    path.write_text("brain:\nvoice:\nrouter:\nsources:\n", encoding="utf-8")

    cfg = config_module.load(str(path))

    assert cfg.brain.provider == "openrouter"
    assert cfg.voice.provider == "nvidia"
    assert cfg.router.size_threshold_tokens > 0
    assert cfg.sources.github.enabled is True


def test_empty_nested_section_does_not_crash(tmp_path):
    path = tmp_path / "config.yml"
    path.write_text("sources:\n  github:\n  sessions:\n", encoding="utf-8")

    cfg = config_module.load(str(path))

    assert cfg.sources.github.token_env == "MAJORDOMO_GH_TOKEN"
    assert cfg.sources.sessions.stale_after_hours == 72


def test_build_tolerates_none_sections_directly():
    cfg = config_module.build({"brain": None, "voice": None, "sources": None, "router": None})
    assert cfg.brain.provider == "openrouter"


def test_repeat_after_minutes_is_configurable(tmp_path):
    path = tmp_path / "config.yml"
    path.write_text("voice:\n  repeat_after_minutes: 15\n", encoding="utf-8")
    assert config_module.load(str(path)).voice.repeat_after_minutes == 15


# ---------------------------------------------------------------------------
# The shipped example
# ---------------------------------------------------------------------------


EXAMPLE = Path(config_module.__file__).resolve().parent / "config.example.yml"


def test_the_example_config_exists_where_the_cli_looks_for_it():
    """Beside the module, not at the repo root — a wheel install has no repo
    root, and `mj config --init` has to work for someone who ran pip install."""
    assert EXAMPLE.is_file()


def test_the_example_loads_and_agrees_with_the_defaults():
    """A stale example is worse than none: it teaches keys that do nothing."""
    from_example = config_module.load(str(EXAMPLE))
    from_defaults = config_module.build(config_module.DEFAULTS)

    # Every section, not the four that happened to be here first. The rule this
    # test states — "a stale example is worse than none" — was being applied to
    # `brain` and withheld from `voice`, so a key could land in DEFAULTS and
    # never reach the example with nothing failing. Which is exactly what the
    # ASR keys were about to do.
    assert from_example.brain == from_defaults.brain
    assert from_example.router == from_defaults.router
    assert from_example.memory == from_defaults.memory
    assert from_example.scaffold == from_defaults.scaffold
    assert from_example.voice == from_defaults.voice
    assert from_example.sources == from_defaults.sources


# ---------------------------------------------------------------------------
# The fallback's endpoint travels with its model id
#
# Found by running it rather than by reading it. A config written by
# `mj config --init` pins `fallback_model: nvidia/nemotron-3-ultra-550b-a55b:free`
# — an OpenRouter id. The endpoint keys are new, so nothing pinned them and they
# came from DEFAULTS, which name NVIDIA. The result was an OpenRouter-spelled id
# posted to NVIDIA's own endpoint: `HTTP 404: 404 page not found`, for every
# existing user, permanently.
# ---------------------------------------------------------------------------


def _loaded(tmp_path, brain: dict):
    import yaml

    target = tmp_path / "config.yml"
    target.write_text(yaml.safe_dump({"brain": brain}), encoding="utf-8")
    return config_module.load(str(target)).brain


def test_a_pinned_fallback_model_keeps_the_endpoint_it_was_pinned_for(tmp_path):
    """The id and the endpoint are one decision; merging them from two places
    took them apart."""
    brain = _loaded(tmp_path, {"fallback_model": "nvidia/nemotron-3-ultra-550b-a55b:free"})

    leg = config_module.fallback_leg(brain)
    assert leg.base_url == brain.base_url
    assert leg.api_key_env == brain.api_key_env
    assert config_module.same_account(config_module.primary_leg(brain), leg)


def test_a_keyless_local_setup_does_not_get_a_cloud_fallback(tmp_path):
    """Three lines whose whole point is that nothing leaves the machine. "It is
    inert without a key" is not good enough when the config is a promise about
    where data goes."""
    brain = _loaded(
        tmp_path,
        {
            "provider": "ollama",
            "base_url": "http://localhost:11434/v1",
            "api_key_env": "",
        },
    )

    leg = config_module.fallback_leg(brain)
    assert leg.base_url == "http://localhost:11434/v1"
    assert leg.api_key_env == ""
    assert "nvidia" not in leg.base_url


def test_naming_the_fallback_endpoint_is_how_you_opt_in(tmp_path):
    """The explicit line wins over all of the above — which is what the
    annotated example writes, and what `mj config --set` adds."""
    brain = _loaded(
        tmp_path,
        {
            "fallback_model": "nvidia/nemotron-3-ultra-550b-a55b",
            "fallback_base_url": "https://integrate.api.nvidia.com/v1",
            "fallback_api_key_env": "NVIDIA_API_KEY",
        },
    )

    leg = config_module.fallback_leg(brain)
    assert leg.base_url == "https://integrate.api.nvidia.com/v1"
    assert leg.api_key_env == "NVIDIA_API_KEY"


def test_a_fresh_install_gets_the_second_provider(tmp_path):
    """The whole point of the default. A config that says nothing about where
    requests go has chosen nothing, so the shipped arrangement applies."""
    brain = _loaded(tmp_path, {"chat_model": "something/else"})

    leg = config_module.fallback_leg(brain)
    assert leg.base_url == "https://integrate.api.nvidia.com/v1"
    assert leg.api_key_env == "NVIDIA_API_KEY"
    # And with no file at all.
    assert config_module.fallback_leg(
        config_module.build(config_module.DEFAULTS).brain
    ) == leg


def test_same_account_sees_through_two_names_for_one_key(monkeypatch):
    """Writing `fallback_api_key_env: MY_OPENROUTER_KEY` beside
    `api_key_env: OPENROUTER_API_KEY` is an ordinary thing to do, and an
    identical secret at two hosts means one issuer — a proxy, not a second
    account."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "same-secret")
    monkeypatch.setenv("MY_OPENROUTER_KEY", "same-secret")
    brain = config_module.build(config_module.DEFAULTS).brain
    aliased = replace(
        brain,
        fallback_api_key_env="MY_OPENROUTER_KEY",
        fallback_base_url="https://openrouter.ai/api/v1",
    )

    assert config_module.same_account(
        config_module.primary_leg(aliased), config_module.fallback_leg(aliased)
    )


def test_two_unset_variables_are_not_one_account(monkeypatch):
    """`resolve_api_key` returns None for named-but-unset, which is falsy — so
    two unset variables must not collide into "the same key"."""
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    brain = config_module.build(config_module.DEFAULTS).brain

    assert not config_module.same_account(
        config_module.primary_leg(brain), config_module.fallback_leg(brain)
    )


def test_the_example_documents_every_brain_role():
    """The roles are the thing someone cloning this has to choose between, and
    they are invisible without an explanation of what each is optimising for."""
    text = EXAMPLE.read_text(encoding="utf-8")

    for role in ("worker_model", "fuser_model", "reducer_model",
                 "chat_model", "agent_model", "fallback_model"):
        assert role in text, f"{role} is not in the example"


def test_the_example_names_no_secrets():
    """It names environment *variables*, never values, so it stays safe to
    commit and safe to paste into an issue."""
    text = EXAMPLE.read_text(encoding="utf-8")

    assert "sk-" not in text
    assert "ghp_" not in text
    assert "API_KEY:" not in text        # a key named as a value, not an env var


# ---------------------------------------------------------------------------
# The typing gate
# ---------------------------------------------------------------------------


def test_the_package_ships_its_type_marker():
    """Without `py.typed`, PEP 561 tells every importer to ignore the
    annotations — so the checking would be local-only fiction. It is listed in
    `package-data` beside `config.example.yml`, which is the half that gets
    forgotten."""
    from pathlib import Path

    import majordomo

    assert (Path(majordomo.__file__).parent / "py.typed").is_file()


def test_every_type_ignore_names_a_code_and_says_why():
    """A bare `# type: ignore` is a silence nobody can audit. `mypy`'s
    `ignore-without-code` enforces the code; this enforces the reason, which no
    checker can.

    Both ignores in this tree are typeshed being stricter than `imaplib`
    actually is — a real distinction, and one that stops being obvious the
    moment it is unexplained.
    """
    import pathlib

    bare = []
    for path in pathlib.Path("majordomo").rglob("*.py"):
        lines = path.read_text(encoding="utf-8").splitlines()
        for n, line in enumerate(lines):
            if "type: ignore" not in line:
                continue
            if "type: ignore[" not in line:
                bare.append(f"{path}:{n + 1} has no error code")
            # A reason within the three lines above it.
            above = "\n".join(lines[max(0, n - 3):n])
            if "#" not in above:
                bare.append(f"{path}:{n + 1} has no comment explaining it")

    assert bare == []


# ---------------------------------------------------------------------------
# A second fallback field inside `_keep_fallback_together`'s scenario
# ---------------------------------------------------------------------------


def _loaded(tmp_path, brain):
    import yaml

    path = tmp_path / "config.yml"
    path.write_text(yaml.safe_dump({"brain": brain}), encoding="utf-8")
    return config_module.load(path).brain


def test_a_pinned_fallback_does_not_strand_the_agent_on_the_wrong_endpoint(tmp_path):
    """This branch's own scenario with the providers swapped.

    A file that pins `fallback_model` and names no fallback endpoint has its
    fallback leg taken back to the primary — that is the whole point of the
    branch. `DEFAULTS["agent_fallback_model"]` is an id chosen for the NVIDIA
    leg the branch just removed, so leaving it in place had the agent, and only
    the agent, posting `nvidia/nemotron-3.5-super-vl-120b-a12b` to openrouter.ai
    permanently.

    A strict regression while it lasted: before there were two fallback fields
    the agent fell back to `fallback_model`, which keeps its OpenRouter `:free`
    spelling and works on that leg.
    """
    brain = _loaded(
        tmp_path,
        {
            "provider": "openrouter",
            "base_url": "https://openrouter.ai/api/v1",
            "api_key_env": "OPENROUTER_API_KEY",
            "fallback_model": "nvidia/nemotron-3-ultra-550b-a55b:free",
        },
    )

    assert config_module.fallback_leg(brain).base_url == "https://openrouter.ai/api/v1"
    # Falls through to the id the config was actually written with.
    assert config_module.agent_fallback(brain) == "nvidia/nemotron-3-ultra-550b-a55b:free"


def test_a_file_that_names_the_agent_fallback_keeps_it(tmp_path):
    """Blanking only the *default* is what makes the fall-through right. A value
    somebody typed is a choice and survives the branch."""
    brain = _loaded(
        tmp_path,
        {
            "base_url": "https://openrouter.ai/api/v1",
            "fallback_model": "vendor/prose:free",
            "agent_fallback_model": "vendor/tools:free",
        },
    )

    assert config_module.agent_fallback(brain) == "vendor/tools:free"


def test_a_disabled_fallback_stays_disabled_for_the_agent_too(tmp_path):
    """Sharper than the endpoint mismatch, and the same cause.
    `fallback_model: ""` means *disabled* — it is the spelling `README` and
    `firstrun` both use for a local setup. A defaulted `agent_fallback_model`
    was resurrecting a fallback the user had switched off, and pointing it at
    localhost."""
    brain = _loaded(
        tmp_path,
        {
            "provider": "ollama",
            "base_url": "http://localhost:11434/v1",
            "api_key_env": "",
            "fallback_model": "",
        },
    )

    assert config_module.agent_fallback(brain) == "", "switched off means switched off"


def test_naming_only_the_agent_fallback_keeps_the_endpoint_it_was_chosen_for(
    tmp_path,
):
    """Why `agent_fallback_model` is **not** in `_ENDPOINT_CHOICES`, though the
    symmetry with `fallback_model` is appealing.

    That one is there as a backward-compatibility claim about files written when
    `brain` had a single endpoint. This key is new, so there is nothing to
    protect — and membership actively hurt: naming only `agent_fallback_model`,
    which is exactly what `mj config --pick agent-fallback` does, took the
    branch, moved the fallback leg to the primary, and left the NVIDIA id just
    chosen pointed at OpenRouter. The feature's happy path produced the failure
    the branch exists to prevent.
    """
    brain = _loaded(tmp_path, {"agent_fallback_model": "nvidia/nemotron-3.5-bolt-e4b"})

    assert config_module.fallback_leg(brain).provider == "nvidia"
    assert config_module.agent_fallback(brain) == "nvidia/nemotron-3.5-bolt-e4b"


def test_the_shipped_default_still_matches_the_shipped_endpoint(tmp_path):
    """The control. A config that names nothing, and the one that names the
    fallback endpoint, both keep the measured default on the leg it was measured
    on."""
    for brain in ({}, {"fallback_base_url": "https://integrate.api.nvidia.com/v1"}):
        loaded = _loaded(tmp_path, brain)

        assert "nvidia.com" in config_module.fallback_leg(loaded).base_url
        assert config_module.agent_fallback(loaded) == (
            "nvidia/nemotron-3.5-super-vl-120b-a12b"
        )
