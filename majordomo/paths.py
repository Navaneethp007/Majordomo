"""Where Majordomo keeps its things.

Everything Majordomo owns lives under ``~/.majordomo``. The one file it writes
outside that directory is Claude Code's ``settings.json``, and only via
``majordomo.install`` — which backs it up first.
"""
from __future__ import annotations

import os
from pathlib import Path


def majordomo_home() -> Path:
    """Root of Majordomo's own state. Overridable for tests via MAJORDOMO_HOME."""
    override = os.environ.get("MAJORDOMO_HOME")
    if override:
        return Path(override)
    return Path.home() / ".majordomo"


def default_config_path() -> Path:
    return majordomo_home() / "config.yml"


def state_path() -> Path:
    """The append-only session event log written by the hook."""
    return majordomo_home() / "state.jsonl"


def error_log_path() -> Path:
    """Where the hook writes failures it swallowed. Never raises to the session."""
    return majordomo_home() / "error.log"


def activity_path() -> Path:
    """The append-only log of your own GitHub activity."""
    return majordomo_home() / "activity.jsonl"


def activity_fetched_path() -> Path:
    """When we last *asked* GitHub, which is not when you last did something.

    Kept apart from the log because they answer different questions: the log's
    newest entry is when you last pushed, and a quiet week would otherwise look
    exactly like a cold cache.
    """
    return majordomo_home() / "activity.fetched"


def failures_path() -> Path:
    """Model calls that failed, one JSON object per line.

    Separate from ``error_log_path``, which the Claude Code hook owns and writes
    from a context where an exception would break someone's editing session.
    This is the model path, and it exists because nothing on it recorded
    anything: a 400 on 2026-10-23 took a pasted transcript and six live requests
    to diagnose, because the provider's own explanation had been printed to a
    terminal and thrown away.

    A log rather than the transcript, deliberately. The provider's body is long,
    is not part of the conversation, and must not be replayed to the model or
    reach ``/build`` and the memory proposer — which is exactly why the stop
    message keeps it out. Here it is diagnostics, and safe to delete.
    """
    return majordomo_home() / "failures.jsonl"


def models_cache_path() -> Path:
    """Context windows read from the provider's model registry.

    A cache rather than configuration: the window is a fact about the model, so
    the only reason to keep a copy is to avoid asking again on every run. Safe
    to delete at any time — a missing file means one more HTTP request.

    Under ``majordomo_home()`` like everything else, which also means the
    autouse ``isolated_home`` fixture puts it in a temp directory for every
    test without any of them having to know it exists.
    """
    return majordomo_home() / "models.json"


def memory_dir() -> Path:
    """One file per remembered fact. See ``majordomo.memory``."""
    return majordomo_home() / "memory"


def memory_index_path() -> Path:
    """The one-line-per-memory index. Small enough to load on every turn."""
    return memory_dir() / "INDEX.md"


def chats_dir() -> Path:
    """Saved ``mj chat`` transcripts, one JSONL file per session."""
    return majordomo_home() / "chats"


def backup_path(stamp: str) -> Path:
    return majordomo_home() / "backups" / f"settings.{stamp}.json"


def claude_settings_path() -> Path:
    """Claude Code's user settings — the only file we write outside our home."""
    override = os.environ.get("CLAUDE_CONFIG_DIR")
    base = Path(override) if override else Path.home() / ".claude"
    return base / "settings.json"


def ensure_home() -> Path:
    home = majordomo_home()
    home.mkdir(parents=True, exist_ok=True)
    return home
