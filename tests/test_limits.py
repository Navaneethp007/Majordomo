"""Tests for majordomo.limits — no network, and that is itself the point.

Both compaction thresholds were constants chosen for models that no longer
exist. They are derived now, which means this module sits between the
compaction code and a third-party HTTP endpoint — so most of what is worth
asserting here is about what happens when that endpoint is not there.

The suite's own `no_real_network` fixture is autouse and raises `RuntimeError`,
so **every one of the 1,689 other tests already exercises the fallback path.**
That is the regression test for the whole feature and it is free. What follows
is everything that is *not* covered by it.
"""
from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from majordomo import config as config_module, limits

CFG = config_module.build(config_module.DEFAULTS)


@pytest.fixture(autouse=True)
def forget_resolved_windows():
    """`limits` memoises per process, which outlives a test."""
    limits.forget()
    yield
    limits.forget()


class Registry:
    """A stand-in for OpenRouter, recording what it was asked.

    The `client` seam `limits` takes exists so this is testable rather than
    assumed — the same reason `firstrun.probe_ollama` has one.
    """

    def __init__(self, windows=None, status=200, raises=None):
        self.windows = windows or {}
        self.status = status
        self.raises = raises
        self.asked: list[str] = []

    def get(self, url, timeout=None):
        self.asked.append(url)
        if self.raises is not None:
            raise self.raises
        model = url.split("/api/v1/models/", 1)[1].rsplit("/endpoints", 1)[0]
        window = self.windows.get(model)
        if window is None:
            return _Response(404, {"error": {"message": "Not Found", "code": 404}})
        return _Response(
            self.status,
            {"data": {"id": model, "endpoints": [{"context_length": window}]}},
        )


class _Response:
    def __init__(self, status_code, payload):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        return self._payload


def _with(**brain) -> config_module.Config:
    return replace(CFG, brain=replace(CFG.brain, **brain))


# ---------------------------------------------------------------------------
# The three states
# ---------------------------------------------------------------------------


def test_a_configured_number_is_obeyed_and_costs_no_lookup():
    """Checked before anything else. A user who wrote a number down gets that
    number, and does not pay a round trip to be told so."""
    registry = Registry({"dots-studio/dots-3-note-preview:free": 512_000})

    threshold = limits.chat_threshold(
        _with(chat_compact_threshold_tokens=9_000), client=registry
    )

    assert threshold == 9_000
    assert registry.asked == []


def test_zero_derives_from_the_window():
    registry = Registry({"dots-studio/dots-3-note-preview:free": 512_000})

    threshold = limits.chat_threshold(CFG, client=registry)

    assert threshold == limits.MAX_THRESHOLD
    assert registry.asked == [
        "https://openrouter.ai/api/v1/models/dots-studio/dots-3-note-preview:free/endpoints"
    ]


def test_zero_with_a_failed_lookup_falls_back():
    """`0` means "work it out", not "work it out or die". The fallback is what
    shipped before this module, so a registry outage is not a behaviour change.
    """
    assert limits.chat_threshold(CFG, client=Registry()) == (
        limits.FALLBACK_CHAT_THRESHOLD
    )


def test_the_shipped_default_is_the_sentinel():
    """If `DEFAULTS` kept the old literal and `0` were opt-in, the feature would
    be off for everyone and `config.example.yml`'s promise — "delete any key and
    its default applies" — would quietly mean "get the stale constant"."""
    assert CFG.brain.chat_compact_threshold_tokens == 0
    assert CFG.brain.agent_compact_threshold_tokens == 0


# ---------------------------------------------------------------------------
# The gates, both of which prevent a request rather than filter a result
# ---------------------------------------------------------------------------


def test_a_local_server_is_never_asked_about_its_models():
    """`base_url` is a config value and a keyless local server is a supported
    setup. Asking openrouter.ai about `llama3.2` would be wrong, and would hand
    a third party the list of models somebody runs privately."""
    registry = Registry({"llama3.2": 131_072})

    threshold = limits.chat_threshold(
        _with(base_url="http://localhost:11434/v1", chat_model="llama3.2"),
        client=registry,
    )

    assert registry.asked == []
    assert threshold == limits.FALLBACK_CHAT_THRESHOLD


def test_an_empty_model_id_is_not_looked_up():
    assert limits.context_window("", CFG.brain.base_url) is None


@pytest.mark.parametrize(
    "base_url",
    [
        "http://my-openrouter.ai.internal/v1",
        "http://openrouter.ai.attacker.test/v1",
        "https://evil.example.com/?from=openrouter.ai",
        "https://openrouter.ai.example.com/v1",
    ],
)
def test_a_host_that_merely_contains_the_name_is_not_openrouter(base_url):
    """This check began as `"openrouter.ai" in base_url`, which passed for every
    one of these — so the one gate whose whole job is not leaking model ids was
    the weakest possible form of it. A company running
    `my-openrouter.ai.internal` would have had its private model names sent to
    the real openrouter.ai.
    """
    registry = Registry({"private/model": 131_072})

    threshold = limits.chat_threshold(
        _with(base_url=base_url, chat_model="private/model"), client=registry
    )

    assert registry.asked == []
    assert threshold == limits.FALLBACK_CHAT_THRESHOLD


@pytest.mark.parametrize(
    "base_url",
    ["https://openrouter.ai/api/v1", "https://api.openrouter.ai/v1"],
)
def test_the_real_host_and_its_subdomains_still_are(base_url):
    """Tightening it must not break the configuration everyone actually has."""
    registry = Registry({"m:free": 131_072})

    limits.chat_threshold(_with(base_url=base_url, chat_model="m:free"), client=registry)

    assert len(registry.asked) == 1


@pytest.mark.parametrize("base_url", ["", "not a url at all", "://broken"])
def test_an_unparseable_base_url_derives_nothing(base_url):
    """The failure direction stays conservative: if we cannot tell, we do not
    ask."""
    registry = Registry({"m:free": 131_072})

    threshold = limits.chat_threshold(
        _with(base_url=base_url, chat_model="m:free"), client=registry
    )

    assert registry.asked == []
    assert threshold == limits.FALLBACK_CHAT_THRESHOLD


# ---------------------------------------------------------------------------
# The arithmetic
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("window", [512_000, 256_000])
def test_a_large_window_is_capped_not_consumed(window):
    """Both of today's models land here, so the ceiling is what is actually
    observable — which is why the sub-ceiling cases below matter as much."""
    registry = Registry({"dots-studio/dots-3-note-preview:free": window})

    assert limits.chat_threshold(CFG, client=registry) == limits.MAX_THRESHOLD


@pytest.mark.parametrize("window", [131_072, 65_536, 40_000])
def test_a_window_below_the_ceiling_is_the_window_minus_the_reserve(window):
    """Written as arithmetic on the constants rather than as a literal.

    It was a literal, and raising the reply budget from 4,096 to 8,192 moved
    every reserve — so the test failed for a change that was correct. A number
    copied out of the source is a second copy of the source.
    """
    registry = Registry({"dots-studio/dots-3-note-preview:free": window})

    assert limits.chat_threshold(CFG, client=registry) == (
        window - limits.CHAT_RESERVE
    )


def test_the_measured_constants_are_what_they_are():
    """The canary the arithmetic tests cannot be.

    Expressing expectations as `window - CHAT_RESERVE` makes them immune to a
    deliberate change *and* to an accidental one. This is the one place a reserve
    moving has to be noticed and agreed to, so the numbers are written out.
    """
    assert limits.MAX_REPLY_TOKENS == 8_192
    assert limits.CHAT_RESERVE == 12_192        # 4,000 prefix + the reply
    assert limits.AGENT_RESERVE == 22_392       # 2,200 + 12,000 results + reply
    assert limits.MAX_THRESHOLD == 128_000


def test_the_small_window_the_old_constant_was_unsafe_for():
    """The motivating case, and the only one where deriving goes *down*.

    `liquid/lfm-2.5-2.6b:free` has a 65,536-token window, so the old 48,000
    constant let history grow to 73% of it — leaving the system prompt, the tool
    schemas, the reply and every tool result to share what was left. It is the
    one free tool-calling model small enough for that to matter, and the
    constant could not know which model it was describing.
    """
    registry = Registry({"liquid/lfm-2.5-2.6b:free": 65_536})

    threshold = limits.agent_threshold(
        _with(agent_model="liquid/lfm-2.5-2.6b:free"), client=registry
    )

    assert threshold == 65_536 - limits.AGENT_RESERVE
    assert threshold < limits.FALLBACK_AGENT_THRESHOLD


def test_the_ceiling_is_a_latency_limit_not_a_safety_one():
    """A million-token window *fits* a 980,000-token threshold. It also means
    re-sending most of a million tokens every turn."""
    registry = Registry({"dots-studio/dots-3-note-preview:free": 1_000_000})

    assert limits.chat_threshold(CFG, client=registry) == limits.MAX_THRESHOLD


def test_a_window_smaller_than_the_reserve_clamps_instead_of_going_negative():
    """Otherwise the threshold is negative and every message folds, forever."""
    registry = Registry({"tiny/model:free": 4_096})

    threshold = limits.agent_threshold(
        _with(agent_model="tiny/model:free"), client=registry
    )

    assert threshold == limits.MIN_THRESHOLD


def test_the_agent_folds_sooner_than_chat_from_the_same_window():
    """Which inverts the two constants this replaced, deliberately.

    They were 48,000 for the agent against 32,000 for chat, on the reasoning
    that an agent turn is bigger than a chat turn. True, and the wrong
    conclusion: a bigger turn is a reason to leave *more* room, not to let
    history grow further into it. An agent step has to fit a reply, nine tool
    schemas and however many tool results the model asked for; a chat turn fits
    a reply. So the agent reserves more and therefore folds earlier.
    """
    registry = Registry({"m:free": 131_072})

    chat = limits.chat_threshold(_with(chat_model="m:free"), client=registry)
    limits.forget()
    agent = limits.agent_threshold(
        _with(agent_model="m:free", chat_model="m:free"), client=registry
    )

    assert agent < chat
    assert chat - agent == limits.AGENT_RESERVE - limits.CHAT_RESERVE


# ---------------------------------------------------------------------------
# Which model's window applies
# ---------------------------------------------------------------------------


def test_an_unset_agent_model_derives_from_the_chat_model():
    """`agent.run` resolves `agent_model or chat_model`, so deriving from the
    raw field would look up the empty string and fall back for a configuration
    that works perfectly."""
    registry = Registry({"dots-studio/dots-3-note-preview:free": 262_144})

    threshold = limits.agent_threshold(_with(agent_model=""), client=registry)

    assert registry.asked == [
        "https://openrouter.ai/api/v1/models/dots-studio/dots-3-note-preview:free/endpoints"
    ]
    assert threshold == limits.MAX_THRESHOLD


def test_the_free_suffix_is_sent_verbatim():
    """Not a normalisation — a different model. `poolside/laguna-s-2.1` reported
    a 1,048,576-token window where `poolside/laguna-s-2.1:free` reported
    262,144, so stripping the suffix derives a threshold four times too large.
    """
    registry = Registry({"vendor/model:free": 262_144})

    limits.agent_threshold(_with(agent_model="vendor/model:free"), client=registry)

    assert registry.asked[0].endswith("vendor/model:free/endpoints")


def test_the_smallest_provider_window_is_the_one_that_counts():
    """A request goes to one provider and we do not choose which, so the only
    window that can be relied on is the one every candidate can take."""
    registry = Registry()
    registry.get = lambda url, timeout=None: _Response(
        200,
        {"data": {"endpoints": [
            {"context_length": 1_000_000},
            {"context_length": 131_072},
        ]}},
    )

    assert limits.context_window("m:free", CFG.brain.base_url, client=registry) == (
        131_072
    )


# ---------------------------------------------------------------------------
# Every failure shape falls back, including the one the test guard raises
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "failure",
    [
        RuntimeError("this test tried to make a real HTTP request"),
        TimeoutError("timed out"),
        ValueError("not json"),
        OSError("network unreachable"),
    ],
    ids=["the-suites-own-guard", "timeout", "unparseable", "no-network"],
)
def test_any_failure_falls_back(failure):
    """`RuntimeError` first, deliberately. `conftest.no_real_network` raises it,
    and an `except httpx.HTTPError` clause would let it escape — which would
    turn a registry outage into a crash *and* redden the suite. That is why the
    fetch catches bare `Exception`.
    """
    assert limits.chat_threshold(CFG, client=Registry(raises=failure)) == (
        limits.FALLBACK_CHAT_THRESHOLD
    )


def test_a_response_with_no_usable_window_falls_back():
    registry = Registry()
    registry.get = lambda url, timeout=None: _Response(
        200, {"data": {"endpoints": [{"context_length": None}, {}]}}
    )

    assert limits.chat_threshold(CFG, client=registry) == (
        limits.FALLBACK_CHAT_THRESHOLD
    )


# ---------------------------------------------------------------------------
# Memoisation, which is correctness here rather than speed
# ---------------------------------------------------------------------------


def test_thirty_reads_cost_one_lookup():
    """`agent.run` reads its threshold once per step, up to `max_turns`. Without
    memoisation that is a registry request per step of every task."""
    registry = Registry({"dots-studio/dots-3-note-preview:free": 512_000})

    for _ in range(30):
        limits.chat_threshold(CFG, client=registry)

    assert len(registry.asked) == 1


def test_a_failed_lookup_is_not_retried_every_step():
    """The same reasoning in the case that matters more: an outage must not cost
    one request per step for the length of a task. Same shape as
    `Outcome.compaction_failed` — try once, carry on, do not keep trying."""
    registry = Registry(raises=RuntimeError("down"))

    for _ in range(30):
        limits.chat_threshold(CFG, client=registry)

    assert len(registry.asked) == 1


# ---------------------------------------------------------------------------
# The cache
# ---------------------------------------------------------------------------


def test_the_window_is_cached_and_read_back_without_a_lookup(tmp_path):
    cache = tmp_path / "models.json"
    registry = Registry({"dots-studio/dots-3-note-preview:free": 512_000})

    limits.chat_threshold(CFG, client=registry, path=cache)
    limits.forget()
    again = limits.chat_threshold(CFG, client=Registry(), path=cache)

    assert again == limits.MAX_THRESHOLD      # the empty registry was not needed
    assert json.loads(cache.read_text(encoding="utf-8"))["windows"] == {
        "dots-studio/dots-3-note-preview:free": 512_000
    }


def test_a_cache_past_its_age_is_ignored(tmp_path):
    """A window changes when a model is replaced, which happens on the scale of
    months — so the TTL is long, but it has to exist or a swap is invisible."""
    cache = tmp_path / "models.json"
    stale = datetime.now(timezone.utc) - timedelta(
        hours=limits.CACHE_MAX_AGE_HOURS + 1
    )
    cache.write_text(
        json.dumps({"fetched": stale.isoformat(), "windows": {"m:free": 999_999}}),
        encoding="utf-8",
    )

    assert limits._read_cache(path=cache) == {}


def test_a_cache_within_its_age_is_used(tmp_path):
    cache = tmp_path / "models.json"
    cache.write_text(
        json.dumps(
            {
                "fetched": datetime.now(timezone.utc).isoformat(),
                "windows": {"m:free": 999_999},
            }
        ),
        encoding="utf-8",
    )

    assert limits._read_cache(path=cache) == {"m:free": 999_999}


def test_staleness_comes_from_the_stamp_not_the_file_time(tmp_path):
    """A copy, a restore or a checkout changes `st_mtime` without changing what
    the file says. Nothing else in this package trusts mtime either."""
    cache = tmp_path / "models.json"
    stale = datetime.now(timezone.utc) - timedelta(days=400)
    cache.write_text(
        json.dumps({"fetched": stale.isoformat(), "windows": {"m:free": 1}}),
        encoding="utf-8",
    )
    # Freshly written, so its mtime is now; only the stamp says otherwise.
    assert limits._read_cache(path=cache) == {}


@pytest.mark.parametrize(
    "content",
    ["", "not json at all", "[]", '{"windows": {"m": 1}}', '{"fetched": "soon"}'],
    ids=["empty", "garbage", "a-list", "no-stamp", "unparseable-stamp"],
)
def test_an_unusable_cache_is_ignored_rather_than_fatal(tmp_path, content):
    """A cache is an optimisation. Every way it can be wrong has the same
    answer: ask again."""
    cache = tmp_path / "models.json"
    cache.write_text(content, encoding="utf-8")

    assert limits._read_cache(path=cache) == {}


def test_a_missing_cache_is_not_an_error(tmp_path):
    assert limits._read_cache(path=tmp_path / "nothing.json") == {}


def test_a_cache_that_cannot_be_written_does_not_break_the_lookup(tmp_path):
    """"A cache that cannot be written only means we ask again next time" — so
    an unwritable directory must not cost the user their answer."""
    registry = Registry({"dots-studio/dots-3-note-preview:free": 512_000})

    threshold = limits.chat_threshold(
        CFG, client=registry, path=tmp_path / "no" / "such" / "dir" / "x.json"
    )

    assert threshold == limits.MAX_THRESHOLD


def test_the_cache_is_replaced_atomically(tmp_path):
    """Written beside the target then `os.replace`d, the idiom `jsonlog.rewrite`
    states the reason for. A reader sees the old file or the new one."""
    cache = tmp_path / "models.json"

    limits._write_cache({"m:free": 1}, path=cache)

    assert json.loads(cache.read_text(encoding="utf-8"))["windows"] == {"m:free": 1}
    assert not list(tmp_path.glob("*.writing"))      # nothing left behind


def test_the_cache_keeps_models_it_already_knew(tmp_path):
    """Two roles, two lookups, one file — the second must not erase the first."""
    cache = tmp_path / "models.json"
    registry = Registry(
        {
            "dots-studio/dots-3-note-preview:free": 512_000,
            "cohere/north-mini-code:free": 256_000,
        }
    )

    limits.chat_threshold(CFG, client=registry, path=cache)
    limits.agent_threshold(CFG, client=registry, path=cache)

    assert set(json.loads(cache.read_text(encoding="utf-8"))["windows"]) == {
        "dots-studio/dots-3-note-preview:free",
        "cohere/north-mini-code:free",
    }


# ---------------------------------------------------------------------------
# Withdrawal dates
#
# A model was swapped in the defaults three weeks before its date, a config
# pinned the old one, and nothing anywhere could tell the two apart — while the
# date sat in the registry the whole time.
# ---------------------------------------------------------------------------


class Listing:
    """The full registry, which is the only place `expiration_date` appears."""

    def __init__(self, models=None, status=200, raises=None):
        self.models = models or {}
        self.status = status
        self.raises = raises
        self.asked: list[str] = []

    def get(self, url, timeout=None, headers=None):
        self.asked.append(url)
        if self.raises is not None:
            raise self.raises
        return _Response(
            self.status,
            {
                "data": [
                    {"id": mid, "expiration_date": date}
                    for mid, date in self.models.items()
                ]
            },
        )


def test_the_expiry_dates_come_from_the_listing(tmp_path):
    """Not the per-model route — checked, and it carries only architecture,
    pricing and endpoints. This is the one thing worth the 766 KB call."""
    listing = Listing({"a/b:free": "2026-12-31"})

    dates = limits.expiry_dates(
        CFG.brain.base_url, client=listing, path=tmp_path / "c.json"
    )

    assert dates == {"a/b:free": "2026-12-31"}
    assert listing.asked == ["https://openrouter.ai/api/v1/models"]


def test_a_model_with_no_date_is_simply_absent(tmp_path):
    """Most models have none, and a row saying "expires: never" for every one of
    them would train a reader to stop looking at the column that matters."""
    listing = Listing()
    listing.get = lambda url, timeout=None, headers=None: _Response(
        200, {"data": [{"id": "a/b:free"}, {"id": "c/d:free", "expiration_date": None}]}
    )

    assert limits.expiry_dates(
        CFG.brain.base_url, client=listing, path=tmp_path / "c.json"
    ) == {}


def test_the_dates_are_cached(tmp_path):
    cache = tmp_path / "c.json"
    limits.expiry_dates(
        CFG.brain.base_url, client=Listing({"a/b:free": "2026-12-31"}), path=cache
    )

    second = Listing()
    dates = limits.expiry_dates(CFG.brain.base_url, client=second, path=cache)

    assert dates == {"a/b:free": "2026-12-31"}
    assert second.asked == []


def test_a_stale_date_beats_no_date(tmp_path):
    """A withdrawal date does not move, so a week-old answer is still the right
    answer — and a registry outage should not make an expiring model look safe.
    """
    cache = tmp_path / "c.json"
    long_ago = datetime.now(timezone.utc) - timedelta(days=365)
    limits.expiry_dates(
        CFG.brain.base_url,
        client=Listing({"a/b:free": "2026-12-31"}),
        path=cache,
        now=long_ago,
    )

    dates = limits.expiry_dates(
        CFG.brain.base_url, client=Listing(raises=RuntimeError("down")), path=cache
    )

    assert dates == {"a/b:free": "2026-12-31"}


def test_writing_the_dates_does_not_drop_the_windows(tmp_path):
    """They share one file and are fetched at different times by different
    callers, so each write has to merge rather than replace."""
    cache = tmp_path / "c.json"
    limits.chat_threshold(
        CFG,
        client=Registry({"dots-studio/dots-3-note-preview:free": 512_000}),
        path=cache,
    )

    limits.expiry_dates(
        CFG.brain.base_url, client=Listing({"a/b:free": "2026-12-31"}), path=cache
    )

    document = json.loads(cache.read_text(encoding="utf-8"))
    assert document["windows"] == {"dots-studio/dots-3-note-preview:free": 512_000}
    # The dates live in the slim catalogue now, because they only ever came from
    # the same 766 KB listing the picker reads — one fetch, one cached copy, one
    # encoding of the fact. The property under test is unchanged: each section's
    # write merges rather than replaces.
    assert document["catalogue"]["a/b:free"]["expires"] == "2026-12-31"


def test_a_local_setup_is_not_asked_about_expiry(tmp_path):
    listing = Listing({"a/b:free": "2026-12-31"})

    assert (
        limits.expiry_dates(
            "http://localhost:11434/v1", client=listing, path=tmp_path / "c.json"
        )
        == {}
    )
    assert listing.asked == []


def test_days_until_counts_forwards_and_backwards():
    """Whole days, floored — so the answer shrinks by one as a day wears on,
    which is the right direction for a deadline."""
    midnight = datetime(2026, 10, 11, tzinfo=timezone.utc)
    afternoon = datetime(2026, 10, 11, 14, 25, tzinfo=timezone.utc)

    assert limits.days_until("2026-12-31", midnight) == 81
    assert limits.days_until("2026-12-31", afternoon) == 80
    assert limits.days_until("2026-10-12", afternoon) == 0      # later today
    assert limits.days_until("2026-09-11", afternoon) < 0       # already gone
    assert limits.days_until("not a date", afternoon) is None


# ---------------------------------------------------------------------------
# Today's free allowance
# ---------------------------------------------------------------------------


class Account:
    def __init__(self, free=None, status=200, raises=None):
        self.free = free
        self.status = status
        self.raises = raises
        self.asked: list[str] = []

    def get(self, url, timeout=None, headers=None):
        self.asked.append(url)
        if self.raises is not None:
            raise self.raises
        return _Response(self.status, {"data": {"free_model_daily_requests": self.free}})


def test_the_free_allowance_is_read_from_the_account(monkeypatch):
    """One pool shared by every free model, not a per-model quota — measured at
    `used 51, limit 50` with two different models configured."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-x")
    account = Account({"used": 51, "limit": 50, "remaining": 0})

    assert limits.free_requests(CFG, client=account) == (0, 50)
    assert account.asked == ["https://openrouter.ai/api/v1/key"]


def test_the_allowance_is_never_cached(monkeypatch, tmp_path):
    """Every other number here describes the model and changes when the model
    does. This one changes with every request made, so a cached copy would be
    wrong almost immediately."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-x")
    account = Account({"used": 1, "limit": 50, "remaining": 49})

    limits.free_requests(CFG, client=account)
    limits.free_requests(CFG, client=account)

    assert len(account.asked) == 2


def test_no_key_means_no_question(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    account = Account({"used": 1, "limit": 50, "remaining": 49})

    assert limits.free_requests(CFG, client=account) is None
    assert account.asked == []


def test_a_local_setup_is_not_asked_about_its_allowance(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-x")
    account = Account({"used": 1, "limit": 50, "remaining": 49})

    assert (
        limits.free_requests(
            _with(base_url="http://localhost:11434/v1"), client=account
        )
        is None
    )
    assert account.asked == []


@pytest.mark.parametrize(
    "payload",
    [None, {}, {"remaining": "lots", "limit": 50}, {"remaining": 3}],
    ids=["absent", "empty", "not-a-number", "no-limit"],
)
def test_an_unreadable_allowance_is_reported_as_unknown(monkeypatch, payload):
    """A paid account has no `free_model_daily_requests` at all, and a report
    should say nothing rather than invent a number."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-x")

    assert limits.free_requests(CFG, client=Account(payload)) is None


def test_a_failed_lookup_is_silent(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-x")

    assert limits.free_requests(
        CFG, client=Account(raises=RuntimeError("guard"))
    ) is None


# ---------------------------------------------------------------------------
# What `mj config` prints comes from here
# ---------------------------------------------------------------------------


def test_describe_reports_a_configured_value_as_configured():
    threshold, why = limits.describe(
        _with(chat_compact_threshold_tokens=7_000), "chat"
    )

    assert threshold == 7_000
    assert "config" in why


def test_describe_names_the_window_it_derived_from(tmp_path):
    cache = tmp_path / "models.json"
    limits._write_cache({"dots-studio/dots-3-note-preview:free": 512_000}, path=cache)
    # Warm the memo through the cache, since `describe` takes no client seam —
    # it is a reporter, and giving it one would be a second way to resolve.
    limits.chat_threshold(CFG, path=cache)

    threshold, why = limits.describe(CFG, "chat")

    assert threshold == limits.MAX_THRESHOLD
    assert "512,000" in why and "derived" in why


def test_describe_tells_a_local_setup_apart_from_an_outage():
    """"Could not read" claimed a failure for a configuration working exactly
    as intended. Nothing was asked, on purpose — the same distinction
    `_key_state` draws between "NOT SET" and "none needed"."""
    _threshold, why = limits.describe(
        _with(base_url="http://localhost:11434/v1", chat_model="llama3.2"), "chat"
    )

    assert "no model registry" in why
    assert "could not" not in why


def test_describe_says_so_when_it_is_only_a_fallback():
    threshold, why = limits.describe(CFG, "agent")

    assert threshold == limits.FALLBACK_AGENT_THRESHOLD
    assert "fallback" in why


def test_describe_and_the_consumers_cannot_disagree():
    """One resolver, two callers. `_print_voice`'s docstring states the rule:
    re-deriving a reported value from the raw fields would let the report
    disagree with the code, which is worse than no report."""
    registry = Registry({"dots-studio/dots-3-note-preview:free": 512_000})
    used = limits.chat_threshold(CFG, client=registry)

    reported, _why = limits.describe(CFG, "chat")

    assert reported == used


def test_the_report_is_plain_ascii_on_one_line():
    """It goes through `safe_print` to a console that may be cp437, into a
    fixed-width two-column layout."""
    for role in ("chat", "agent"):
        _threshold, why = limits.describe(CFG, role)
        assert why.isascii()
        assert "\n" not in why
