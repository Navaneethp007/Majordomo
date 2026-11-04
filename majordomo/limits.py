"""What the model will accept, asked rather than assumed.

Both compaction thresholds used to be constants:

    chat_compact_threshold_tokens  = 32_000
    agent_compact_threshold_tokens = 48_000

They describe a property of something else — the model's context window — so
they went stale in silence the moment a model changed. Which happened: on
2026-10-10 the agent model was replaced because OpenRouter's registry gave
``poolside/laguna-s-2.1:free`` an ``expiration_date`` of 2026-10-31, and the two
numbers had been chosen for models that by then did not exist. ``chat.py``
already states the principle, in a comment written about something else:
``chat_compact_threshold_tokens`` is configurable "because a context window is a
fact about your model".

── THE THREE STATES ──────────────────────────────────────────────────────────
``config.build`` cannot tell "key absent" from "key set to the default value":
``load`` deep-merges ``DEFAULTS`` *under* the file data before ``build`` ever
runs, so by then every key is present and the provenance is gone. Absence is
therefore not available to mean anything, and the distinction has to live in a
value. ``0`` is the only one spare:

====================  =======================================================
config says           behaviour
====================  =======================================================
any non-zero number   obeyed verbatim; no lookup is attempted at all
``0`` (the default)   derived from the model's context window
``0``, lookup failed  ``FALLBACK_*``, which is what shipped before this module
====================  =======================================================

``0``-means-something is the existing idiom for a numeric knob here —
``voice.trailing_silence_ms`` and ``voice.silence_rms`` both use it, because
both "depend on the speaker and the room, which no default can know". A context
window is the same kind of fact.

── WHY THE FALLBACKS LIVE HERE AND NOT IN ``config`` ─────────────────────────
Three copies of each literal used to exist: ``DEFAULTS``, the ``BrainConfig``
field default, and ``config.example.yml``. All three now say ``0``, and the real
number is here, once. It stopped being a configuration value and became a safety
net, which is a different kind of thing and belongs in different company.

── WHY NOT DO THIS IN ``config.build`` ───────────────────────────────────────
Ten test modules build a ``Config`` at *import* time, before any fixture is
active — so ``conftest.no_real_network`` could not intercept a fetch there, and
the suite would make real requests against the developer's own account during
collection. That is the exact failure that guard's docstring was written about.
``test_config.py`` also promises "no network" in its first line, and
``test_the_example_loads_and_agrees_with_the_defaults`` compares ``BrainConfig``
field by field — which process-external state would make nondeterministic.

So this module is asked at the point of use, the way ``agent`` resolves
``agent_model or chat_model`` and ``asr`` resolves the voice sentinels.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlparse

from majordomo.config import Config
from majordomo.paths import models_cache_path

#: What shipped before this module existed, kept as the answer when the window
#: cannot be discovered. Conservative in the safe direction on purpose: a
#: threshold too low folds history that did not need folding, which is lossy but
#: works, while one too high means the provider rejects the request outright.
#: These are safe for 13 of the 14 free tool-calling models on OpenRouter.
FALLBACK_CHAT_THRESHOLD = 32_000
FALLBACK_AGENT_THRESHOLD = 48_000

#: The ceiling on a derived threshold.
#:
#: Not a safety limit — a latency one. Folding at 90% of a 1,000,000-token
#: window *fits*, and means re-sending ~900,000 tokens every single turn. Past
#: this the per-request cost dominates whatever is gained by folding less.
MAX_THRESHOLD = 128_000

#: The floor. A window smaller than the reserve would otherwise derive to a
#: negative threshold, i.e. fold on every message forever.
MIN_THRESHOLD = 4_000

#: How many tokens one reply may use. ``llm`` sends this as ``max_tokens``.
#:
#: Here rather than in ``llm`` because the reserves below are partly *made* of
#: it: a reply budget and a history budget share one context window, so raising
#: one without lowering the other hands out the same room twice. Two constants
#: in two modules is how that would happen quietly, so there is one, and the
#: reserves are written as arithmetic on it.
#:
#: Was 4,096, a literal in the request payload. Two things it was too small for,
#: both measured against ``cohere/north-mini-code:free``:
#:
#: - A 12,450-character reply in a real conversation stopped mid-comment at
#:   ``const COOLDOWN_MS = 30000; //``. Dense code runs ~3 characters a token,
#:   so that is ~4,150 — the cap, not a choice the model made.
#: - **Reasoning tokens come out of the same budget.** On a trivial task, 206 of
#:   347 completion tokens were reasoning; every model configured here is
#:   reasoning-capable. So the budget for text the user actually sees was well
#:   under half of 4,096, and a long enough deliberation left nothing at all.
MAX_REPLY_TOKENS = 8_192

#: Room left below the window for everything that is not conversation.
#:
#: Measured rather than guessed, and expressed as arithmetic so the reply budget
#: cannot drift out of them. Chat carries the frozen system prefix (~3,485
#: tokens) and a reply. The agent carries its system prompt (589), its nine
#: tool schemas (1,552), a reply, and then tool results — the term that cannot
#: be derived, because ``for call in reply.tool_calls`` is unbounded and each
#: result can be ``tools.MAX_RESULT_CHARS``. Six of those is ~12,000 tokens.
#:
#: What keeps the unbounded term from mattering is that the agent's check runs
#: before *every* step, so an overshoot is at most one turn's worth.
#:
#: The prefix term was 2,000 and became 2,200 when ``delete_file`` was added on
#: 2026-10-27. Re-measuring found it had already drifted: the schemas were
#: 1,260 tokens when this was written and 1,447 before the ninth, because
#: earlier work lengthened ``write_file``'s and ``run_command``'s descriptions
#: to say things the model had been guessing at. 589 + 1,447 is 2,036, so the
#: term was overcommitted by 36 tokens before this change and by 141 after it.
#:
#: Harmless at these sizes against a 128,000-token threshold, and recorded
#: anyway, because "measured rather than guessed" is only true while someone
#: re-measures. A description is the cheapest thing in this package to lengthen
#: and the figure above is the one thing that notices.
CHAT_RESERVE = 4_000 + MAX_REPLY_TOKENS
AGENT_RESERVE = 2_200 + 12_000 + MAX_REPLY_TOKENS

#: How long a cached window is trusted. A context window changes when a model is
#: replaced, which is a thing that happens on the scale of months.
CACHE_MAX_AGE_HOURS = 24 * 7

#: Short on purpose. ``brain.timeout`` is 120 seconds, which is right for a
#: completion and absurd for a registry lookup standing between the user and
#: their first reply. ``firstrun.OLLAMA_TIMEOUT`` (0.3s) and
#: ``GitHubConfig.timeout`` (30s) are the two existing probe precedents.
REGISTRY_TIMEOUT = 5.0

#: Only this provider is ever asked. See ``_asks_openrouter``.
_OPENROUTER_HOST = "openrouter.ai"
_REGISTRY_URL = "https://openrouter.ai/api/v1/models"

#: Resolved windows, for this process.
#:
#: Not an optimisation. ``agent.run`` reads its threshold once per step, up to
#: ``max_turns``, so an unmemoised lookup would be a registry request per step.
#: Keyed by model id, holding ``None`` for "asked and could not find out" so a
#: failure is not retried on every one of those steps either. Single-shot
#: module state, the shape ``llm._client`` already uses.
_windows: dict[str, int | None] = {}


def _asks_openrouter(base_url: str) -> bool:
    """Is this configuration actually pointed at OpenRouter?

    ``brain.base_url`` is settable, and a local server is a supported setup —
    the test suite carries a keyless ``http://localhost:11434/v1`` Ollama
    config. Asking openrouter.ai about ``llama3.2`` would be wrong *and* would
    hand a third party a list of the models someone runs privately. So the
    registry is consulted only when the registry is the thing being used.

    **The host, parsed, not a substring.** This began as
    ``"openrouter.ai" in base_url``, which passed for every one of
    ``http://my-openrouter.ai.internal/v1``,
    ``http://openrouter.ai.attacker.test/v1`` and
    ``https://evil.example.com/?from=openrouter.ai`` — so the one check in this
    module whose whole job is not leaking model names was the weakest possible
    form of it. A private host with "openrouter.ai" anywhere in its name would
    have had its model ids sent to the real one.

    The failure direction stays conservative: anything unparseable is not
    OpenRouter, so it derives nothing and sends nothing.
    """
    host = (urlparse(base_url or "").hostname or "").lower()
    return host == _OPENROUTER_HOST or host.endswith(f".{_OPENROUTER_HOST}")


def _fetch_window(model: str, client=None) -> int | None:
    """The context window OpenRouter reports for exactly this model id.

    Shaped after ``firstrun.probe_ollama``, which solved the same problem: a
    network call that must never be the reason anything fails.

    - A lazy ``import httpx``, because importing it on the hook path was a
      measured 250ms regression and this module may be imported there.
    - An injectable ``client``, so the behaviour is tested rather than assumed.
    - ``except Exception``, which is **load-bearing rather than lazy**:
      ``conftest.no_real_network`` raises ``RuntimeError``, and an
      ``httpx.HTTPError`` clause would let that escape into the suite. Every
      distinguishable failure here has the same answer anyway.

    The model id is sent **verbatim, including any ``:free`` suffix**. Stripping
    it is not a normalisation, it is a different model:
    ``poolside/laguna-s-2.1`` reports a 1,048,576-token window where
    ``poolside/laguna-s-2.1:free`` reports 262,144. A threshold derived from the
    wrong one of those is four times too large.
    """
    try:
        if client is None:
            import httpx

            client = httpx
        response = client.get(
            f"{_REGISTRY_URL}/{model}/endpoints", timeout=REGISTRY_TIMEOUT
        )
        # A model that is not listed — a local id, a typo, a model that has been
        # withdrawn — answers 404. That is the ordinary case for a local setup,
        # not an error worth reporting.
        if getattr(response, "status_code", 0) != 200:
            return None
        data = (response.json() or {}).get("data") or {}
        windows = [
            endpoint.get("context_length")
            for endpoint in (data.get("endpoints") or [])
            if isinstance(endpoint, dict)
        ]
        usable = [int(w) for w in windows if isinstance(w, int) and w > 0]
        if not usable:
            return None
        # The smallest, not the largest. A request is routed to one provider and
        # we do not get to choose which, so the only window we can rely on is
        # the one every candidate can take.
        return min(usable)
    except Exception:
        return None


def _read_document(path: Path) -> dict:
    """The whole cache file as a dict, or ``{}``. Never raises.

    Shared by the two sections so that writing one does not drop the other —
    the windows and the expiry dates live in one file and are fetched at
    different times by different callers.
    """
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError:
        return {}
    try:
        decoded = json.loads(raw.lstrip("﻿"))
    except ValueError:
        return {}
    return decoded if isinstance(decoded, dict) else {}


def _write_document(document: dict, path: Path) -> None:
    """Replace the cache file with ``document``. Never raises.

    Written beside the target and then ``os.replace``d, the idiom
    ``jsonlog.rewrite`` states the reason for: ``os.replace`` is atomic only
    within a filesystem, so the temporary file cannot live in the system temp
    directory. A reader sees the old file or the new one, never half of either.
    """
    temporary = path.with_suffix(path.suffix + ".writing")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary.write_text(
            json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        os.replace(temporary, path)
    except OSError:
        # A cache that cannot be written only means we ask again next time.
        pass


def _read_cache(path: Path | None = None, now: datetime | None = None) -> dict:
    """Cached windows, or ``{}`` if absent, unreadable or stale. Never raises.

    Staleness is measured from an ISO stamp written into the file rather than
    from ``st_mtime``: a copy, a restore or a checkout changes the mtime without
    changing what the file says, and nothing else in this package trusts mtime
    either — ``activity.is_stale`` reads an explicit stamp for the same reason.
    """
    target = Path(path) if path is not None else models_cache_path()
    decoded = _read_document(target)
    fetched = _parse_at(str(decoded.get("fetched") or ""))
    if fetched is None:
        return {}
    moment = now or datetime.now(timezone.utc)
    if (moment - fetched) > timedelta(hours=CACHE_MAX_AGE_HOURS):
        return {}
    windows = decoded.get("windows")
    return windows if isinstance(windows, dict) else {}


def _parse_at(value: str) -> datetime | None:
    """As ``activity._parse_at``: a naive stamp is read as UTC."""
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _write_cache(
    windows: dict, path: Path | None = None, now: datetime | None = None
) -> None:
    """Replace the cache with what we now know. Never raises.

    Written beside the target and then ``os.replace``d, the idiom
    ``jsonlog.rewrite`` states the reason for: ``os.replace`` is atomic only
    within a filesystem, so the temporary file cannot live in the system temp
    directory. A reader therefore sees the old file or the new one, never half
    of either.
    """
    target = Path(path) if path is not None else models_cache_path()
    # Merged into whatever is already there, so writing the windows does not
    # drop the expiry section beside them.
    document = _read_document(target)
    document["fetched"] = (now or datetime.now(timezone.utc)).isoformat()
    document["windows"] = windows
    _write_document(document, target)


def context_window(
    model: str, base_url: str, client=None, path: Path | None = None
) -> int | None:
    """How many tokens this model accepts, or ``None`` if we cannot find out.

    Memory, then disk, then the network — and whatever the answer, it is
    remembered for the process so the per-step callers below ask once.

    ``_windows`` is keyed by model id with **no endpoint in the key**, which
    looks wrong now that `brain` has two legs and is not: the gate below returns
    ``None`` before the memo is touched for anything that is not OpenRouter, so
    every entry in it is an answer *from* OpenRouter by construction. Adding a
    ``base_url`` to the key would be dead complexity guarding a case that cannot
    arrive. Stated because the next reader will wonder, and because the
    invariant lives in the gate rather than in the cache.
    """
    if not model or not _asks_openrouter(base_url):
        return None
    if model in _windows:
        return _windows[model]

    cached = _read_cache(path)
    found = cached.get(model)
    if isinstance(found, int) and found > 0:
        _windows[model] = found
        return found

    fetched = _fetch_window(model, client=client)
    # Remembered even when it is `None`: the lookup failed, and `agent.run`
    # must not retry it once per step for the rest of the task.
    _windows[model] = fetched
    if fetched is not None:
        _write_cache({**cached, model: fetched}, path)
    return fetched


def _derive(window: int | None, reserve: int, fallback: int) -> int:
    """A window and a reserve, as a threshold."""
    if window is None:
        return fallback
    return max(MIN_THRESHOLD, min(window - reserve, MAX_THRESHOLD))


def chat_threshold(config: Config, client=None, path: Path | None = None) -> int:
    """When a conversation should fold its oldest turns.

    The configured value when there is one — checked before anything else, so an
    explicit number never costs a request.
    """
    configured = config.brain.chat_compact_threshold_tokens
    if configured:
        return configured
    window = context_window(
        config.brain.chat_model, config.brain.base_url, client=client, path=path
    )
    return _derive(window, CHAT_RESERVE, FALLBACK_CHAT_THRESHOLD)


def agent_threshold(config: Config, client=None, path: Path | None = None) -> int:
    """The same, for ``mj do`` and ``/agent``.

    Derived from the model the agent will actually use. ``agent.run`` resolves
    ``agent_model or chat_model`` — an unset ``agent_model`` means "use the chat
    model" — so deriving from the raw field would look up the empty string and
    fall back for a configuration that works perfectly.
    """
    configured = config.brain.agent_compact_threshold_tokens
    if configured:
        return configured
    model = config.brain.agent_model or config.brain.chat_model
    window = context_window(model, config.brain.base_url, client=client, path=path)
    return _derive(window, AGENT_RESERVE, FALLBACK_AGENT_THRESHOLD)


def describe(config: Config, role: str) -> tuple[int, str]:
    """A threshold and why it is that number, for ``mj config``.

    Here rather than in ``cli`` so the report cannot disagree with the code —
    the discipline ``_print_voice``'s docstring states: "re-deriving them here
    from the raw fields would let the report disagree with the code, which is
    worse than no report."
    """
    if role == "chat":
        configured = config.brain.chat_compact_threshold_tokens
        model = config.brain.chat_model
        resolved = chat_threshold(config)
    else:
        configured = config.brain.agent_compact_threshold_tokens
        model = config.brain.agent_model or config.brain.chat_model
        resolved = agent_threshold(config)

    if configured:
        return resolved, "set in your config"
    if not _asks_openrouter(config.brain.base_url):
        # Not a failure. Nothing was asked, on purpose — only OpenRouter has a
        # registry here, and sending a local setup's model names to it would be
        # a disclosure rather than a lookup. "Could not read" claimed an outage
        # for a configuration that is working exactly as intended, which is the
        # same distinction `_key_state` draws between "NOT SET" and
        # "none needed".
        # And say which setting states the real number. The threshold above is
        # an assumption being reported in the same column as measurements, so
        # the one thing worth adding is the way to replace it with a fact —
        # `FALLBACK_AGENT_THRESHOLD` is 48,000 whatever the model's window
        # actually is, and a model with a smaller one fails on a long task.
        setting = "chat" if role == "chat" else "agent"
        return resolved, (
            "default - no model registry for this provider; "
            f"brain.{setting}_compact_threshold_tokens states it"
        )
    window = context_window(model, config.brain.base_url)
    if window is None:
        return resolved, "fallback - could not read the model's context window"
    return resolved, f"derived from a {window:,}-token window"


#: The slim model listing, in the same cache file as the windows under its own
#: own stamp.
#:
#: Separately, because the two come from different endpoints for different
#: callers: a window is needed by every chat and agent start and costs 1.3 KB
#: from ``/models/{id}/endpoints``, while an expiry date appears **only** in the
#: 766 KB full listing and is wanted by one human-facing command. Sharing one
#: stamp would make a `mj config` run look like it had re-verified the windows.
_CATALOGUE_KEY = "catalogue"
_CATALOGUE_STAMP = "catalogue_fetched"


def _fetch_catalogue(client=None) -> dict[str, dict] | None:
    """Every listed model, slimmed to the fields anything here needs.

    One fetch, because there is one 766 KB payload and two callers wanted
    different parts of it. ``_fetch_expiries`` used to pull the whole listing and
    throw away all but ``id -> expiration_date``; the picker needs pricing,
    tool-calling support and a context length from the same response. Fetching
    it twice to read it twice would be the mistake, and keeping two cached copies
    of one payload would be two encodings of one fact.

    Slimmed rather than stored whole: ~470 models at five fields is tens of KB,
    the raw payload is three quarters of a megabyte, and `models.json` is
    documented as safe to delete rather than as an archive.

    Same shape as ``_fetch_window``: lazy import, injectable client, and
    ``except Exception`` because ``conftest.no_real_network`` raises
    ``RuntimeError`` and an ``httpx.HTTPError`` clause would let that escape
    into the suite.
    """
    try:
        if client is None:
            import httpx

            client = httpx
        response = client.get(_REGISTRY_URL, timeout=REGISTRY_TIMEOUT)
        if getattr(response, "status_code", 0) != 200:
            return None
        listed = (response.json() or {}).get("data") or []
        slim: dict[str, dict] = {}
        for model in listed:
            if not isinstance(model, dict) or not model.get("id"):
                continue
            pricing = model.get("pricing") or {}
            provider = model.get("top_provider") or {}
            entry = {
                # `top_provider.context_length` is the *advertised* figure and is
                # deliberately not what `_fetch_window` trusts — that takes the
                # smallest across endpoints, because a request is routed to one
                # provider and we do not get to choose which. Two different
                # facts, so they stay two fields with two sources.
                "context": provider.get("context_length")
                or model.get("context_length")
                or 0,
                "prompt": _as_price(pricing.get("prompt")),
                "completion": _as_price(pricing.get("completion")),
                "tools": "tools" in (model.get("supported_parameters") or []),
                # Does it answer in text at all?
                #
                # Found by looking at what the picker offered: `mj config --pick
                # chat` listed `google/lyria-3-clip-preview`, a *music*
                # generator, because it publishes no price and so looked free.
                # Its modality is `text+image->text+audio`, so the discriminator
                # is a non-text **output** rather than the inputs — a vision
                # model like `nemotron-3.5-super-vl` takes images and answers in
                # text, which is a perfectly good agent.
                #
                # Conservative in the safe direction: absent metadata counts as
                # usable, and only a positively-declared audio or image output
                # disqualifies. Excluding on absence would hide real models over
                # a field the registry simply did not fill in.
                "text": _answers_in_text(model.get("architecture") or {}),
            }
            if model.get("expiration_date"):
                # Present only when there is one, so `expiry_dates` can stay a
                # straight projection and a model with no date is *absent*
                # rather than carrying a null that reads as a claim.
                entry["expires"] = str(model["expiration_date"])
            slim[str(model["id"])] = entry
        return slim
    except Exception:
        return None


def _answers_in_text(architecture: dict) -> bool:
    """Is every declared output text? See ``_fetch_catalogue`` for why."""
    outputs = architecture.get("output_modalities") or []
    return not [kind for kind in outputs if kind != "text"]


def _as_price(value) -> float:
    """A published per-token price as a float. Unparseable means free.

    OpenRouter publishes these as decimal *strings* — ``{"prompt": "0.000002"}``
    — and a missing or malformed one is treated as 0 rather than as unknown,
    because the only consumer is a label and "free" beside a paid model would be
    a visible lie that someone would notice, where a blank would not.
    """
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def catalogue(
    base_url: str,
    client=None,
    path: Path | None = None,
    now: datetime | None = None,
) -> dict[str, dict]:
    """The slim model listing, cached. Empty when it cannot be found out.

    Its own ``_KEY``/``_STAMP`` pair beside ``windows``, for the reason the
    comment above them gives: sharing one stamp would make a run that only
    needed one of them look as though it had re-verified the other.
    """
    if not _asks_openrouter(base_url):
        return {}

    target = Path(path) if path is not None else models_cache_path()
    document = _read_document(target)
    stamp = _parse_at(str(document.get(_CATALOGUE_STAMP) or ""))
    moment = now or datetime.now(timezone.utc)
    fresh = stamp is not None and (moment - stamp) <= timedelta(
        hours=CACHE_MAX_AGE_HOURS
    )
    cached = document.get(_CATALOGUE_KEY)
    if fresh and isinstance(cached, dict):
        return {str(k): dict(v) for k, v in cached.items() if isinstance(v, dict)}

    fetched = _fetch_catalogue(client=client)
    if fetched is None:
        # The stale copy beats nothing: a withdrawal date does not move, and a
        # week-old price is nearer the truth than no price.
        if isinstance(cached, dict):
            return {str(k): dict(v) for k, v in cached.items() if isinstance(v, dict)}
        return {}

    document[_CATALOGUE_KEY] = fetched
    document[_CATALOGUE_STAMP] = moment.isoformat()
    _write_document(document, target)
    return fetched


def expiry_dates(
    base_url: str,
    client=None,
    path: Path | None = None,
    now: datetime | None = None,
) -> dict[str, str]:
    """When each model is due to be withdrawn, for the models that say.

    A projection over ``catalogue`` rather than its own fetch, since the date
    only ever came from the same listing. The contract is unchanged, including
    the one that matters: empty when it cannot be found out, which reads the
    same as "nothing is expiring" — deliberately, because a report that cannot
    reach the registry should say less rather than guess.

    This exists because the alternative was measured: a model was swapped in
    the defaults three weeks before its withdrawal date, the user's config
    pinned the old one, and nothing anywhere could have told them apart. The
    date was in the registry the whole time.
    """
    listing = catalogue(base_url, client=client, path=path, now=now)
    return {
        model: str(entry["expires"])
        for model, entry in listing.items()
        if entry.get("expires")
    }


#: Bare model listings, one section per host. See ``model_ids``.
#:
#: **Keyed by hostname**, unlike ``windows`` and ``catalogue`` above, and that is
#: the whole reason it is a separate section rather than a third use of either.
#: Those two hold answers from one registry by construction, so a bare model id
#: is a sufficient key for them. This one can hold answers from every provider a
#: config names, and the same id means different things on two of them:
#: ``config`` records the live pair — ``nvidia/nemotron-3-ultra-550b-a55b:free``
#: is OpenRouter's name for what NVIDIA calls ``nvidia/nemotron-3-ultra-550b-a55b``,
#: and ``nemotron-3-super-120b-a12b`` is alive on NVIDIA while OpenRouter 404s
#: it. One flat map shared by two registries would have them overwrite each
#: other under a single stamp, and the staler of the two would win by accident.
_LISTING_KEY = "listings"


def _fetch_model_ids(
    base_url: str, api_key: str | None, client=None
) -> list[str] | None:
    """``GET {base_url}/models``, as ids. ``None`` when it could not be asked.

    Same shape as ``_fetch_catalogue``: lazy import, injectable client, and
    ``except Exception`` because ``conftest.no_real_network`` raises
    ``RuntimeError`` and an ``httpx.HTTPError`` clause would let that escape
    into the suite.

    ``/models`` is the one registry route the OpenAI-compatible spec actually
    fixes, which is why this can be asked of anybody while ``_fetch_window``
    and ``endpoint_health`` cannot — those read ``/models/{id}/endpoints``, an
    OpenRouter invention with no equivalent elsewhere.
    """
    try:
        if client is None:
            import httpx

            client = httpx
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        response = client.get(
            f"{base_url.rstrip('/')}/models",
            headers=headers,
            timeout=REGISTRY_TIMEOUT,
        )
        if getattr(response, "status_code", 0) != 200:
            return None
        listed = (response.json() or {}).get("data") or []
        return [
            str(model["id"])
            for model in listed
            if isinstance(model, dict) and model.get("id")
        ]
    except Exception:
        return None


def model_ids(
    base_url: str,
    api_key_env: str = "",
    client=None,
    path: Path | None = None,
    now: datetime | None = None,
) -> list[str]:
    """Just the ids a provider publishes. Empty when it cannot be found out.

    The companion to ``catalogue`` for providers that publish a listing and
    nothing else. NVIDIA's ``/v1/models`` gives 85 models as
    ``{"id", "object", "created", "owned_by"}`` — no context length, no pricing,
    no ``supported_parameters`` — so there is nothing for ``RoleNeeds`` to
    filter on and the honest thing to return is the ids themselves.

    **Why this is not gated by ``_asks_openrouter`` and does not need to be.**
    That gate exists so a private model list is not handed to a third party:
    *"asking openrouter.ai about ``llama3.2`` would be wrong and would hand a
    third party a list of the models someone runs privately."* This asks the
    configured endpoint about **its own** models — the same host every
    completion already goes to — so no name reaches anywhere new. The gate's
    reasoning is about *which* host is asked, and here the answer is the only
    host that could answer.

    What it deliberately does **not** do is tell you whether a listed model is
    usable. Measured against the shipped NVIDIA leg: ``google/gemma-2b`` is
    listed and answers ``404 Not found for account``, ``nvidia/nemotron-3-embed-1b``
    is listed and is not on the chat route at all, and ``meta/llama-guard-4-12b``
    answers ``400 "auto" tool choice requires --enable-auto-tool-choice``. So a
    listing is a set of candidates, not a set of answers, and
    ``llm.verify_model`` is what closes the difference.
    """
    from majordomo import config as config_mod

    host = (urlparse(base_url or "").hostname or "").lower()
    if not host:
        # An unparseable base_url derives nothing and sends nothing, the same
        # conservative direction `_asks_openrouter` fails in.
        return []

    target = Path(path) if path is not None else models_cache_path()
    document = _read_document(target)
    sections = document.get(_LISTING_KEY)
    sections = dict(sections) if isinstance(sections, dict) else {}
    cached = sections.get(host)
    cached = cached if isinstance(cached, dict) else {}

    stamp = _parse_at(str(cached.get("at") or ""))
    moment = now or datetime.now(timezone.utc)
    fresh = stamp is not None and (moment - stamp) <= timedelta(
        hours=CACHE_MAX_AGE_HOURS
    )
    known = [str(name) for name in cached.get("ids") or []]
    if fresh and known:
        return known

    fetched = _fetch_model_ids(
        base_url, config_mod.resolve_api_key(api_key_env), client=client
    )
    if fetched is None:
        # The stale copy beats nothing, for the reason `catalogue` gives: a
        # listing changes on the scale of months, and a week-old set of ids is
        # nearer the truth than an empty one.
        return known

    sections[host] = {"at": moment.isoformat(), "ids": fetched}
    document[_LISTING_KEY] = sections
    _write_document(document, target)
    return fetched


def endpoint_health(model: str, base_url: str, client=None) -> bool | None:
    """Is any endpoint serving this model? ``None`` when it cannot be asked.

    ``None`` rather than ``False`` for "do not know", because the caller's
    answer differs: an unanswerable question must not block a choice, and a
    definite "nothing is serving this" should.

    The per-model route, which is the only place per-provider ``status`` lives —
    so this is affordable for one chosen model and impossible for a whole list.

    ``status: 0`` means serving. The other values are undocumented; OpenRouter's
    SDKs define the enum (0, -1, -2, -3, -5, -10) and name the constants
    ``EndpointStatusMinus5`` and so on, which says nothing. ``-5`` was
    established by asking: of 17 sampled free endpoints 14 were 0 and 3 were -5,
    and the one that could be tested answered ``404 Function '...': Not found for
    account``. That was `nemotron-3-super-120b-a12b`, which sat in the shipped
    defaults for weeks while its listing looked perfect.
    """
    if not model or not _asks_openrouter(base_url):
        return None
    try:
        if client is None:
            import httpx

            client = httpx
        response = client.get(
            f"{_REGISTRY_URL}/{model}/endpoints", timeout=REGISTRY_TIMEOUT
        )
        if getattr(response, "status_code", 0) != 200:
            return None
        endpoints = ((response.json() or {}).get("data") or {}).get("endpoints") or []
        if not endpoints:
            return None
        return any(
            endpoint.get("status", 0) == 0
            for endpoint in endpoints
            if isinstance(endpoint, dict)
        )
    except Exception:
        return None


def days_until(date_text: str, today: datetime | None = None) -> int | None:
    """Whole days from now until an ISO date, or ``None`` if it will not parse.

    Negative when the date has passed, which is worth reporting rather than
    hiding: a model past its date may still answer, right up until it does not.
    """
    moment = _parse_at(date_text)
    if moment is None:
        return None
    return (moment - (today or datetime.now(timezone.utc))).days


def free_requests(
    config: Config, client=None
) -> tuple[int, int] | None:
    """``(remaining, limit)`` of today's free-tier requests, or ``None``.

    **Never cached.** Every other number in this module describes the model and
    changes when the model does; this one changes with every request made, so a
    cached copy would be wrong almost immediately. ``mj config`` is interactive
    and occasional, which is the only caller that needs it.

    Costs nothing against the allowance it reports — ``/api/v1/key`` is
    metadata, not a completion. Verified: it answered while the account was
    already at zero remaining.

    The number is worth surfacing because the limit is **one pool shared by
    every free model on the account**, not a per-model quota. Measured:
    ``{"used": 51, "limit": 50, "remaining": 0}`` while two different models
    were configured. So an agent task, which is one request per step, can spend
    a fifth of a day's allowance — and the only way to learn that was to run
    out.
    """
    brain = config.brain
    if not _asks_openrouter(brain.base_url):
        return None
    try:
        from majordomo import config as config_mod

        key = config_mod.resolve_api_key(brain.api_key_env)
        if not key:
            return None
        if client is None:
            import httpx

            client = httpx
        response = client.get(
            "https://openrouter.ai/api/v1/key",
            headers={"Authorization": f"Bearer {key}"},
            timeout=REGISTRY_TIMEOUT,
        )
        if getattr(response, "status_code", 0) != 200:
            return None
        free = ((response.json() or {}).get("data") or {}).get(
            "free_model_daily_requests"
        )
        if not isinstance(free, dict):
            return None
        remaining = free.get("remaining")
        limit = free.get("limit")
        if not isinstance(remaining, int) or not isinstance(limit, int):
            return None
        return remaining, limit
    except Exception:
        return None


def forget() -> None:
    """Drop what this process has resolved.

    For tests. The docstring used to say "and for ``--refresh``", which was a
    promise about a flag that does not exist — the only ``--refresh`` in the
    package is ``mj activity``'s. And it would not have worked if it did: this
    clears the memo, while ``_read_cache`` would go on serving the same window
    off disk for up to ``CACHE_MAX_AGE_HOURS``, so the refresh would refresh
    nothing. A real one has to unlink the cache file as well, which is the
    change to make if the flag is ever wanted.
    """
    _windows.clear()
