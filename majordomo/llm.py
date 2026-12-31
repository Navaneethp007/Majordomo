"""The brain — an OpenAI-compatible chat endpoint, pointed at OpenRouter.

Lifted from Voicelog's ``llm.py`` — one POST and a typed exception per failure
mode, so the caller can decide between "warn and degrade" and "stop".

Two things have since been added, both learned here.

**``model`` is an argument, not a config field.** Majordomo runs the same
endpoint under four roles — worker, fuser, reducer, chat — and the point of the
config layout is that each role's model swaps without touching code.

**The retry policy distinguishes what is worth retrying.** Voicelog's version
tried twice with no delay, which turns out to be the same as trying once:
OpenRouter's free models sit behind a shared provider pool, and its 429 carries
``retry-after: 5``. Retrying instantly against that is guaranteed to fail, so
every 429 was effectively a single attempt with a cosmetic second. We now wait
what the server asks for, and only for statuses a wait can actually fix — a 403
("only available on agentic harnesses") and a 404 are permanent, and retrying
them just adds latency to a certain failure.
"""
from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx

from dataclasses import dataclass, replace

from majordomo import config as config_mod
from majordomo import limits
from majordomo.config import BrainConfig


class MissingApiKey(Exception):
    """The configured API key env var is not set. Unrecoverable — we stop."""


class LLMError(Exception):
    """A request failed after all retries. Recoverable — the caller degrades.

    ``status`` carries the HTTP status when there was one, so ``_explain`` can
    tell a permanent failure from a transient one without parsing it back out of
    the message. Kept as an attribute rather than threaded through the dozen
    places that display an ``LLMError``: the advice ends up *in* the message, so
    every existing caller shows it without knowing it exists.

    ``headline`` is the same idea for the opposite problem. The message is
    deliberately long — a provider's raw body is sometimes the only diagnostic
    there is — but some surfaces cannot take a long one: a fixed-width column,
    and a conversation transcript that is replayed to the model and restored by
    ``--resume``. Those need the one-line form, and
    ``str(exc).split("\\n")[0]`` is parsing back what was formatted in, which is
    the defect shape this project has fixed three times. So each site that
    *composes* a message also states its headline.

    It defaults to the message because most messages are already a single line
    — a transport error, a quota sentence — and for those the two are genuinely
    the same string. Passing it is only required where the message grew a body.
    """

    def __init__(
        self, message: str, status: int | None = None, headline: str = ""
    ) -> None:
        super().__init__(message)
        self.status = status
        self.headline = headline or message


#: Past this the failure log is trimmed to its most recent half.
#:
#: Bounded because nothing else prunes it and a provider having a bad hour can
#: write a lot of bodies. Half rather than all, so a trim does not throw away
#: the context around the failure that prompted someone to look.
FAILURE_LOG_MAX_BYTES = 1_000_000

#: How much of a provider's body is worth keeping. Generous next to the 300 the
#: *message* carries, because this is the file someone opens precisely when the
#: headline was not enough — the 2026-10-23 diagnosis needed the nested `raw`
#: field, which sits past 300 characters.
FAILURE_BODY_CHARS = 2_000


def record_failure(
    model: str,
    status: int | None,
    body: str,
    *,
    messages: list[dict] | None = None,
    tools: bool = False,
    base_url: str = "",
    path: Path | None = None,
    now: datetime | None = None,
) -> None:
    """Append one failed model call to the failure log. **Never raises.**

    Nothing on the model path recorded anything, and the cost was measured: a
    400 that killed an agent task left no trace anywhere. The transcript had
    none — a failed chat turn is rolled back, and the stop message deliberately
    prints the provider's body without storing it — so diagnosing it took a
    pasted terminal and six live requests to reproduce.

    What is logged is chosen to answer the question that was actually hard:
    *what did the provider object to?* The body carries the answer, and the
    request **shape** rather than the request says whether the conversation was
    the suspect, without putting the user's code and prompts in a second file.

    Never raises, for the reason ``state``'s docstring gives about the hook: a
    log is housekeeping, and housekeeping must not be the reason a call fails.
    """
    from majordomo import jsonlog
    from majordomo.paths import failures_path

    target = Path(path) if path is not None else failures_path()
    record = {
        "at": (now or datetime.now(timezone.utc)).isoformat(),
        "model": model,
        "status": status,
        "body": body[:FAILURE_BODY_CHARS],
        # The shape, not the content. Enough to tell "the conversation was too
        # big" from "the conversation was malformed" from "the key is wrong".
        # Which endpoint answered. A model id alone stopped being enough once
        # the fallback could live on a second provider: the same id reached two
        # ways gives two different 404s, and "whose registry said this?" is the
        # first question anyone opening this file will have.
        "base_url": base_url,
        "messages": len(messages) if messages is not None else None,
        "chars": sum(len(json.dumps(m, default=str)) for m in messages)
        if messages is not None
        else None,
        "tools": tools,
    }
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        # `json.dumps` escapes every newline in the body, so one failure is
        # always one line — the property `state.append_event` relies on and the
        # reason a provider's multi-line JSON can live here at all.
        with open(target, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        if jsonlog.is_large(target, FAILURE_LOG_MAX_BYTES):
            _trim_failures(target)
    except OSError:
        pass


def _trim_failures(target: Path) -> None:
    """Keep the newest half. Never raises.

    Written beside the target then `os.replace`d, the idiom `jsonlog.rewrite`
    states the reason for — atomic only within a filesystem, so the temporary
    file cannot live in the system temp directory.
    """
    try:
        lines = target.read_text(encoding="utf-8").splitlines(keepends=True)
        keep = lines[len(lines) // 2 :]
        temporary = target.with_suffix(target.suffix + ".trimming")
        temporary.write_text("".join(keep), encoding="utf-8")
        os.replace(temporary, target)
    except OSError:
        pass


def as_text(value: object) -> str:
    """A provider's ``content`` field as text that can survive being stored.

    Two rules, in one place because there were four copies of the first and
    nowhere holding the second.

    **Not a string is empty.** Free-tier models return ``content: null`` on a
    filtered or empty completion, which used to push an ``AttributeError`` up
    through the agent loop.

    **A lone surrogate is replaced.** ``json.loads`` turns a ``\\ud83d`` escape
    into a real lone surrogate, so a reply can carry one with no console
    anywhere near it — and nothing downstream can encode one. The request body
    raises ``UnicodeEncodeError: surrogates not allowed``, and so does
    ``session.save``, which writes with ``ensure_ascii=False``. One broken
    escape in one reply therefore makes a conversation **unsendable and
    unsaveable from then on**, which is as close to unrecoverable as this
    program gets:

        the model call failed: ... ('utf-8' codec can't encode characters in
        position 36585-36586: surrogates not allowed)
        [your message was not sent]

    Replaced rather than refused, and that direction is deliberate: a glyph
    turning into ``?`` is a cosmetic loss, while a turn nobody can send or save
    takes the conversation with it. The same trade ``cli.safe_print`` makes for
    the console, and ``keys`` makes for the line being typed — this is the third
    place the rule is needed and the first where losing is permanent.
    """
    if not isinstance(value, str):
        return ""
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return value.encode("utf-8", errors="replace").decode("utf-8")
    return value


def headline_of(exc: Exception) -> str:
    """The one-line form of a failure, whatever kind of failure it is.

    ``LLMError`` carries a headline; ``MissingApiKey`` and a bare transport
    error are already one line and are their own. Callers that print into a
    fixed-width column or store a line in a transcript ask here rather than
    knowing which exception types have the attribute.
    """
    headline = getattr(exc, "headline", "")
    return headline if isinstance(headline, str) and headline else str(exc)


class _Unexpected(ValueError):
    """A 2xx whose body is not the shape the API promises.

    A ``ValueError`` so the retry loop's existing ``except`` still catches it,
    but carrying its own headline: the message has to hold 300 characters of
    body to be diagnostic at all, and the loop must not pair that body's
    headline with a *later* attempt's failure.
    """

    def __init__(self, message: str, headline: str) -> None:
        super().__init__(message)
        self.headline = headline


class RateLimited(LLMError):
    """The account's per-minute allowance is spent. Waiting is short and works.

    A sibling of ``QuotaExhausted`` rather than the same thing, because the
    answer differs in the one way that matters: a daily cap means stop, and this
    means wait a few seconds. Both are account-wide, so both must get past the
    fallback — a second model shares the same pool and fails identically.

    An ``LLMError`` subclass so every existing caller still degrades rather than
    crashing, and so ``agent.run`` reports it the way it reports anything else.
    """


class QuotaExhausted(LLMError):
    """The account's free allowance is spent. Waiting is the only remedy.

    An ``LLMError`` subclass so every existing caller still degrades rather than
    crashing, but distinguished because the response differs: there is nothing
    to retry and no other model to try, so the only useful thing to do is say
    when it comes back.
    """


#: How many times to send the request in total.
MAX_ATTEMPTS = 3

#: Longest we will ever wait between attempts. The briefing runs unattended on
#: wake, so a few seconds is invisible and a minute is a scheduled task that
#: looks hung — past this, degrading to the raw per-source list is the better
#: answer than waiting.
MAX_BACKOFF_SECONDS = 8.0

#: Statuses worth trying again. 429 is the important one, and it arrives in two
#: quite different flavours that need telling apart:
#:
#: - ``upstream_provider_shared_pool`` — the provider is busy right now. Carries
#:   ``retry-after: 5``, and waiting genuinely works.
#: - ``openrouter_free_tier_daily`` — the *account* is out of free requests
#:   until midnight UTC. Nothing inside one call will clear it, and no other
#:   model will either, because the cap is on the account.
#:
#: Only the first is worth a retry. See ``_daily_limit``.
RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504, 529})



#: One pooled client for the process, created on first use.
#:
#: ``httpx.post`` opens a fresh connection every call, which means a TCP
#: handshake and a TLS negotiation per request — measured at ~167ms against
#: OpenRouter. That is invisible for a briefing (four requests) and is not for
#: the agent, which makes up to 24 in a row for a single task and paid it every
#: time. Pooling turns that into one handshake per process.
#:
#: Never explicitly closed: this is a short-lived CLI, and the interpreter tears
#: the sockets down on exit. Adding lifecycle management would mean every entry
#: point owning a context manager, for no benefit at this lifespan.
_client: httpx.Client | None = None


def _ssl_verify() -> bool:
    """Whether to verify TLS certificates on outbound requests.

    ``MJ_SSL_VERIFY=0`` (or ``false``) disables verification — useful on
    corporate networks that intercept HTTPS with a self-signed CA.  Any other
    value (or the variable being absent) leaves verification on, which is the
    correct default everywhere else.
    """
    raw = os.environ.get("MJ_SSL_VERIFY", "").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _post(url: str, headers: dict, json: dict, timeout: float) -> httpx.Response:
    """POST through the shared client. The seam tests patch."""
    global _client
    if _client is None:
        _client = httpx.Client(follow_redirects=True, verify=_ssl_verify())
    return _client.post(url, headers=headers, json=json, timeout=timeout)


def _stream_post(url: str, headers: dict, payload: dict, timeout: float):
    """POST with server-sent events. Yields raw SSE lines. The seam tests patch.

    Uses the same shared ``_client`` pool as ``_post``, so both paths share one
    TCP connection per process — a streaming reply does not open a second one.
    The caller is responsible for including ``"stream": true`` in the payload.
    """
    global _client
    if _client is None:
        _client = httpx.Client(follow_redirects=True, verify=_ssl_verify())
    with _client.stream("POST", url, headers=headers, json=payload, timeout=timeout) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            yield line


def _parse_sse_chunk(line: str) -> dict | None:
    """One ``data: {...}`` SSE line → parsed dict, or None.

    Returns ``None`` for the terminal ``[DONE]`` sentinel, for lines that do
    not start with ``data:``, and for lines whose payload is not valid JSON.
    Those are silently skipped: a provider that sends comment lines or empty
    keep-alive frames is well-behaved, and a JSON error on one chunk does not
    mean the stream is broken.
    """
    if not line.startswith("data: "):
        return None
    payload = line[6:]
    if payload.strip() == "[DONE]":
        return None
    try:
        return json.loads(payload)
    except (ValueError, TypeError):
        return None


#: Names for "the whole account is out", as distinct from "this model's pool is
#: busy". There is no structural signal for that difference — a reset stamp
#: cannot say whose limit it is — so this is the one place a provider's own
#: wording genuinely belongs.
#:
#: When it stops matching, the cost is bounded: a far-off limit still stops
#: retrying *this* model and simply tries the fallback once more than it needed
#: to. It is not the six wasted attempts that depending on it for everything
#: used to produce.
_ACCOUNT_WIDE_MARKERS = (
    "free-models-per-day",
    "openrouter_free_tier_daily",
    "per-day",
    "daily limit",
    "daily quota",
)

#: Past this, waiting inside one call is pointless. A shared pool answers
#: ``retry-after: 5``; anything measured in minutes is a different kind of
#: limit. Two minutes sits far above the first and far below a daily reset.
QUOTA_HORIZON_SECONDS = 120

#: The per-minute free-tier limit, which is a **third** flavour of 429 and the
#: one the two-axis model above has no slot for.
#:
#: The axes were "will waiting help?" (the reset distance) and "will another
#: model help?" (whose limit it is). Every case fitted one corner until this
#: one, which answers **yes** to the first and **no** to the second: it clears
#: in seconds, and it is on the account, so the fallback shares it exactly.
#:
#: Measured on 2026-10-12 from a real 429 during an agent run:
#:
#:     "limit_source": "openrouter_free_tier_per_minute"
#:     "X-RateLimit-Limit": "20", "X-RateLimit-Reset": "1791822000000"
#:
#: What it cost: `_worth_waiting` said 25 seconds was waitable, `_retry_after`
#: never reads that stamp and caps at ``MAX_BACKOFF_SECONDS``, so the call spent
#: **six requests and three seconds of sleep** against a 25-second window — and
#: each of those six counted against the very allowance it was waiting out.
#:
#: ``limit_source`` is read here rather than matched as prose because the
#: provider states it structurally, which the daily cap does not. The text
#: marker is the fallback for when it does not.
_PER_MINUTE_SOURCE = "openrouter_free_tier_per_minute"
_PER_MINUTE_MARKERS = ("free-models-per-min", _PER_MINUTE_SOURCE, "per-minute")

#: Longest we will wait for a per-minute limit to clear.
#:
#: Bounded by what the limit *is*: a per-minute window cannot be more than a
#: minute away, so anything past this is not the limit we think it is and
#: waiting would be guessing. Deliberately not ``MAX_BACKOFF_SECONDS`` — that
#: caps *backoff*, which is a guess about an unknown reset, and this is a wait
#: for a reset the provider stated.
MAX_RATE_LIMIT_WAIT = 65.0


@dataclass
class _WaitBudget:
    """One per-minute wait per *call*, shared by both legs.

    It used to be a local inside ``_request_one``, which was free while a cap
    was raised straight past the fallback: only one leg could ever reach the
    sleep. Now that a cross-account fallback *is* tried, a per-leg flag would
    give the second leg its own fresh allowance and let one call sleep twice
    ``MAX_RATE_LIMIT_WAIT`` — re-creating the measured failure that put this
    rule here in the first place, where "one wait per attempt came to 52
    seconds inside one agent step".

    Mutable and passed by reference on purpose: the alternative is returning it
    alongside the choice, and ``_request_one`` already returns the provider's
    payload.
    """

    spent: bool = False


def _as_primary(primary: LLMError, message: str, headline: str = "") -> LLMError:
    """``primary`` re-stated with a fuller message, keeping its *class*.

    ``type(primary)`` rather than ``LLMError``, because the class is load-bearing
    for exactly the two failures where it matters most. A ``QuotaExhausted``
    rebuilt as a plain ``LLMError`` loses the one sentence in this package that
    says when the allowance comes back, and a ``RateLimited`` loses "wait a few
    seconds" in favour of nothing — and callers branch on both.

    This did not arise while a cap was raised straight past the fallback: the
    only paths that re-stated an error were ordinary ones. It arises now that a
    capped primary can continue to a second account and come back here.
    """
    return type(primary)(message, primary.status, headline=headline or primary.headline)


def _not_tried(model: str, leg: config_mod.Leg) -> str:
    """Why there was a fallback configured and no fallback attempted.

    In the message rather than the headline, which has to stay one short line
    for the transcript and the fixed-width surfaces. It says the fallback was
    not tried, why, which variable to set, and names the provider so the reader
    knows where a key would come from — and deliberately does not imply the
    primary's failure had anything to do with the key.
    """
    return (
        f"  The fallback {model} was not tried: it is on a different account "
        f"({leg.provider})\n"
        f"  and {leg.api_key_env} is not set.\n"
        f"  (`mj config` shows the fallback's endpoint and whether its key is "
        f"set.)"
    )

#: The reset stamp, wherever it is written. OpenRouter sends no ``X-RateLimit-*``
#: as real HTTP headers — confirmed against a live response — so the only copy
#: is nested inside ``error.metadata.headers`` in the body, and it has to be
#: read out of the JSON text. Case-insensitive because the casing of a key
#: inside a JSON body is the provider's whim, not a protocol.
#: The upstream a provider blamed, nested in `error.metadata`.
_PROVIDER_NAME = re.compile(r'"provider_name"\s*:\s*"([^"]+)"', re.IGNORECASE)

_RESET_STAMP = re.compile(r'"x-ratelimit-reset"\s*:\s*"?(\d+)"?', re.IGNORECASE)


#: Where the bands sit for reading a reset stamp. ``X-RateLimit-Reset`` has no
#: agreed unit: OpenRouter sends epoch milliseconds, GitHub and Twitter send
#: epoch seconds, and others send a plain delta. The values cannot collide for
#: anything realistic — epoch seconds passed 1e9 in 2001 and epoch milliseconds
#: passed 1e11 in 1973, while a rate-limit window of 1e9 seconds would be 32
#: years — so the magnitude says which it is.
#:
#: Guessing wrong is not a near miss. Reading epoch *seconds* as milliseconds
#: puts the reset in 1973, which clamps to 0.0 and waits **not at all** — worse
#: than having no stamp, because no stamp falls back to half a window.
_EPOCH_MILLIS_FROM = 1e11
_EPOCH_SECONDS_FROM = 1e9


def _seconds_away(raw: str) -> float | None:
    """A reset stamp as seconds from now, whichever of the three shapes it is."""
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    if value < 0:
        return None

    if value >= _EPOCH_MILLIS_FROM:
        moment = value / 1000
    elif value >= _EPOCH_SECONDS_FROM:
        moment = value
    else:
        # Already a distance, not a point in time.
        return value

    try:
        stamp = datetime.fromtimestamp(moment, timezone.utc)
    except (ValueError, OSError, OverflowError):
        return None
    return max(0.0, (stamp - datetime.now(timezone.utc)).total_seconds())


def _reset_seconds(response: httpx.Response) -> float | None:
    """How long until this limit clears, or None if nothing says.

    Three places are consulted, in descending order of how much of a promise
    they are:

    1. ``retry-after``, a real header and a protocol answer.
    2. ``x-ratelimit-reset`` as a **real header**. This was missing, and the
       gap was reported rather than guessed at: with the stamp in the headers
       the function returned ``None`` and ``_rate_limit_wait`` fell back to 30
       seconds while claiming to use "the stamp it stated". OpenRouter does not
       send it this way — confirmed against a live response — but the header is
       the *conventional* location, so any other provider's limit would have hit
       the default silently.
    3. ``x-ratelimit-reset`` nested in ``error.metadata.headers`` in the body,
       which is the only place OpenRouter puts it, read out of the JSON text.
       Case-insensitive, because the casing of a key inside a body is the
       provider's whim rather than a protocol.

    One interpretation for both locations, via ``_seconds_away`` — two would
    eventually disagree about what a number means, and the body parser already
    assumed milliseconds unconditionally.

    A stamp already in the past means the limit has lifted, which is not a
    reason to stop.
    """
    header = response.headers.get("retry-after")
    if header:
        try:
            return max(0.0, float(header))
        except ValueError:
            pass

    stated = response.headers.get("x-ratelimit-reset")
    if stated:
        seconds = _seconds_away(stated)
        if seconds is not None:
            return seconds

    match = _RESET_STAMP.search(response.text[:4000])
    if match is None:
        return None
    return _seconds_away(match.group(1))


def _per_minute(response: httpx.Response) -> bool:
    """Is this the account's per-minute free-tier limit?

    Asked before ``_daily_limit``, because the two are told apart by *which*
    limit the provider named and not by the reset distance — and the daily
    predicate explicitly discards anything clearing within
    ``QUOTA_HORIZON_SECONDS``, which this always does. Folding this into that
    function would mean fighting the veto two of its tests exist to assert.
    """
    body = response.text[:4000].lower()
    return any(marker in body for marker in _PER_MINUTE_MARKERS)


def _rate_limit_wait(response: httpx.Response) -> float:
    """How long to wait for a per-minute limit, from the stamp it stated.

    Not ``_retry_after``. That function answers a different question — how long
    to *guess* before trying again when nothing said — and is capped at
    ``MAX_BACKOFF_SECONDS`` because an unbounded guess is how a briefing looks
    hung. Here the provider named the reset, so this is not a guess, and the
    cap is ``MAX_RATE_LIMIT_WAIT`` instead: bounded by what a per-minute window
    can be rather than by how long a guess is worth.

    A second is added because a stamp lands on the boundary itself, and arriving
    exactly as it ticks over spends a request to be told to wait again.
    """
    seconds = _reset_seconds(response)
    if seconds is None:
        # Nothing said when. A per-minute window is at most a minute, so half
        # of one is the least-wrong wait available.
        return 30.0
    return min(seconds + 1.0, MAX_RATE_LIMIT_WAIT)


def _worth_waiting(response: httpx.Response) -> bool:
    """Could this limit clear soon enough to retry inside this call?

    The structural half of the question, and the half a reset stamp can answer.
    Unknown counts as yes: an absent stamp is not evidence of a quota, and
    refusing to retry on no information is the worse mistake.
    """
    seconds = _reset_seconds(response)
    return seconds is None or seconds <= QUOTA_HORIZON_SECONDS


#: Past this, a bare clock time stops being readable: "clears at 05:30" is
#: ambiguous about *which* 05:30, and that ambiguity is the defect this round
#: is about — the user's own stale sentence was a daily cap whose date was the
#: only thing making it checkable. Not `QUOTA_HORIZON_SECONDS`, which answers
#: a different question (can this clear inside one call) and sits at two
#: minutes, where a date would be noise.
_DATE_AFTER_SECONDS = 3600


def _clock_time(seconds: float, *, with_date: bool) -> str:
    """A distance from now, as a local clock time that survives being replayed.

    Three call sites spelled these two lines out, in two formats, and the
    formats differ for a real reason rather than by drift: a per-minute window
    cannot be expressed in ``%H:%M`` at all, and a daily cap cannot be read
    without a date. So the format stays a decision at the call site and only
    the arithmetic lives here — which is the part that was duplicated.

    ``with_date`` is explicit rather than derived because ``_daily_limit``'s
    guard already guarantees a long distance there, and deriving it would have
    quietly changed that sentence for the 121s-to-an-hour case: a cap wearing
    a daily marker but clearing in minutes would have lost its date. The one
    site that genuinely cannot know is ``failure_headline``, which takes any
    distance a provider sends and asks ``_DATE_AFTER_SECONDS``.
    """
    stamp = datetime.now(timezone.utc) + timedelta(seconds=seconds)
    shape = "%H:%M on %d %b" if with_date else "%H:%M:%S"
    return stamp.astimezone().strftime(shape)


def _per_minute_sentence(seconds: float) -> str:
    """The per-minute limit, as a sentence that is still true when replayed.

    **Why an instant rather than a distance.** This string becomes
    ``RateLimited``'s message, which becomes ``exc.headline``, which becomes
    ``agent.run``'s ``stopped_because``, which ``chat.run_agent`` stores in the
    conversation and saves. Every later turn resends it — and
    ``Session.messages`` sends ``role`` and ``content`` only, dropping
    ``Turn.at``, so the model has no clock to date it against.

    "It clears in about 25s" is therefore stale at the next turn and simply
    false twelve turns later, read as perpetually twenty-five seconds away. It
    was the worst case of a real failure measured on the user's own chat, where
    a *quota* report six hours old was restated as current and the model
    declined a hand-off over it.

    ``_daily_limit`` already chose the absolute form for the same reason; this
    follows it. Seconds are included because ``%H:%M`` cannot express a
    one-minute window, which is the whole range this limit lives in.

    One function because there were two call sites with byte-identical strings,
    which is how a wording change reaches one of them.
    """
    return (
        "Too many requests to free models in one minute (the limit is per "
        "account, not per model). It clears at "
        f"{_clock_time(seconds, with_date=False)}."
    )


def _daily_limit(response: httpx.Response) -> str:
    """A sentence if the whole *account* is out of requests, else "".

    Two questions, and three versions of this function got the relationship
    between them wrong in three different ways:

    - **Will another model help?** Answered by whose limit it is. Only the
      provider's own wording says that — no reset stamp can. This is the gate.
    - **Will waiting help?** Answered by the reset distance, which is structural
      and survives a rename. It refines the *message*, and rules out the case
      where a "daily" wording arrives on something that clears in seconds.

    The version before this made the distance the gate, and a cap carrying the
    marker but no reset information came back as "" — because unknown distance
    counts as "keep waiting", which is right for retrying and wrong here. A body
    saying ``free-models-per-day`` is a daily cap whether or not anyone said
    when it lifts. That is the stronger evidence, so it goes first.

    The version before *that* made the marker do both jobs, so a long
    ``retry-after`` on one model's pool skipped the fallback that would have
    worked.
    """
    body = response.text[:4000].lower()
    if not any(marker in body for marker in _ACCOUNT_WIDE_MARKERS):
        return ""

    seconds = _reset_seconds(response)

    # A "daily" wording on something clearing in seconds is a provider being
    # loose with words, not a spent quota. Only a *known* short distance
    # overrides the marker; not knowing leaves the marker standing.
    if seconds is not None and seconds <= QUOTA_HORIZON_SECONDS:
        return ""

    when = ""
    if seconds is not None:
        when = f" It clears at {_clock_time(seconds, with_date=True)}."

    return (
        "Out of free requests for today on this account." + when
        + " Adding credits raises the daily allowance; otherwise wait for the reset."
    )


#: String codes OpenAI-compatible providers send in place of a status, mapped
#: to the status they mean. Dropping a string code left ``code`` as ``None``,
#: which skipped the non-retryable break — so a certain failure like a bad key
#: spent all six attempts proving it.
_STRING_CODES = {
    "invalid_api_key": 401,
    "invalid_request_error": 400,
    "authentication_error": 401,
    "permission_error": 403,
    "permission_denied": 403,
    "model_not_found": 404,
    "not_found_error": 404,
    "context_length_exceeded": 400,
    "invalid_prompt": 400,
    "rate_limit_error": 429,
    "rate_limit_exceeded": 429,
    "overloaded_error": 529,
    "server_error": 500,
    "api_error": 500,
}


def _as_status(code) -> int | None:
    """A provider's error code as an HTTP status, where that is knowable.

    An unrecognised string returns ``None``, which means *retry* — being wrong
    in that direction costs a few seconds, while being wrong the other way turns
    a transient failure into a permanent one.
    """
    if isinstance(code, int):
        return code
    if isinstance(code, str):
        stripped = code.strip()
        if stripped.isdigit():
            return int(stripped)
        return _STRING_CODES.get(stripped.lower())
    return None


def _error_envelope(body) -> tuple[str, int | None] | None:
    """``(message, code)`` if this body is an error wearing a success status.

    OpenRouter answers ``200`` with ``{"error": {...}}`` when an upstream
    provider dies mid-request. Read as a completion that becomes
    ``KeyError('choices')``, whose entire string form is ``"'choices'"`` — the
    least informative possible account of a failure whose cause was sitting
    right there in the body.

    Two things keep it from firing on a good answer, both learned by it doing
    exactly that:

    - **A usable completion wins.** Some providers send ``error: {}`` alongside
      real ``choices``. Treating the key's presence as the signal discarded the
      answer, retried three times, burned the fallback and raised.
    - **Empty is not an error.** ``{}``, ``""`` and ``0`` are all falsy and all
      previously became an "error" whose message was their repr.
    """
    if not isinstance(body, dict):
        return None

    error = body.get("error")
    if not error:
        return None

    # A completion that is actually there beats an error key that says nothing
    # about it. Checked before reading the error, not after.
    choices = body.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        return None

    if isinstance(error, dict):
        message = str(error.get("message") or error.get("type") or error)
        return message, _as_status(error.get("code") or error.get("type"))
    return str(error), None


def _retry_after(response: httpx.Response, attempt: int) -> float:
    """How long to wait before trying again.

    Prefer the server's own ``retry-after`` — it knows when its pool frees up
    and we do not. Fall back to exponential backoff when it says nothing.
    """
    header = response.headers.get("retry-after")
    if header:
        try:
            return min(float(header), MAX_BACKOFF_SECONDS)
        except ValueError:
            # `retry-after` may legally be an HTTP date. Rather than parse one,
            # fall through to backoff — the date form is rare and the cost of
            # ignoring it is one extra second of waiting.
            pass
    return min(2.0**attempt, MAX_BACKOFF_SECONDS)


@dataclass(frozen=True)
class ToolCall:
    """One tool the model wants run."""

    id: str
    name: str
    arguments: dict


@dataclass(frozen=True)
class StreamedReply:
    """Final result of a streaming call — same contract as ``Reply``.

    Built by ``stream_with_tools`` from the accumulated SSE chunks after the
    stream ends. ``raw`` is the reconstructed assistant message, produced by
    the same ``_parse_tool_calls`` / ``_sendable`` pass that
    ``complete_with_tools`` applies, so the echo-back contract is identical.

    Structurally the same as ``Reply`` so callers can treat the two
    interchangeably without knowing which path produced the result.
    """

    text: str
    tool_calls: list[ToolCall]
    raw: dict
    finish_reason: str = ""

    @property
    def truncated(self) -> bool:
        """Did the provider stop this because it ran out of budget?"""
        return self.finish_reason == "length"


def _streamed_reply_from(reply: "Reply") -> StreamedReply:
    """Convert a blocking ``Reply`` to a ``StreamedReply`` for the fallback path.

    ``stream_with_tools`` falls back to ``complete_with_tools`` on any error
    before data arrives, and always returns a ``StreamedReply`` — so the
    caller never has to know which path ran.
    """
    return StreamedReply(
        text=reply.text,
        tool_calls=reply.tool_calls,
        raw=reply.raw,
        finish_reason=reply.finish_reason,
    )


@dataclass(frozen=True)
class Reply:
    """What came back: text, tool calls, or both.

    Returned instead of a bare string because an agent turn genuinely has two
    possible shapes and the caller must branch on which. ``raw`` is the message
    exactly as the API sent it, because the next request has to echo it back
    verbatim — reconstructing it loses provider-specific fields and the
    conversation stops making sense to the model.
    """

    text: str
    tool_calls: list[ToolCall]
    raw: dict
    #: The provider's own ``finish_reason``. ``"length"`` means it was cut off.
    #:
    #: Carried as a field because nothing could otherwise tell a finished reply
    #: from a severed one: a truncated answer arrives looking exactly like a
    #: complete one, gets stored, and is replayed to the model as though the
    #: model had chosen to stop there. Measured on a real transcript — a reply
    #: ending ``const COOLDOWN_MS = 30000; //``, cut mid-comment, which nothing
    #: reported and the next message carried on past.
    finish_reason: str = ""

    @property
    def truncated(self) -> bool:
        """Did the provider stop this because it ran out of budget?

        A named question rather than ``reply.finish_reason == "length"`` at each
        caller — the same reason ``tools.was_truncated`` exists. There are other
        finish reasons (``stop``, ``tool_calls``, ``content_filter``) and only
        this one means the text is incomplete.
        """
        return self.finish_reason == "length"


@dataclass(frozen=True)
class Completion:
    """A prose answer, with whether it is all of one.

    The ``_detailed`` sibling pattern already used twice here —
    ``memory.read_all_detailed`` and ``state.read_events_detailed`` — for the
    same reason: nine callers want the string and nothing else, and one needs to
    know whether the string is complete. Widening ``complete``'s return type
    would have been nine edits to answer one question.
    """

    text: str
    finish_reason: str = ""
    #: Tool calls the reply made, when the caller sent any tools. Empty for the
    #: nine callers that send none, so their behaviour is unchanged.
    #:
    #: Here rather than in a second dataclass beside `Reply`: a chat turn is a
    #: `Completion` because it needs the continuation stitching and the chat
    #: fallback leg, and only the *signal* is new. Two shapes for one reply is
    #: the duplication this class's own docstring is about.
    tool_calls: tuple = ()

    @property
    def truncated(self) -> bool:
        return self.finish_reason == "length"


def _finished_reply(
    raw: dict,
    messages: list[dict],
    brain: BrainConfig,
    model: str,
    extra: dict,
    fallback: str | None = None,
) -> dict:
    """``raw``, or the same reply with its severed tail asked for and joined.

    The agent's half of the continuation ``complete_detailed`` does for prose.
    A truncated summary is the same defect there: nine tool calls' worth of work
    and then half a sentence, or none.

    **A reply carrying tool calls is never continued**, and that is the reason
    this is a separate loop rather than a shared one. A severed
    ``tool_calls[].function.arguments`` is a broken JSON blob, and stitching
    prose onto it would produce a call that looks valid and is not — the agent
    already has a path for a malformed blob, which is to hand it back and let
    the model correct it. Only the prose case is safe to join.

    Empty text stops it for the same reason as in ``complete_detailed``: there
    is nothing to continue from, and the next budget would go the same way.
    """
    pieces: list[str] = []
    conversation = messages

    for _attempt in range(MAX_CONTINUATIONS):
        message = raw.get("message") or {}
        if message.get("tool_calls"):
            # Either the first reply was a tool call — nothing to continue — or
            # a continuation answered with one instead of the rest of the
            # sentence. Both stop here; the agent loop takes the call next step.
            break
        text = as_text(message.get("content"))
        if str(raw.get("finish_reason") or "") != "length" or not text:
            break
        pieces.append(text)
        conversation = _carry_on(conversation, text)
        raw = _request(conversation, brain, model, extra, fallback)

    if not pieces:
        return raw

    # One reply out, carrying every piece and the last response's own
    # `finish_reason` — so a stitch that ran out of continuations still reports
    # itself as truncated. Any tool calls on that last response are kept: the
    # prose is narration and the call is work, and the agent wants both.
    final = raw.get("message") or {}
    pieces.append(as_text(final.get("content")))
    return {**raw, "message": {**final, "content": "".join(pieces)}}


def _supports_reasoning_param(brain: BrainConfig) -> bool:
    """Does this endpoint understand ``reasoning: {enabled: false}``?

    OpenRouter and NVIDIA's own endpoint accept this OpenRouter extension to
    suppress thinking tokens. LiteLLM proxies, Ollama, llama-server, and most
    other OpenAI-compatible endpoints reject the field outright. Sending it to
    them causes a 400 — "extra inputs are not permitted" from Anthropic via
    LiteLLM being the most common example.

    ``False`` is the safe default for any provider not explicitly listed; the
    worst-case outcome is that a reasoning model thinks before answering, which
    wastes tokens but does not break the request.
    """
    url = brain.base_url.lower()
    return "openrouter.ai" in url or "integrate.api.nvidia.com" in url


def complete_with_tools(
    messages: list[dict],
    brain: BrainConfig,
    model: str,
    tools: list[dict],
) -> Reply:
    """A completion that may answer with tool calls instead of prose.

    Shares the retry and fallback layers with ``complete`` — a busy pool is a
    busy pool whether or not tools are in the request.
    """
    payload_extra: dict = {"tools": tools} if tools else {}
    if not brain.agent_reasoning and _supports_reasoning_param(brain):
        # Measured, not preferred. At a 600-token budget this model spent 717
        # tokens reasoning and wrote **zero** characters of answer — and
        # `reasoning: {effort: "low"}` and `reasoning: {max_tokens: 100}` were
        # both ignored, producing 764 and 698. Only disabling it worked, which
        # turned 0 characters into 2,541.
        #
        # The text is discarded either way: nothing in this package reads
        # `reasoning`, it is only counted by `agent.estimate_message_tokens`.
        # So this is budget spent on output nobody sees, crowding out the output
        # somebody asked for.
        #
        # `enabled: false` rather than `exclude: true` — exclude hides the text
        # but still spends the tokens on producing it, which is the half of the
        # problem that matters here.
        #
        # Only sent to providers that accept this OpenRouter-style extension.
        # LiteLLM and other proxies reject it; the default for most providers
        # is no reasoning, so skipping it is harmless.
        payload_extra["reasoning"] = {"enabled": False}

    # The agent's own fallback, not the one the other four roles share.
    #
    # Resolved here because this function *is* the agent's entry point -- its
    # only caller is `agent.run`'s step loop -- so "which role is asking" is
    # answerable without a role argument. Stated rather than left implicit,
    # because the discriminator is the function and a second tool-using caller
    # would silently inherit a fallback chosen for the agent.
    fallback = config_mod.agent_fallback(brain)
    raw = _request(messages, brain, model, payload_extra, fallback)
    raw = _finished_reply(raw, messages, brain, model, payload_extra, fallback)

    message = raw.get("message") or {}
    calls, broken = _parse_tool_calls(message)

    return Reply(
        text=as_text(message.get("content")),
        tool_calls=calls,
        raw=_sendable(message, broken),
        finish_reason=str(raw.get("finish_reason") or ""),
    )


def stream_with_tools(
    messages: list[dict],
    brain: BrainConfig,
    model: str,
    tools: list[dict],
):
    """Stream a tool-using completion.

    Yields three event types so the caller can handle narration, tools and the
    final result independently:

    - ``("token", chunk)`` — a text chunk as it arrives; the caller may display
      it immediately or buffer it.
    - ``("tool_seen", None)`` — the first tool-call chunk was received; any text
      buffered before this point is narration and should be flushed.
    - ``("done", StreamedReply)`` — the stream is complete; always the last event.

    ``brain.agent_reasoning`` is honoured: when disabled the same
    ``reasoning: {enabled: false}`` flag is sent that ``complete_with_tools``
    sends. The briefing pipeline (worker / fuser / reducer) uses the blocking
    path and is unaffected.

    On any error that occurs *before the first chunk arrives*, falls back to
    the blocking ``complete_with_tools`` and yields only ``("done", StreamedReply)``
    with no preceding events.  On a mid-stream error, reconstructs from whatever
    was accumulated and yields ``("done", StreamedReply)`` from that partial data.
    """
    payload_extra: dict = {"stream": True}
    if tools:
        payload_extra["tools"] = tools
    if not brain.agent_reasoning and _supports_reasoning_param(brain):
        payload_extra["reasoning"] = {"enabled": False}

    primary_leg = config_mod.primary_leg(brain)
    api_key = config_mod.resolve_api_key(primary_leg.api_key_env)

    if api_key is None and primary_leg.api_key_env:
        # Key is required but absent. Route through complete_with_tools so that
        # the proper MissingApiKey is raised with its full explanation, AND so
        # test patches on complete_with_tools are honoured here — otherwise the
        # auth check fires before the patch has any effect.
        reply = complete_with_tools(messages, brain, model, tools)
        yield "done", _streamed_reply_from(reply)
        return

    url = f"{primary_leg.base_url}/chat/completions"
    headers = {
        "Accept": "text/event-stream",
        "HTTP-Referer": "https://github.com/Navaneethp007/majordomo",
        "X-Title": "Majordomo",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload = {
        "model": model,
        "messages": messages,
        "temperature": brain.temperature,
        "max_tokens": limits.MAX_REPLY_TOKENS,
        **payload_extra,
    }

    text_chunks: list[str] = []
    # Accumulates tool call data keyed by index position in the reply.
    tc_acc: dict[int, dict] = {}
    finish_reason = ""
    tool_seen_emitted = False
    error_before_data = False

    try:
        for line in _stream_post(url, headers, payload, brain.timeout):
            chunk = _parse_sse_chunk(line)
            if chunk is None:
                continue
            choices = chunk.get("choices") or []
            if not choices:
                continue
            choice = choices[0]
            if not isinstance(choice, dict):
                continue
            finish_reason = str(choice.get("finish_reason") or "") or finish_reason
            delta = choice.get("delta") or {}
            if not isinstance(delta, dict):
                continue

            # Text content — emit so the caller can display it live.
            content = delta.get("content")
            if isinstance(content, str) and content:
                text_chunks.append(content)
                yield "token", content

            # Tool call chunks — accumulate by index, emit tool_seen on first.
            for tc_delta in delta.get("tool_calls") or []:
                if not isinstance(tc_delta, dict):
                    continue
                if not tool_seen_emitted:
                    yield "tool_seen", None
                    tool_seen_emitted = True
                idx = int(tc_delta.get("index") or 0)
                if idx not in tc_acc:
                    tc_acc[idx] = {"id": "", "name": "", "args": []}
                entry = tc_acc[idx]
                entry["id"] = entry["id"] or str(tc_delta.get("id") or "")
                fn = tc_delta.get("function") or {}
                if not isinstance(fn, dict):
                    continue
                entry["name"] = entry["name"] or str(fn.get("name") or "")
                args_piece = fn.get("arguments") or ""
                if args_piece:
                    entry["args"].append(str(args_piece))

    except Exception:
        if not text_chunks and not tc_acc:
            # Nothing received — clean fallback to the blocking path.
            error_before_data = True
        else:
            # Partial data received. Discard any partially-accumulated tool calls:
            # an incomplete arguments JSON blob must not become an executable call.
            # Text already yielded as tokens can remain; only tool calls are unsafe.
            if tc_acc:
                tc_acc.clear()
            # Mark the finish reason so callers know the stream was cut short.
            finish_reason = "interrupted"

    # Premature EOF: the connection closed without sending [DONE] and without
    # raising an exception. The for-loop exits normally, leaving finish_reason=""
    # regardless of whether tool calls or only text was accumulated. Mark it
    # interrupted so the agent stops rather than treats partial output as a
    # complete reply. Partial tool-call JSON blobs are also cleared.
    if not error_before_data and finish_reason == "":
        if tc_acc:
            tc_acc.clear()
        # Text-only streams are also affected: a reply with no finish_reason
        # was cut short and must not be treated as a successful completion.
        finish_reason = "interrupted"

    if error_before_data:
        reply = complete_with_tools(messages, brain, model, tools)
        yield "done", _streamed_reply_from(reply)
        return

    # Reconstruct the full assistant message in the shape the echo-back needs.
    full_text = "".join(text_chunks)
    raw_tool_calls = [
        {
            "id": str(v["id"]),
            "type": "function",
            "function": {
                "name": str(v["name"]),
                "arguments": "".join(v["args"]),
            },
        }
        for _, v in sorted(tc_acc.items())
    ]
    raw_message: dict = {
        "role": "assistant",
        # None when no text — matches what a non-streaming provider sends for a
        # tool-only reply, so the echo-back is structurally identical.
        "content": full_text if full_text else None,
    }
    if raw_tool_calls:
        raw_message["tool_calls"] = raw_tool_calls

    calls, broken = _parse_tool_calls(raw_message)
    raw_sendable = _sendable(raw_message, broken)

    yield "done", StreamedReply(
        text=as_text(full_text),
        tool_calls=calls,
        raw=raw_sendable,
        finish_reason=finish_reason,
    )


def _parse_tool_calls(message: dict) -> tuple[list[ToolCall], set[int]]:
    """The tool calls in one assistant message, and which arguments were broken.

    Shared by the two paths that can receive them -- ``complete_with_tools`` for
    the agent and ``complete_detailed`` for a chat turn with the hand-off tool.
    One parser, because a second would eventually disagree about what a
    malformed argument blob becomes, and ``__malformed__`` is a token
    ``agent._run_one`` matches on.

    Returns the indexes of the calls whose arguments did not parse as well,
    because ``_sendable`` needs them to repair the message before it is echoed
    back. A caller that never echoes the message -- chat stores text turns --
    can ignore that half.
    """
    calls: list[ToolCall] = []
    broken: set[int] = set()
    for index, call in enumerate(message.get("tool_calls") or []):
        function = call.get("function") or {}
        try:
            arguments = json.loads(function.get("arguments") or "{}")
        except ValueError:
            # A malformed argument blob is the model's mistake, not a transport
            # failure. Pass it through so the agent can hand back an error the
            # model can read and correct, rather than dying here.
            arguments = {"__malformed__": function.get("arguments")}
            broken.add(index)
        if not isinstance(arguments, dict):
            # A *second* sentinel, and the distinction is a measured one. This
            # branch is reached by valid JSON that is simply the wrong shape --
            # overwhelmingly a bare list, because `git` and `github` each take
            # one array parameter and a model reasonably reads "the arguments
            # are a list" as meaning the list *is* the arguments:
            #
            #     ["search", "repos", "Navaneethp007"]
            #
            # Folded into `__malformed__`, that was answered with "the
            # arguments were not valid JSON" -- a claim about the payload that
            # is false, so the model could not act on it. Measured: it gave up
            # on the `github` tool and spent the next forty steps calling `gh`
            # through `run_command`, one approval each, skipping the tool's own
            # refusals. `tools.github`'s comment had already written the rule
            # this broke: "one message for both sends the model round in
            # circles trying to fix the wrong thing".
            #
            # Still in `broken`: the echoed message carries the same unsendable
            # arguments string either way, so `_sendable` must repair it
            # whatever the fault was.
            arguments = {"__not_object__": arguments}
            broken.add(index)
        calls.append(
            ToolCall(
                id=str(call.get("id") or ""),
                name=str(function.get("name") or ""),
                arguments=arguments,
            )
        )
    return calls, broken


def _tool_calls_in(choice: dict) -> tuple:
    """The tool calls one ``/chat/completions`` choice made, as a tuple.

    A tuple because ``Completion`` is frozen and a list on a frozen dataclass is
    a mutable default waiting to be shared. The ``broken`` half is dropped: a
    chat turn never echoes the assistant message back, so there is nothing to
    repair, and a malformed ``hand_off`` argument surfaces as a hand-off with no
    task -- which the caller already has to handle.
    """
    calls, _broken = _parse_tool_calls(choice.get("message") or {})
    return tuple(calls)


def _sendable(message: dict, broken: set[int]) -> dict:
    """``message``, repaired just enough that the next request can echo it back.

    Two faults, both of which poison every later request in the run — primary
    and fallback alike, because each validates the whole conversation. They are
    here together because the answer to both is the same: copy the message and
    replace one string, rather than rebuild it.

    ── WHAT THIS IS FOR ─────────────────────────────────────────────────────
    A conversation that poisons itself. Measured on 2026-10-23: the agent wrote
    a regex into a file, so the arguments string carried a raw backslash —

        {"path": "src/x.ts", "content": "const re = /\\d+\\path/;"}

    — which is not valid JSON. ``json.loads`` failed, the handler correctly got
    ``__malformed__`` and answered "not valid JSON", and then ``agent.run``
    appended ``reply.raw`` to ``messages`` **with the broken string still in
    it**. Every request after that carried it, and both providers validate the
    whole conversation:

        Cohere: invalid tool call provided in messages[14].tool_calls[0]:
                tool arguments must be a stringified JSON object
        Nvidia: `messages[14].tool_calls[0].function.arguments` must be a valid
                JSON object string: invalid escape at line 1 column 1708

    400 is not retryable, so it broke to the fallback, which inherited the same
    poisoned history and failed identically. One bad backslash killed the task
    and every retry inside it — which is what "the fallback always fails" was.

    ── WHY REPAIR RATHER THAN REBUILD ───────────────────────────────────────
    ``Reply.raw``'s whole point is that the next request echoes the message back
    *verbatim*, because reconstructing it loses provider-specific fields. So
    this copies and replaces exactly one string per broken call and leaves
    everything else — content, reasoning, refusal, index, whatever a provider
    adds next — untouched.

    ``"{}"`` rather than the original, because the only requirement on the echo
    is that it parse: the arguments are already captured as ``__malformed__``
    for the handler, and the tool result tells the model what was wrong. So the
    model gets its correction *and* a conversation it can still send, which is
    what the comment above has always said it wanted.

    ── AND ARGUMENTS THAT PARSE BUT CANNOT BE ENCODED ───────────────────────
    The second fault, found by review after `as_text` was written for the first
    half of it. A lone surrogate in an arguments blob is **valid JSON**, so
    ``json.loads`` succeeds, ``broken`` stays empty, and until this it was
    echoed back untouched:

        arguments  '{"path": "a.txt", "content": "\ud83d"}'
        parses     {'path': 'a.txt', 'content': '\ud83d'}
        next body  UnicodeEncodeError: 'utf-8' codec can't encode character
                   '\ud83d' in position 230: surrogates not allowed

    httpx sends the body as ``json_dumps(json, ensure_ascii=False).encode(
    "utf-8")`` — read from the installed 0.28.1, not assumed — so the request
    cannot be built at all. That is the error quoted in `as_text`'s own
    docstring, arriving through the field *beside* the one it guards: `as_text`
    cleans ``Reply.text``, and `agent.run` appends ``reply.raw``.

    ``content`` is scrubbed here as well, for the same reason and not the same
    one as `as_text`: that call produces the text the program reads, this one
    produces the dict the provider is sent. A ``content`` of ``None`` is left as
    ``None`` rather than becoming ``""``, because the echo is meant to be
    verbatim and a provider that sent null is entitled to get it back.

    Tool *results* need none of this: ``tools.py`` decodes every read with
    ``errors="replace"``, so no surrogate enters from the filesystem.
    """
    original = message.get("tool_calls") or []
    repaired = []
    changed = False
    for index, call in enumerate(original):
        arguments = (call.get("function") or {}).get("arguments")
        if index in broken:
            replacement = "{}"
        elif isinstance(arguments, str) and as_text(arguments) != arguments:
            replacement = as_text(arguments)
        else:
            repaired.append(call)
            continue
        function = {**(call.get("function") or {}), "arguments": replacement}
        repaired.append({**call, "function": function})
        changed = True

    content = message.get("content")
    scrubbed = as_text(content) if isinstance(content, str) else content

    if not changed and scrubbed == content:
        # The overwhelmingly common case, and the one the verbatim contract is
        # about: the same object, not a copy of it.
        return message

    patched = dict(message)
    if changed:
        patched["tool_calls"] = repaired
    if scrubbed != content:
        patched["content"] = scrubbed
    return patched


def complete(messages: list[dict], brain: BrainConfig, model: str) -> str:
    """Send a chat completion and return the assistant's content.

    Tries ``model``; if that fails in a way retrying could not fix, tries
    ``brain.fallback_model`` once. Every caller gets this without knowing about
    it, which is the point — the choice of *which* model is a config decision
    and the fact that free pools go busy is not something four call sites should
    each have to handle.

    Args:
        messages: OpenAI-format message list.
        brain:    the BrainConfig section — base_url, key env, timeout, fallback.
        model:    the model id for *this role* (worker / fuser / reducer / chat).

    Raises:
        MissingApiKey: the key env var named in config is empty.
        LLMError:      the primary and the fallback both failed.
    """
    return complete_detailed(messages, brain, model).text


#: What ``verify_model`` asks for. Short, and answerable only by doing it.
#:
#: Naming a path makes the tool the obvious reply; a question would invite prose
#: from a model perfectly capable of tools, which would read here as a failure.
_VERIFY_TASK = "Read the file README.md. Use your tool; do not answer in prose."

#: Its reply budget. Enough for one tool call and nothing else — the point is
#: whether a call arrives, not what it says, and the cheapest honest request is
#: the one that stops as soon as the answer is known.
_VERIFY_REPLY_TOKENS = 128

#: Where a provider puts the sentence a human should read.
#:
#: Four spellings across two providers, measured: NVIDIA uses ``detail`` beside
#: ``title`` for a routing 404 and ``message`` for a 400 from the model server,
#: OpenRouter nests its own under ``error``. Tried in order, first hit wins.
_PROVIDER_SENTENCE_KEYS = ("message", "detail", "error", "title")


def _provider_sentence(text: str, limit: int = 120) -> str:
    """One readable line out of a provider's failure, for a terminal.

    Not ``headline_of``: that returns ``LLMError.headline``, and
    ``failure_headline`` enriches 429 and nothing else, so every other refusal
    came back as ``HTTP 400`` with the sentence that explains it left behind in
    the body. Not the raw body either, which is what the first version did and
    what running it showed to be wrong: three rejected picks printed 540
    characters of JSON, most of it a function UUID and an account id, to say
    three times that a model was not found.

    So the body's own human field is preferred when there is one, and the whole
    thing is capped well under a terminal width — ``keys.choose`` truncates its
    labels for the same reason, and this prints directly beneath them.

    Falls back to the flattened text, because a provider that answers
    ``404 page not found`` in plain prose exists and is perfectly clear.
    """
    squeezed = " ".join((text or "").split())
    start = squeezed.find("{")
    if start != -1:
        try:
            body = json.loads(squeezed[start:])
        except ValueError:
            body = None
        sentence = _sentence_in(body)
        if sentence:
            squeezed = f"{squeezed[:start].strip()} {sentence}".strip()
    if len(squeezed) <= limit:
        return squeezed
    return squeezed[: limit - 1].rstrip() + chr(0x2026)


def _sentence_in(body, depth: int = 0) -> str:
    """The first human-readable field in a provider's error body."""
    if not isinstance(body, dict) or depth > 2:
        return ""
    for key in _PROVIDER_SENTENCE_KEYS:
        value = body.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        nested = _sentence_in(value, depth + 1)
        if nested:
            return nested
    return ""


#: How long a verification waits. ``brain.timeout`` is 120s, which is right for
#: a completion somebody is waiting on the result of and wrong for a check
#: standing between a keystroke and a config write. Measured: the candidates
#: answer a request this size in about a second, so 30 is slack, not a budget.
#: ``limits.REGISTRY_TIMEOUT`` (5s) is the nearer precedent in spirit; this is
#: longer because a cold model is a real thing and a registry lookup is not.
VERIFY_TIMEOUT = 30.0


def verify_model(brain: BrainConfig, leg, model: str, want_tools: bool) -> str:
    """One real request. ``""`` when the model did the job, else one line why.

    **Why a request rather than a lookup.** A registry says what a provider
    publishes, which is not what an account can call. Measured on the shipped
    NVIDIA leg: ``google/gemma-2b`` is listed and answers *404 Not found for
    account*, ``nvidia/nemotron-3-embed-1b`` is listed and is not on the chat
    route at all, and ``meta/llama-guard-4-12b`` answers *400 "auto" tool choice
    requires --enable-auto-tool-choice*. OpenRouter's own listing has the same
    hole from the other side: ``cli._endpoint_serves`` documents ``inkling:free``
    reporting ``status: 0`` and still answering 403.

    **Prose counts as a failure when tools are wanted**, and that is the whole
    reason the task names a file instead of asking a question. A model with no
    tool support does not error — it answers. So "it replied" is not the test;
    "it replied *with a call*" is.

    Deliberately **not** retried and **not** fallen back: this asks whether one
    id on one endpoint works, so borrowing ``_request``'s fallback would answer
    about a different model. It goes through ``_request_one``, which keeps the
    retry-on-transient behaviour but stays on the one leg it was given.

    Returns the reason as one line because it goes straight to a terminal beside
    the picker's list. **Not ``headline_of``**, though that is the obvious
    choice: ``failure_headline`` enriches 429 and nothing else, so a refusal
    reduced to ``HTTP 400`` — and the provider's own sentence, *"auto tool
    choice requires --enable-auto-tool-choice and --tool-call-parser to be
    set"*, is the entire value of having asked. ``_provider_sentence`` keeps the
    body's readable half and the width both.
    """
    extra: dict = {}
    if want_tools:
        from majordomo import tools as tools_mod

        wanted = [
            schema
            for schema in tools_mod.schemas()
            if (schema.get("function") or {}).get("name") == "read_file"
        ]
        if not wanted:
            # The schema set is ours, so this cannot happen without a rename —
            # and guessing which tool to substitute would verify the wrong
            # thing. Saying so beats a request that proves nothing.
            return "cannot check tool calling: no read_file schema to send"
        extra["tools"] = wanted

    messages = [{"role": "user", "content": _VERIFY_TASK}]
    try:
        choice = _request_one(
            messages,
            replace(brain, timeout=min(brain.timeout, VERIFY_TIMEOUT)),
            leg,
            model,
            {**extra, "max_tokens": _VERIFY_REPLY_TOKENS},
        )
    except MissingApiKey as exc:
        return _provider_sentence(str(exc))
    except LLMError as exc:
        if "timed out" in str(exc).lower():
            # Latency is the one thing a single request cannot really measure,
            # and the one thing the cap can still rule out. Measured:
            # `minimax-m3.1-flash` answers this request in 103-114 seconds, so
            # it fails here at 30 — and "The read operation timed out" describes
            # a socket where "too slow" describes the decision. The agent pays
            # this once a step, up to `agent_max_steps` times.
            return (
                f"it did not answer within {VERIFY_TIMEOUT:.0f}s, which is too "
                "slow for a model the agent calls once a step"
            )
        # `str`, not the headline: this goes through `_request_one` rather than
        # `_request`, so no `_explain` advice has been appended and the message
        # is exactly `describe_failure`'s — the headline with the provider's own
        # words behind it, which is what somebody choosing a model needs.
        return _provider_sentence(str(exc))

    message = choice.get("message") or {}
    if want_tools and not (message.get("tool_calls") or []):
        answered = as_text(message.get("content")).strip().replace("\n", " ")
        # The reply is quoted because it is the evidence, and truncated because
        # a model that ignores a tool can produce a great deal of it.
        return (
            "it answered in prose instead of calling the tool"
            + (f": {answered[:60]!r}" if answered else "")
        )
    return ""


#: How many times a cut-off reply is asked to carry on before we give up.
#:
#: Bounded, because the failure it recovers from is "the model kept going" and
#: an unbounded loop would answer that with more of the same. Each continuation
#: re-sends the whole conversation, so this is also the cost ceiling.
MAX_CONTINUATIONS = 2

#: What we say to get the rest of a severed reply.
#:
#: "Do not repeat" earns its place: without it a model restarts the line, or the
#: paragraph, and the joined text has the seam visible twice.
CONTINUE_PROMPT = (
    "Your previous message was cut off at its length limit. Continue it from "
    "exactly where it stopped. Do not repeat anything you already wrote, and do "
    "not start again or add a preamble."
)


def _carry_on(conversation: list[dict], text: str) -> list[dict]:
    """The conversation again, with the severed half and a request for the rest.

    One helper for both completion paths. The two loops that call it stay
    separate — their stop conditions genuinely differ, because a tool call must
    never be stitched — but the *shape* of the follow-up is one fact, and two
    copies of it would drift the way every other sibling pair here has.
    """
    return conversation + [
        {"role": "assistant", "content": text},
        {"role": "user", "content": CONTINUE_PROMPT},
    ]


def complete_detailed(
    messages: list[dict],
    brain: BrainConfig,
    model: str,
    tools: list[dict] | None = None,
) -> Completion:
    """``complete``, plus whether the answer is all of one — and it stitches.

    The two are one function because two of them would eventually disagree
    about what a completion is. ``complete`` is the wrapper, for the eight
    callers that only want the text.

    ── CONTINUATION ─────────────────────────────────────────────────────────
    A reply the provider cut at ``max_tokens`` used to be returned as-is and
    reported as finished. One real conversation ended mid-comment at
    ``const COOLDOWN_MS = 30000; //`` and nothing said so. Rather than only
    *announce* that, the rest is asked for: the partial text goes back as an
    assistant turn, ``CONTINUE_PROMPT`` after it, and the pieces are joined.

    Two conditions stop it, and the second is the important one:

    - ``MAX_CONTINUATIONS``, so a model that will not stop cannot spend forever.
    - **Empty text.** When the budget went on reasoning rather than prose there
      is nothing to continue *from*, and asking again would spend the next
      budget the same way. That case is answered by ``brain.agent_reasoning``,
      not by this.

    Joined with no separator, because the cut is mid-token — ``"30000; //"`` and
    ``" Windows above…"`` are two halves of one line, not two lines.
    """
    conversation = list(messages)
    pieces: list[str] = []
    finish = ""
    calls: tuple = ()
    extra = {"tools": tools} if tools else {}

    for _attempt in range(MAX_CONTINUATIONS + 1):
        try:
            choice = _request(conversation, brain, model, extra)
        except LLMError as exc:
            # A server that rejects the `tools` payload outright used to end the
            # turn: both legs spent, nothing answered. Measured against the
            # exact sentence `verify_model`'s own docstring records -- 400
            # "auto" tool choice requires --enable-auto-tool-choice -- which is
            # a self-hosted vLLM without that flag, the local setup the README
            # points at.
            #
            # Narrow on purpose. Only 400, which is the provider saying the
            # request was malformed *as sent*, and only when there were tools to
            # drop: `not extra` means this already is the retry, so no quota is
            # ever paid twice for the same leg. Anything else -- 401, 429, a
            # transport failure -- is not about the tools and is re-raised.
            #
            # `_NO_TOOLS` teaches the marker for exactly this request: the model
            # sees no tools, so the condition it is given matches, and
            # `classify_reply` picks the hand-off back up.
            if not extra or exc.status != 400:
                raise
            extra = {}
            choice = _request(conversation, brain, model, extra)
        # Kept from whichever attempt made them. A reply cut at `max_tokens`
        # carries no tool calls -- the provider emits them whole or not at all
        # -- so in practice this is the last attempt, and taking the last
        # non-empty rather than the last is what makes that an observation
        # instead of an assumption.
        calls = _tool_calls_in(choice) or calls
        # `as_text` holds the null rule this comment used to carry, plus the
        # one nobody had written down: see there.
        text = as_text((choice.get("message") or {}).get("content"))
        finish = str(choice.get("finish_reason") or "")
        pieces.append(text)

        if finish != "length" or not text:
            break
        conversation = _carry_on(conversation, text)

    # `finish` is the *last* one deliberately: if the final piece came back
    # complete the whole thing is complete, and if it is still "length" then
    # continuations ran out and the caller should still say so.
    return Completion(
        text="".join(pieces), finish_reason=finish, tool_calls=calls
    )


def stream_complete_detailed(
    messages: list[dict],
    brain: BrainConfig,
    model: str,
    tools: list[dict] | None = None,
    *,
    on_token=None,
) -> "Completion":
    """Like ``complete_detailed`` but streams text tokens to ``on_token`` live.

    Args:
        on_token: called as ``on_token(chunk: str)`` for each text chunk as it
            arrives. ``None`` degrades to the blocking ``complete_detailed``
            path — so this is a drop-in replacement for all existing callers.

    Returns the same ``Completion`` as ``complete_detailed``, preserving all
    downstream logic (truncation detection, hand-off tool call handling, etc.)

    Reasoning is *not* disabled here — this path is for chat, where the user
    may benefit from the model reasoning. ``stream_with_tools`` is for the
    agent and handles the agent-specific ``brain.agent_reasoning`` flag.
    """
    if on_token is None:
        return complete_detailed(messages, brain, model, tools)

    payload_extra: dict = {}
    if tools:
        payload_extra["tools"] = tools
    payload_extra["stream"] = True

    primary_leg = config_mod.primary_leg(brain)
    api_key = config_mod.resolve_api_key(primary_leg.api_key_env)

    if api_key is None and primary_leg.api_key_env:
        # Key absent — fall back to blocking so the proper MissingApiKey surfaces.
        return complete_detailed(messages, brain, model, tools)

    url = f"{primary_leg.base_url}/chat/completions"
    headers = {
        "Accept": "text/event-stream",
        "HTTP-Referer": "https://github.com/Navaneethp007/majordomo",
        "X-Title": "Majordomo",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload = {
        "model": model,
        "messages": messages,
        "temperature": brain.temperature,
        "max_tokens": limits.MAX_REPLY_TOKENS,
        **payload_extra,
    }

    text_chunks: list[str] = []
    tc_acc: dict[int, dict] = {}
    finish_reason = ""

    try:
        for line in _stream_post(url, headers, payload, brain.timeout):
            chunk = _parse_sse_chunk(line)
            if chunk is None:
                continue
            choices = chunk.get("choices") or []
            if not choices:
                continue
            choice = choices[0]
            if not isinstance(choice, dict):
                continue
            finish_reason = str(choice.get("finish_reason") or "") or finish_reason
            delta = choice.get("delta") or {}
            if not isinstance(delta, dict):
                continue

            content = delta.get("content")
            if isinstance(content, str) and content:
                text_chunks.append(content)
                on_token(content)

            # Tool call chunks (hand-off tool).
            for tc_delta in delta.get("tool_calls") or []:
                if not isinstance(tc_delta, dict):
                    continue
                idx = int(tc_delta.get("index") or 0)
                if idx not in tc_acc:
                    tc_acc[idx] = {"id": "", "name": "", "args": []}
                entry = tc_acc[idx]
                entry["id"] = entry["id"] or str(tc_delta.get("id") or "")
                fn = tc_delta.get("function") or {}
                if not isinstance(fn, dict):
                    continue
                entry["name"] = entry["name"] or str(fn.get("name") or "")
                args_piece = fn.get("arguments") or ""
                if args_piece:
                    entry["args"].append(str(args_piece))

    except Exception:
        if not text_chunks and not tc_acc:
            # Nothing received — clean fallback to blocking.
            return complete_detailed(messages, brain, model, tools)
        # Partial data — discard partial tool calls and mark interrupted, same
        # as stream_with_tools does in its exception branch.
        if tc_acc:
            tc_acc.clear()
        finish_reason = "interrupted"

    # Premature EOF: connection closed without [DONE], no exception raised.
    # Applies to text-only streams too — finish_reason="" means cut short.
    if finish_reason == "":
        if tc_acc:
            tc_acc.clear()
        finish_reason = "interrupted"

    # Reconstruct a Completion compatible with what complete_detailed returns.
    full_text = "".join(text_chunks)
    raw_tool_calls = [
        {
            "id": str(v["id"]),
            "type": "function",
            "function": {
                "name": str(v["name"]),
                "arguments": "".join(v["args"]),
            },
        }
        for _, v in sorted(tc_acc.items())
    ]
    raw_message: dict = {"role": "assistant", "content": full_text if full_text else None}
    if raw_tool_calls:
        raw_message["tool_calls"] = raw_tool_calls

    calls, _broken = _parse_tool_calls(raw_message)

    return Completion(
        text=as_text(full_text),
        finish_reason=finish_reason,
        tool_calls=tuple(calls),
    )


def _roles_using(brain: BrainConfig, model: str) -> list[tuple[str, str, str]]:
    """Which of the six roles point at this model id. Read from the config.

    The role is not passed in anywhere, and it does not need to be: ``brain``
    already holds the mapping, so it can be read backwards. More than one role
    can match — pointing every role at one local model is the normal Ollama
    setup — and all matches are named, because all of them need editing.
    """
    from majordomo.config import MODEL_ROLES

    if not model:
        # An empty id matches every *unset* role, which would name
        # `agent_model` and `fallback_model` as the culprits for a request that
        # had nothing to do with either. "Not set" is not "set to this".
        return []

    return [
        (label, field, purpose)
        for label, field, purpose in MODEL_ROLES
        if (getattr(brain, field, "") or "") == model
    ]


def _provider_name(response: httpx.Response) -> str:
    """The upstream a provider blamed, if it named one.

    OpenRouter routes to Chutes, Targon, DeepInfra and others, and a 429 usually
    says which. Worth extracting rather than dropping, because without it
    "rate limited" sounds like a limit on *your* account when it is often one
    pool being busy — and it is the difference between waiting and switching.
    """
    match = _PROVIDER_NAME.search(response.text[:4000])
    return match.group(1) if match else ""


def describe_failure(response: httpx.Response, model: str) -> str:
    """One legible line about an HTTP failure, with the body kept behind it.

    ── WHY THIS EXISTS ──────────────────────────────────────────────────────
    ``_explain`` declines to decorate anything in ``RETRYABLE_STATUS``, and 429
    is in that set — so a rate limit, the commonest failure on a free tier, was
    the one case that got no formatting at all: 300 characters of provider JSON,
    cut mid-token.

    That gate is right about *advice* and was read as a rule about *formatting*.
    "Do not tell someone to edit their models because a provider was briefly
    busy" does not imply "show them the raw body".

    ── IT ADDS INFORMATION, IT DOES NOT JUST REWORD ─────────────────────────
    The message truncates the body at 300 characters while ``_reset_seconds``
    and ``_daily_limit`` read 4,000. OpenRouter sends no real ``X-RateLimit-*``
    headers — see the note on ``_RESET_STAMP`` — so the only copy of the reset
    stamp is nested in ``error.metadata.headers``, routinely *past the cut*. It
    was already being parsed and thrown away. Worse, ``_worth_waiting``'s branch
    computes the distance, decides retrying is pointless, and discards it: the
    one case where we know exactly what to say said nothing.

    ── WHAT IT MAY NOT DO ───────────────────────────────────────────────────
    **It only ever adds.** A Cloudflare or reverse-proxy 429 answers with HTML,
    so nothing parses and ``<html><head><title>429 Too Many Requests`` is the
    only diagnostic there is. The body therefore stays, after the summary rather
    than instead of it.

    **The status number survives.** Five parametrized tests assert
    ``str(status) in str(exc.value)`` against a fixture whose body is the
    literal string ``"body"`` — the prefix is the only place the number appears.

    **No configuration advice.** ``test_a_transient_failure_gets_no_config_advice``
    asserts neither ``mj config`` nor the substring ``brain.`` appears, and it is
    right: advice that fires on every transient blip trains you to ignore it. The
    free-tier conversation belongs on ``QuotaExhausted``, where ``_daily_limit``
    already has it and already names no config key.

    **Plain ASCII, no markdown.** This string reaches the screen three ways and
    each damages it differently: the agent path sends it through
    ``render.render``, which *consumes* backticks and ``**``; ``brief --explain``
    prints it into a fixed-width column where a newline destroys the alignment;
    and ``safe_print`` may be writing to a cp437 console. So the first line is
    self-contained and anything further is detail below it.

    ── THE SPLIT IS AVAILABLE, NOT JUST INTENDED ────────────────────────────
    "The first line is self-contained" was true of the string and unreachable
    by its consumers: they had ``str(exc)`` and nothing else, so every surface
    treated the whole thing as one atom. ``brief --explain`` worked around that
    by flattening the newline away, and ``agent.Outcome.stopped_because`` did
    not work around it at all — 300 characters of provider JSON became an
    assistant turn in the user's saved transcript. ``failure_headline`` is the
    accessor that was missing; this function is now built on it, so there is
    still one place that decides what the headline says.
    """
    headline = failure_headline(response, model)
    body = response.text[:300].strip()
    if not body:
        return headline
    # Kept, never replaced — see the HTML case above.
    return f"{headline}\n  the provider said: {body}"


def failure_headline(response: httpx.Response, model: str) -> str:
    """The self-contained first line, on its own.

    Split out of ``describe_failure`` rather than duplicated beside it: two
    functions composing the same sentence is how the headline and the message
    would come to disagree about what the failure was.
    """
    status = response.status_code
    headline = f"HTTP {status}"

    if status == 429:
        headline += f": rate limited on {model}" if model else ": rate limited"
        provider = _provider_name(response)
        if provider:
            headline += f" (via {provider})"
        seconds = _reset_seconds(response)
        if seconds is not None:
            # An instant, not a distance, for the reason
            # `_per_minute_sentence` gives: a headline becomes
            # `stopped_because` and then permanent conversation content, and
            # "in about 25s" read later is not stale but false.
            #
            # And dated past an hour, which the first version of this missed:
            # it takes whatever distance a provider sends, including a daily
            # cap's twenty hours, and rendered every one of them as a bare
            # clock time. That is the user's own sentence with the one part
            # that made it checkable removed.
            headline += (
                " - clears at "
                + _clock_time(seconds, with_date=seconds > _DATE_AFTER_SECONDS)
                if seconds
                else " - it says the limit has already cleared"
            )
    else:
        # The provider's own sentence, when there is one. This is the asymmetry
        # worth closing: a rate limit arriving as a *200* carrying an error
        # envelope already got a clean message out of `_error_envelope`, while
        # the same failure arriving as a 429 never called `.json()` at all. Same
        # problem, two qualities of message, decided by the shape the provider
        # happened to pick.
        stated = _stated_message(response)
        if stated:
            headline += f": {_one_sentence(stated)}"

    return headline


#: How much of a provider's own ``error.message`` the headline will carry.
#:
#: The headline was unbounded, which quietly defeated the point of having one:
#: ``error.message`` is whatever the provider put there, and a 503 arriving with
#: 800 characters of repeated prose produced a 1,753-character "one-line"
#: summary. The promise is a legible line, so there has to be a number behind it.
MAX_STATED_CHARS = 160


def _one_sentence(stated: str) -> str:
    """A provider's message, flattened and cut to one legible line.

    ``...`` rather than ``…`` deliberately: this is the string the headline
    contract requires to be plain ASCII, because it reaches a cp437 console
    through ``safe_print``. The full text is still in the body below.
    """
    flat = " ".join(stated.split())
    if len(flat) <= MAX_STATED_CHARS:
        return flat
    return flat[:MAX_STATED_CHARS].rstrip() + "..."


def _stated_message(response: httpx.Response) -> str:
    """``error.message`` from a failure body, if it parses and has one.

    Every step is guarded because a provider can answer anything. The first
    version wrote ``(response.json() or {}).get("error")``, which guards only a
    *falsy* body — so a valid JSON array or bare string raised ``AttributeError``
    out of the retry loop, past ``agent.run`` (which catches ``LLMError``) and
    ``chat.run_agent`` (which catches ``MissingApiKey``), to a bare traceback and
    a dead REPL. That was a strict regression: the string this replaced,
    ``f"HTTP {status}: {text[:300]}"``, could not raise at all.

    This function only ever *adds* to a message that already exists, so every
    unexpected shape has the same correct answer: say nothing, and let the raw
    body through.
    """
    try:
        body = response.json()
    except ValueError:
        return ""
    envelope = body.get("error") if isinstance(body, dict) else None
    if isinstance(envelope, str):
        return envelope.strip()
    if isinstance(envelope, dict):
        stated = envelope.get("message")
        if isinstance(stated, str):
            return stated.strip()
    return ""


def _explain(
    message: str,
    brain: BrainConfig,
    leg: config_mod.Leg,
    model: str,
    status: int | None,
) -> str:
    """Append what to do about it, when there is something to do.

    The failure this project is most likely to hand someone is a default going
    stale: the shipped models are OpenRouter *free* ids, and free ids appear and
    vanish. That arrived as a wall of JSON naming a model id, with nothing to say
    the id is a config value, which role was using it, or that ``mj config``
    exists — so the most probable failure read like a bug in the tool rather than
    a line to edit.

    Only permanent failures get advice. A 429 or a 503 has already been retried
    and has nothing to do with configuration, and telling someone to edit their
    models because a provider was briefly busy would be worse than saying
    nothing.
    """
    if status is None or status in RETRYABLE_STATUS:
        # No status means a transport failure; a retryable one has been retried.
        return message

    if status == 401:
        # The *failing leg's* variable, not `brain`'s. A fallback 401 used to be
        # explained as "Check OPENROUTER_API_KEY" however the fallback had been
        # configured — naming the wrong setting with total confidence, which is
        # the failure the 400 branch below was written about.
        settings = (
            "brain.api_key_env",
            "brain.base_url",
        )
        if leg != config_mod.primary_leg(brain):
            settings = ("brain.fallback_api_key_env", "brain.fallback_base_url")
        if not leg.api_key_env:
            # A keyless config meeting a 401 is not a missing key — it is a
            # disagreement. The config says this endpoint wants no auth and the
            # server says otherwise, so "check your key variable" would name a
            # variable that deliberately does not exist.
            return (
                f"{message}\n"
                f"  This endpoint wants credentials, but `{settings[0]}` is "
                f"empty, which means\n"
                f"  \"no key needed\" — so none was sent. Either point it at a "
                f"variable holding a\n"
                f"  key, or check that `{settings[1]}` is the local server you "
                f"meant."
            )
        return (
            f"{message}\n"
            f"  The provider rejected the credentials. Check {leg.api_key_env} in "
            f"~/.majordomo/.env.\n"
            f"  (`mj config` shows which variable is in use, and whether it is set.)"
        )

    if status == 400:
        # A 400 is the provider saying *this request* was wrong, which is a
        # different failure from 404's "no such model" and 403's "not for you"
        # — and the advice below is about the model id.
        #
        # They were lumped together, and it cost a real diagnosis: a malformed
        # tool call in the history produced a 400, the advice said the id "was
        # rejected and will keep being rejected ... usually a shipped default
        # that has aged out", and the user went and checked whether the model
        # was still free. It was. Confidently wrong advice is worse than none,
        # because it spends the one thing advice has, which is being believed.
        return (
            f"{message}\n"
            f"  The provider rejected the request itself, not the model — "
            f"{model} is reachable.\n"
            f"  A 400 here is usually something in the conversation it could "
            f"not accept; the\n"
            f"  provider's own message above says which part."
        )

    lines = [
        f"  {model} was rejected and will keep being rejected — either the id or",
        "  this account's access to it. Free model ids come and go, so this is "
        "usually a",
        "  shipped default that has aged out rather than anything you did.",
    ]

    roles = _roles_using(brain, model)
    if roles:
        # One per line rather than run together in a sentence: more than one role
        # can point at the same model, and a comma-joined list both reads badly
        # and hides that each one is a separate line to edit.
        width = max(len(field) for _l, field, _p in roles)
        lines.append("  Set by:")
        lines += [f"    brain.{field:<{width}}   {purpose}" for _l, field, purpose in roles]

    # No path named here. `brain` does not carry where it was loaded from, so
    # printing the default location told anyone using `--config other.yml` to edit
    # the wrong file — confidently. `mj config` already prints which file is in
    # use, so pointing at it is both shorter and correct in every case.
    lines.append(
        "  `mj config` shows all seven roles and which file they came from."
    )
    return message + "\n" + "\n".join(lines)


def _request(
    messages: list[dict],
    brain: BrainConfig,
    model: str,
    extra: dict,
    fallback: str | None = None,
) -> dict:
    """The shared request layer: retries, then the fallback model.

    Returns the raw ``choices[0]`` so a caller that needs tool calls can read
    them and one that only wants prose can ignore them. Both go through the same
    retry and fallback path, because a busy pool is a busy pool either way.
    """
    primary_leg = config_mod.primary_leg(brain)
    fallback_leg = config_mod.fallback_leg(brain)
    # `None` means "whatever this config's shared fallback is", so every
    # caller that does not care is unchanged; `complete_with_tools` passes the
    # agent's. An empty *string* is different from `None` and still means
    # disabled, which is what `config.agent_fallback` returns for a config that
    # blanked both fields.
    fallback = (
        (brain.fallback_model or "").strip() if fallback is None else fallback.strip()
    )
    # Same endpoint *and* same credential means one pool, which is the premise
    # every decision below turns on. Asked once, here, so the cap rule and the
    # same-model rule cannot disagree about it.
    shared_pool = config_mod.same_account(primary_leg, fallback_leg)
    # One per-minute wait per *call*, not per leg. Trying the fallback used to be
    # impossible, so each leg having its own budget was free; now it would mean
    # one call could sleep twice `MAX_RATE_LIMIT_WAIT`, which is the measured
    # failure `test_it_waits_at_most_once_per_call` exists to prevent.
    budget = _WaitBudget()

    def with_fallback(primary: LLMError) -> dict:
        """Try the other leg, or explain why there was not one to try."""
        if not fallback or (fallback == model and shared_pool):
            # Enriched here rather than where it was raised, so the advice is
            # composed exactly once however the request gave up.
            #
            # `_explain` appends several lines of configuration advice, so the
            # headline has to be carried across rather than recomputed from the
            # result — this is precisely the site where the message stops being
            # one line.
            raise _as_primary(
                primary,
                _explain(str(primary), brain, primary_leg, model, primary.status),
            ) from primary
        try:
            return _request_one(
                messages, brain, fallback_leg, fallback, extra, budget
            )
        except MissingApiKey:
            # An unkeyed fallback leg is **not configured**, not a failure.
            #
            # The key is resolved before any request, so nothing was spent — and
            # `MissingApiKey` is not an `LLMError`, so without this it would
            # escape `_request` entirely and *replace* the primary's real error.
            # With the shipped defaults that is the common case on day one:
            # OpenRouter keyed, NVIDIA not, and a transient 503 would come back
            # as "Set the NVIDIA_API_KEY environment variable" — which
            # `cli.cmd_brief` exits 1 on. A working command becoming a hard
            # failure over a default the user never chose.
            #
            # Note this branch is unreachable for an *inheriting* fallback: it
            # shares the primary's variable, which must already have resolved
            # for the primary to have sent a request at all. So it only ever
            # fires for a genuinely cross-account fallback, which is why the
            # sentence can state that as a fact.
            raise _as_primary(
                primary,
                _explain(str(primary), brain, primary_leg, model, primary.status)
                + "\n"
                + _not_tried(fallback, fallback_leg),
            ) from primary
        except (QuotaExhausted, RateLimited):
            # The fallback hitting an account-wide cap is the same clear sentence
            # the primary's would have been. Wrapping it in "X failed; fallback
            # also failed" buried it.
            raise
        except LLMError as secondary:
            combined = (
                f"{model} failed ({primary}); fallback {fallback} also failed "
                f"({secondary})"
            )
            # Explained from whichever leg has something actionable to say. It
            # used to be the primary's status always, so a primary 503 plus a
            # fallback 401 produced *no advice at all* — 503 is retryable, and
            # the retryable branch returns the message untouched.
            # The leg, the status *and* the model move together. Explaining a
            # fallback's 404 while naming the primary's id would be the same
            # class of confidently-wrong advice this is fixing.
            if primary.status is None or primary.status in RETRYABLE_STATUS:
                leg, status, blamed = fallback_leg, secondary.status, fallback
            else:
                leg, status, blamed = primary_leg, primary.status, model
            # The worst case for message length in the package: two full
            # failures, each with its own 300-character body and its own
            # newlines, interpolated inside parentheses, and then `_explain`
            # appends to that. The headline is the same sentence built from the
            # two headlines, which is how a reader finds out that both models
            # failed without being handed both bodies to do it.
            #
            # The provider is named only when the legs differ, because under the
            # shipped defaults the two ids can look alike and an identical-
            # looking pair reads as a bug in the retry loop.
            where = "" if shared_pool else f" on {fallback_leg.provider}"
            raise _as_primary(
                primary,
                _explain(combined, brain, leg, blamed, status),
                headline=(
                    f"{model} failed ({primary.headline}); fallback {fallback}"
                    f"{where} also failed ({secondary.headline})"
                ),
            ) from secondary

    try:
        return _request_one(messages, brain, primary_leg, model, extra, budget)
    except (QuotaExhausted, RateLimited) as capped:
        # The cap is on the *account*. When the fallback shares that account the
        # fallback is exactly as exhausted as the primary, so trying it spends
        # nothing but time and turns one clear sentence into two copies of it.
        #
        # Both exception types were raised straight past the fallback on that
        # reasoning, which was sound while `brain` had one endpoint and one key.
        # With two accounts the premise is simply false, and skipping would
        # throw away the working half of the arrangement the fallback exists to
        # provide.
        if shared_pool:
            raise
        # Crossing to another account keeps the *primary's* class and headline:
        # a `QuotaExhausted` that came back as a plain `LLMError` would lose the
        # one sentence in the package that says when the allowance returns, and
        # the symmetric "X failed; fallback also failed" form would bury it —
        # the regression `test_a_daily_cap_on_the_fallback_keeps_its_own_sentence`
        # was written for.
        return with_fallback(capped)
    except LLMError as primary:
        return with_fallback(primary)


def _request_one(
    messages: list[dict],
    brain: BrainConfig,
    leg: config_mod.Leg,
    model: str,
    extra: dict,
    budget: _WaitBudget | None = None,
) -> dict:
    """One model on one endpoint, with retries. See ``_request`` for the rest.

    ``leg`` is where this goes — resolved once by ``config.primary_leg`` or
    ``config.fallback_leg`` rather than read off ``brain`` here, because there
    are now two answers and re-deriving them per use site is how a report starts
    disagreeing with the code.

    ``brain`` stays for ``temperature`` and ``timeout``, which are deliberately
    *not* per-leg: those describe our patience and our taste, not the provider.

    ``budget`` is the per-minute wait allowance, shared across both legs of one
    call. ``None`` means this call owns it, which keeps every direct caller and
    test working.
    """
    # The rule lives in `config.resolve_api_key` — empty name means keyless,
    # named-but-unset is an error. It was stated correctly here and nowhere
    # else, so `tts.speak` and `asr.listen` kept raising on a keyless config.
    api_key = config_mod.resolve_api_key(leg.api_key_env)
    if api_key is None:
        raise MissingApiKey(
            f"Set the {leg.api_key_env} environment variable with your "
            f"{leg.provider} API key."
        )
    if budget is None:
        budget = _WaitBudget()

    url = f"{leg.base_url}/chat/completions"
    headers = {
        "Accept": "application/json",
        # OpenRouter uses these for attribution on free-tier models. Sent to
        # every leg, including one that is not OpenRouter, where they are
        # simply ignored headers.
        "HTTP-Referer": "https://github.com/Navaneethp007/majordomo",
        "X-Title": "Majordomo",
    }
    if api_key:
        # Sent only when there is one. A local server that ignores the header is
        # common, but one that rejects `Bearer ` with nothing after it is not
        # unheard of, and an empty credential is worse than no credential.
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": brain.temperature,
        # From `limits`, where the compaction reserves are written as arithmetic
        # on it. A reply budget and a history budget share one context window,
        # so a literal here and a literal there would hand out the same room
        # twice the first time either moved.
        "max_tokens": limits.MAX_REPLY_TOKENS,
        **extra,
    }

    # One per-minute wait per call, not one per attempt. The provider stated
    # when the window rolls, so waiting past it is authoritative: if the limit
    # is still there afterwards, something other than this window is wrong and
    # a second 26-second pause only makes a failed step slower. Measured
    # against a stub that always refuses: two waits came to 52 seconds inside
    # one agent step.
    last_exc: Exception | None = None
    # The status of the last HTTP response, so the caller can tell a permanent
    # failure from a retried one. None means it never got that far.
    last_status: int | None = None
    # The one-line form of `last_exc`, stated beside it wherever the message
    # grows a provider body. Empty means the message is already one line and
    # `LLMError` should use it as-is.
    last_headline = ""
    for attempt in range(MAX_ATTEMPTS):
        try:
            response = _post(url, headers=headers, json=payload, timeout=brain.timeout)
            if not response.is_success:
                last_exc = Exception(describe_failure(response, model))
                last_headline = failure_headline(response, model)
                last_status = response.status_code
                # Recorded here, where every HTTP failure passes, rather than at
                # each `raise` — there are five of those and they would drift.
                # Before the branching below, so a failure is logged whatever
                # the retry policy then decides to do about it.
                record_failure(
                    model,
                    response.status_code,
                    response.text,
                    messages=messages,
                    tools=bool(extra.get("tools")),
                    base_url=leg.base_url,
                )

                # Permanent failures are not worth a second look. A 403 on
                # OpenRouter means the model is gated to partner apps
                # ("only available on agentic harnesses"), a 404 means the id is
                # wrong, a 401 means the key is — none of which a retry fixes.
                # Retrying them only adds latency to a certain failure.
                if response.status_code not in RETRYABLE_STATUS:
                    break

                # A daily quota is a 429 that no amount of waiting inside this
                # call will clear, and no other model will dodge — the cap is on
                # the account, not the model. Retrying it burns six requests
                # against a limit you have already hit, then reports it as a
                # wall of JSON. Raised immediately, and past the fallback layer,
                # because a fallback is exactly as capped as the primary.
                exhausted = _daily_limit(response)
                if exhausted:
                    raise QuotaExhausted(exhausted)

                # Asked before the generic wait, because the generic wait is
                # what got this wrong: `_worth_waiting` called a 25-second
                # reset waitable and then `_retry_after` could only deliver
                # eight, so the call burned six requests sleeping three
                # seconds — against the same allowance it was waiting out.
                if _per_minute(response):
                    delay = _rate_limit_wait(response)
                    if not budget.spent and attempt < MAX_ATTEMPTS - 1:
                        budget.spent = True
                        time.sleep(delay)
                        continue
                    # Raised past the fallback for the reason a daily cap is:
                    # the limit is on the account, so a second model is exactly
                    # as limited and trying it spends a request to learn
                    # nothing.
                    raise RateLimited(_per_minute_sentence(delay))

                if not _worth_waiting(response):
                    # This limit lifts in minutes, not seconds, so retrying the
                    # same model here is waiting for nothing. The fallback is
                    # still worth a try — it is a different model, and only an
                    # account-wide cap (above) makes that pointless too.
                    break

                if attempt < MAX_ATTEMPTS - 1:
                    # This is the whole point. The old policy retried
                    # immediately, so against a `retry-after: 5` the second
                    # attempt was guaranteed to fail too — every 429 was
                    # effectively one attempt with a cosmetic second.
                    time.sleep(_retry_after(response, attempt))
                continue

            body = response.json()
            envelope = _error_envelope(body)
            if envelope is not None:
                message, code = envelope
                # Checked here as well as in the status branch, because the cap
                # can arrive either way. Reaching it only through the status
                # branch meant a free-tier cap wearing a 200 was retried six
                # times across two models and reported as raw JSON — instead of
                # the sentence naming the reset time.
                exhausted = _daily_limit(response)
                if exhausted:
                    raise QuotaExhausted(exhausted)
                # And the per-minute limit, for the same reason the comment
                # above gives: the cap can arrive wearing either code.
                if _per_minute(response):
                    delay = _rate_limit_wait(response)
                    if not budget.spent and attempt < MAX_ATTEMPTS - 1:
                        budget.spent = True
                        time.sleep(delay)
                        continue
                    raise RateLimited(_per_minute_sentence(delay))

                last_exc = Exception(
                    f"HTTP {response.status_code} carrying an error: {message}"
                )
                # The envelope's own code, not the 200 it arrived wearing — a
                # failure wearing a success code is still that failure.
                last_status = code if isinstance(code, int) else response.status_code
                # A 200 whose body is an error is a failure wearing a success
                # code, so classify it the way the status *should* have been.
                # Retrying a permanent one only adds latency to a certain
                # failure — the same reasoning as the status check above.
                if code is not None and code not in RETRYABLE_STATUS:
                    break
                if attempt < MAX_ATTEMPTS - 1:
                    time.sleep(min(2.0**attempt, MAX_BACKOFF_SECONDS))
                continue

            if not isinstance(body, dict) or "choices" not in body:
                # The one case the old comment here anticipated, and the one it
                # reported worst: `str(KeyError('choices'))` is `"'choices'"`,
                # which says nothing at all. The body is the only thing that
                # explains it, so the body goes in the message.
                raise _Unexpected(
                    f"HTTP {response.status_code} but no 'choices' in the "
                    f"response: {response.text[:300]}",
                    headline=(
                        f"HTTP {response.status_code} but the response had no "
                        "'choices'"
                    ),
                )

            choice = body["choices"][0]
            if not isinstance(choice, dict):
                raise TypeError("choices[0] was not an object")
            return choice
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
            # httpx.HTTPError: network/transport failures.
            # ValueError/KeyError/IndexError/TypeError: a 2xx whose body isn't
            # the expected OpenAI shape — a proxy error envelope returned as 200,
            # say. Both are worth another go, then we give up so the caller can
            # fall back to the raw per-source list.
            last_exc = exc
            # Read off the exception rather than left standing from a previous
            # attempt: a 2xx with no "choices" on attempt two followed by a
            # timeout on attempt three would otherwise report the timeout under
            # the earlier attempt's headline.
            last_headline = getattr(exc, "headline", "")
            # Logged here for the reason the HTTP branch above logs there, and
            # because *not* logging here had a measured cost: a hand-off died on
            # "The read operation timed out" and `failures.jsonl` had no record
            # of it at all, so afterwards there was no way to tell whether the
            # fallback had answered or stalled. `record_failure` only ever ran
            # inside `if not response.is_success`, and a transport failure never
            # gets a response to be unsuccessful.
            #
            # `status=None` is already this module's word for "it never got that
            # far", which is exactly what happened.
            record_failure(
                model,
                None,
                f"{type(exc).__name__}: {exc}",
                messages=messages,
                tools=bool(extra.get("tools")),
                base_url=leg.base_url,
            )

            # A **read** timeout is not worth retrying on this leg.
            #
            # The connection was accepted and the server then stalled for the
            # whole of `brain.timeout`, so two more attempts spend two more
            # timeouts to ask the same stalled endpoint the same question — 120
            # seconds each, measured, six minutes for one blip. The other leg is
            # a different provider entirely and is the thing actually worth
            # trying, so this breaks out to let `_request` reach it.
            #
            # A **connect** timeout keeps its retry: nothing was accepted, the
            # failure is cheap, and a dropped SYN is the case a second attempt
            # genuinely fixes.
            if isinstance(exc, httpx.ReadTimeout):
                break

            if attempt < MAX_ATTEMPTS - 1:
                time.sleep(min(2.0**attempt, MAX_BACKOFF_SECONDS))

    raise LLMError(str(last_exc), last_status, headline=last_headline)
