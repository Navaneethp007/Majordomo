"""Configuration loading.

Shape follows Voicelog's proven approach — a ``DEFAULTS`` dict, a YAML file
merged over it, a frozen dataclass out the other end — with one change: the
merge is **deep**, because Majordomo's config is sectioned (brain / voice /
sources / router) rather than flat. A shallow merge would silently drop
``brain.base_url`` the moment you overrode ``brain.fuser_model``.

Every knob has a default, so Majordomo runs with no config file at all.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from majordomo.paths import default_config_path


class ConfigFileNotFound(Exception):
    """Raised when an explicitly-supplied config path does not exist."""


class NoSuchSetting(Exception):
    """A dotted key that is not a settable scalar in ``DEFAULTS``.

    Typed so ``cli`` can print it and exit rather than writing a key nothing
    reads. A config that silently accepts ``brain.agent_resoning`` is worse than
    one that refuses it: ``build`` ignores unknown keys by design, so the typo
    would look like it worked and change nothing.
    """


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

DEFAULTS: dict[str, Any] = {
    # The brain: reads raw source data, reasons, writes the briefing.
    "brain": {
        "provider": "openrouter",
        "base_url": "https://openrouter.ai/api/v1",
        "api_key_env": "OPENROUTER_API_KEY",
        # Per-role models, so each job gets the right shape without touching
        # code. Every one below was chosen by running the *actual prompt for
        # that role* — a model card says nothing useful here. Two lessons paid
        # for on 2026-09-05:
        #
        #   - "high-throughput agentic" can mean a reasoning model that emits
        #     its chain of thought. nemotron-3.5-lightning answered the fuse
        #     prompt with nine paragraphs of deliberation, which would have been
        #     read aloud. It is excellent at tool calling and wrong for prose.
        #   - "free" does not mean reachable. thinkingmachines/inkling:free
        #     returns a hard 403 — it is gated to partner apps.
        #
        # Deliberately two providers. Gemma 429'd across every role at once when
        # they were all Google-served; one busy pool should not be able to do
        # that.

        # Compression, once per source. A trivial job that runs on every wake:
        # speed and availability matter, depth does not.
        "worker_model": "dots-studio/dots-3-note-preview:free",
        # Four sentences of spoken prose. Chosen for instruction-following, not
        # speed: given an empty DECISIONS block and tempting CONTEXT, it has to
        # say "nothing needs you" rather than promote something. Minimax failed
        # that; every model here was re-tested against it on 2026-09-08 and
        # passed. Latency matters least in this role — the briefing is spoken
        # while you are walking back to the desk, not typed at.
        "fuser_model": "nvidia/nemotron-3-ultra-550b-a55b:free",
        # The escalation path: read an oversized payload in chunks and extract
        # what matters. Also unattended, so the same reasoning applies.
        #
        # Was `nvidia/nemotron-3-super-120b-a12b:free` until 2026-10-23, when it
        # turned out to be **dead rather than merely stale**: the endpoint
        # answers `404 Function '...': Not found for account`. Its listing still
        # looks fine — free, no expiry date, 262,144 context — and only
        # `/models/{id}/endpoints` says otherwise, with `status: -5`.
        #
        # That value is undocumented. OpenRouter's SDKs define the enum
        # (0, -1, -2, -3, -5, -10) and name the constants `EndpointStatusMinus5`
        # and so on, which says nothing. It was established by asking: of 17
        # sampled free endpoints, 14 were 0 and 3 were -5, and the one that
        # could be tested returned 404.
        #
        # This is the role that hides such a thing best: it fires only when a
        # payload passes `router.size_threshold_tokens`, so it can be broken for
        # weeks without a briefing visibly failing.
        #
        # Replacement measured rather than assumed. On a 37,000-token payload —
        # near what this role actually sees — lightning answered correctly in
        # 9.9s against nemotron-ultra's 7.0s. Small payloads were far slower
        # (94s once, 27s warm), which reads as cold-start queueing rather than
        # anything size-dependent, and this role is unattended anyway.
        "reducer_model": "nvidia/nemotron-3.5-lightning:free",
        # `mj ask` and `mj chat`. A different job from the briefing roles: those
        # compress a payload once, this has to hold a thread across twenty turns
        # and disagree with you — and you are sitting there while it does, so
        # consistency beats peak quality. Measured over three runs on
        # 2026-09-08: this one 2.0–2.5s, nemotron-ultra 0.7–31.4s. The tail is
        # what you feel.
        "chat_model": "dots-studio/dots-3-note-preview:free",
        # `mj do` and `/agent`. Split from chat_model because the two roles want
        # different things: chat wants a model that talks like a colleague,
        # while the agent wants one that writes code and calls tools reliably —
        # and the agent runs many turns, so its latency compounds where chat's
        # does not. Empty means "use chat_model", which is what it did before
        # this existed.
        #
        # Was `poolside/laguna-s-2.1:free` until 2026-10-10. OpenRouter's model
        # registry carries an `expiration_date` per model and gave that one
        # 2026-10-31, so this is a move made before the deadline rather than
        # after the outage — the same reason `fallback_model` exists at all.
        #
        # Chosen because it is the only free tool-calling model built for this
        # role rather than adapted to it: "Cohere's first agentic coding model",
        # 30B total with 3B active. 256,000 context against the 262,144 it
        # replaces, so the compaction threshold below needed no change to make
        # the swap — 18% of the window became 19%.
        #
        # The alternative named here was `nvidia/nemotron-3-super-120b-a12b:free`
        # until 2026-10-23, when that model turned out to be returning 404 — see
        # `reducer_model` above. A second choice that does not work is worse than
        # none, because it is the one reached for in a hurry.
        "agent_model": "cohere/north-mini-code:free",
        # Tried once, for any role, when its own model fails a retryable way.
        #
        # This exists because free tiers move underneath you. On 2026-09-08
        # every model this file previously named had stopped being free —
        # minimax returned "This model is unavailable for free" and GLM had left
        # the free list entirely. A fallback on a different provider is what
        # keeps one such change from taking out every role at once.
        #
        # Set to "" to disable. A fallback equal to the primary **on the same
        # endpoint** is skipped; the same id reached through a second provider
        # is a real second route, which is why that check compares the leg and
        # not just the id.
        #
        # NVIDIA's own spelling, i.e. the OpenRouter id without `:free`, because
        # `fallback_base_url` below points at NVIDIA. The suffix is OpenRouter's
        # listing convention, not part of the model's name.
        #
        # This also fixes something that was silently true for weeks: `fuser_model`
        # and `fallback_model` were the *same OpenRouter id*, and the skip
        # compared ids — so the role that writes the spoken briefing had no
        # fallback at all.
        "fallback_model": "nvidia/nemotron-3-ultra-550b-a55b",
        # The agent's own fallback, because one id cannot serve five roles.
        #
        # `fallback_model` above stands in for `worker`, `fuser`, `reducer` and
        # `chat`, which need a model that writes prose. The agent needs one that
        # calls tools against a 6,209-character schema and does it two dozen
        # times in a task. Those are different requirements, and the single
        # field could only ever satisfy one set.
        #
        # Measured on this endpoint, eight sequential agent-shaped calls each
        # (~30k-token prompt, all nine schemas), median round trip:
        #
        #     nemotron-3.5-super-vl-120b-a12b   1.0s   12B active
        #     nemotron-3-ultra-550b-a55b        1.9s   55B active
        #     mistral-large-4-1t-a52b          12.1s   emits parallel calls
        #     minimax-m3.1-flash              103.0s   unusable, despite "flash"
        #
        # All four emit valid tool calls, which the registry cannot tell you:
        # NVIDIA publishes `id` and `owned_by` and nothing else. Chosen for
        # being the fastest of them, not for being the largest — the agent pays
        # this latency once per step, up to `agent_max_steps`.
        #
        # Empty means "use `fallback_model`", which is what `agent_fallback`
        # resolves. Set to "" if you want the single-fallback behaviour back.
        "agent_fallback_model": "nvidia/nemotron-3.5-super-vl-120b-a12b",
        # When a chat's total context passes this, fold the oldest turns into a
        # summary and keep the recent ones verbatim. This is the alarm, not the
        # target.
        #
        # `0` means "derive it from the model's context window" — see
        # `majordomo.limits`, which owns the arithmetic and the fallback. These
        # were 32_000 and 48_000, chosen for models that no longer exist: a
        # context window is a fact about the model, so a constant here goes
        # stale in silence every time a model changes. Any non-zero value is
        # obeyed verbatim and costs no lookup.
        "chat_compact_threshold_tokens": 0,
        # The same alarm for `mj do` and `/agent`, which needs its own number:
        # a chat turn is a sentence, an agent turn can be an 8,000-character
        # file, and one knob serving both would be too low to be useful for one
        # and too high to fire for the other.
        #
        # `limits` keeps them apart with a reserve each — and the agent's is the
        # larger, so from the same window it resolves *lower* than chat's. That
        # inverts the two constants this replaced (48,000 against 32,000), which
        # is the point: an agent step must leave room for a reply, nine tool
        # schemas and however many tool results the model asked for, so it has
        # to fold sooner rather than later.
        "agent_compact_threshold_tokens": 0,
        # Let the agent's model think before it answers. Off, and that is a
        # measured decision rather than a preference.
        #
        # Every model configured here is reasoning-capable, and the reasoning
        # text comes out of the same `max_tokens` the answer does — majordomo
        # then discards it, because nothing reads it. Measured against
        # `cohere/north-mini-code:free` at a 600-token budget:
        #
        #     no parameter          717 reasoning tokens,     0 chars of answer
        #     reasoning effort low  764 reasoning tokens,     0 chars  <- ignored
        #     reasoning max_tokens  698 reasoning tokens,     0 chars  <- ignored
        #     reasoning disabled      0 reasoning tokens, 2,541 chars
        #
        # So it spends the whole budget thinking, ignores every attempt to cap
        # how much, and writing nothing down is the result. It happened twice in
        # one real session: nine tool calls, then no summary at all.
        #
        # True puts it back, and there is a real argument for that — reasoning is
        # plausibly what makes a model good at choosing tools. If the agent's
        # tool choices get worse, this is the line to change.
        "agent_reasoning": False,
        # The shell the agent is told `run_command` uses. Empty means "ask the
        # machine" — `tools.shell_name()`, which reads COMSPEC on Windows and
        # answers `/bin/sh` on POSIX.
        #
        # Nothing used to tell the model the platform at all. It inferred one
        # from the backslashes in `Project directory: C:\Users\...`, which
        # worked with one model and had the next reach for `tail` — "'tail' is
        # not recognized as an internal or external command".
        #
        # Set it when the detected answer is not the one you want described:
        # `powershell` if you would rather the agent wrote PowerShell, `bash` on
        # a machine where that is what a shell means. It changes what the model
        # is *told*, not what runs — so a value that disagrees with the real
        # shell is worse than leaving this empty.
        # ── The fallback's own provider ─────────────────────────────────────
        # Empty means "inherit the primary's". These name NVIDIA's own endpoint
        # because a fallback on the same host as the primary is not a fallback:
        # when OpenRouter answered `400 Provider returned error` on 2026-10-23,
        # the "fallback" failed in the same request to the same host, which is
        # what one endpoint predicts.
        #
        # The ids differ by exactly the suffix. `nvidia/nemotron-3-ultra-550b-a55b:free`
        # is OpenRouter's spelling of a model NVIDIA serves itself as
        # `nvidia/nemotron-3-ultra-550b-a55b` — checked against
        # `integrate.api.nvidia.com/v1/models`, which lists 85 models including
        # that one.
        #
        # Worth recording what this makes possible: `nvidia/nemotron-3-super-120b-a12b`
        # is *alive* on NVIDIA's endpoint while OpenRouter's route to it answers
        # `404 Not found for account` with `status: -5`. The model was never
        # dead; one provider's route to it was. That is this feature's whole
        # argument, in one data point.
        #
        # **Inert until keyed.** With `NVIDIA_API_KEY` unset the fallback counts
        # as *not configured* rather than as broken: `llm._request` raises the
        # primary's real error and appends one line naming the variable. Without
        # that, a transient OpenRouter 503 would turn into "Set the
        # NVIDIA_API_KEY environment variable" — a working command becoming a
        # hard failure over a default the user never chose, since `MissingApiKey`
        # is what `mj brief` exits 1 on.
        "fallback_provider": "nvidia",
        "fallback_base_url": "https://integrate.api.nvidia.com/v1",
        "fallback_api_key_env": "NVIDIA_API_KEY",
        "agent_shell": "",
        # Seconds `run_command` gives a command before killing it.
        #
        # 120 is right for the thing this was written for — a stuck test run —
        # and wrong for an install. `npm install` on a cold cache routinely
        # passes two minutes, so on 2026-10-25 an agent asked to set up a Node
        # project could not finish one: the command was killed, and the only
        # inference available from "exceeded 120s" is to bound the runtime, so
        # it tried `timeout 60 npm install` — which on cmd.exe is a *sleep* with
        # different syntax — twice, and hit the step cap.
        #
        # Raise it if you work in ecosystems that install slowly. Do not raise
        # it hoping to run a dev server: those never exit, so a bigger number
        # only means waiting longer for the same kill.
        "agent_command_timeout": 120,
        # How many model calls one agent task may take before it stops.
        #
        # A real number rather than 0-means-derive, which is what every
        # other agent integer here uses: there is nothing to derive a step
        # count from. A window bounds how much one step may carry, not how
        # many steps a job is worth.
        #
        # 24 is what shipped and stays. Two measured runs hit it without
        # finishing, and in both the steps were wasted rather than too few:
        # a 256-line file read six times because the truncation notice did
        # not say which lines came back, then all of those reads repeated
        # because a stopped run told the user it had been capped and told
        # the model nothing. Both are fixed. Raise this for a job that is
        # genuinely large — a fifteen-file rewrite is not a 24-step task
        # — rather than to paper over a loop, which a bigger number only
        # makes more expensive.
        "agent_max_steps": 24,
        # Where `read_file` may reach beyond the project directory. Empty means
        # the user's profile (Path.home()). Set to an absolute path to widen or
        # narrow the reach; leave empty to get the default.
        #
        # Note: `str(Path("").expanduser())` is `"."` on most platforms, not
        # home. `agent.run` resolves this with `_resolve_read_base`, which catches
        # the empty case explicitly rather than passing it to `expanduser`.
        "agent_read_root": "",
        "timeout": 120.0,
        "temperature": 0.3,
    },
    # The voice: speaks the briefing. A separate vendor from the brain by
    # necessity — one to think, one to speak (spec §3). OpenRouter thinks,
    # NVIDIA speaks.
    #
    # To use ElevenLabs instead, three lines change:
    #   provider: elevenlabs
    #   voice_id: pNInz6obpgDQGcFmaJgB     # Adam; must NOT be a Voice Library
    #   model: eleven_flash_v2_5           # voice, which free accounts get 402 on
    #   api_key_env: ELEVENLABS_API_KEY
    "voice": {
        "enabled": True,
        "provider": "nvidia",
        # For Riva this is a voice *name*, not an opaque id like ElevenLabs uses.
        "voice_id": "Magpie-Multilingual.EN-US.Sofia",
        "model": "",  # unused by Riva; the function_id selects the model
        "api_key_env": "NVIDIA_API_KEY",
        "timeout": 90.0,
        # NVCF function id for magpie-tts-multilingual. Riva-only; ignored by
        # every HTTP provider.
        "function_id": "877104f7-e885-42b9-8de8-f6e4c6303969",
        "language": "en-US",
        "sample_rate": 44100,
        # How long an unchanged situation stays quiet under --speak-if-needed.
        # Without this, every modern-standby resume re-reads the same blocked
        # session aloud, and a cold boot says everything twice (OnLogon then
        # OnBoot a minute later).
        "repeat_after_minutes": 120,

        # ── Speech *in*, as opposed to out ──────────────────────────────────
        # Riva does ASR as well as TTS: same endpoint, same key, same package.
        # What differs is the NVCF function — each model is its own function id,
        # so this cannot be inferred from the TTS one and must be set. Find it
        # on the model's page at build.nvidia.com.
        "asr_function_id": "",
        # Blank means "same as voice.provider". Kept separate so speech in and
        # speech out can come from different vendors without a second config
        # section — you might want a local Whisper reading a cloud voice.
        "asr_provider": "",
        # Speech in over plain HTTP, for anything speaking OpenAI's
        # /v1/audio/transcriptions shape — Groq, OpenAI, or a whisper server on
        # your own machine. Only consulted by the `openai` adapter; Riva uses
        # the gRPC endpoint and ignores all three.
        "asr_base_url": "",
        # Empty means "use voice.api_key_env", the way asr_provider defaults to
        # voice.provider. NOT "keyless" — that is spelled by blanking
        # api_key_env itself, which is the rule brain already documents, and it
        # then resolves through to here. The one arrangement this cannot express
        # is a keyless ASR endpoint beside a keyed TTS one.
        "asr_api_key_env": "",
        "asr_model": "",
        "asr_language": "en-US",
        # 16kHz is the ASR standard and a quarter the bytes of the TTS rate.
        # Speech recognition gains nothing from the extra bandwidth.
        "asr_sample_rate": 16000,
        # A hard cap on one utterance, and at the prompt it is the *only*
        # automatic cut-off: Ctrl+N starts and stops recording, so no amount of
        # quiet ends it short of `asr.IDLE_STOP_MS`.
        #
        # 90 seconds rather than the 30 this was, because 30 is reachable by a
        # long answer and would reintroduce the cut-off push-to-talk removed.
        # Not 120, which looks like the rounder number: `_transcribe_nvidia`
        # sends the whole recording as one unary gRPC message and sets no
        # channel options, so gRPC's default 4MB limit applies — 120s of 16kHz
        # mono 16-bit is 3.84MB, which fails only on long utterances and only
        # sometimes. 90s is 2.88MB, with room.
        "listen_max_seconds": 90.0,
        # The key that starts listening from the chat prompt, as a raw control
        # character. Default is Ctrl+N (\x0e).
        #
        # NOT Ctrl+M: that is byte 13, which is exactly what Enter sends — a
        # terminal cannot tell them apart, so binding it would make Enter
        # start recording.
        "listen_key": "\x0e",
        # How long a pause means "I have finished" rather than "I am
        # thinking". 0 uses asr.TRAILING_SILENCE_MS.
        #
        # This no longer applies at the chat prompt, where Ctrl+N starts and
        # stops recording and a pause is only a pause — because no threshold
        # can tell those two apart, which is why guessing cut people off. It
        # still governs `mj mic`'s report and any caller that records with no
        # stop key.
        "trailing_silence_ms": 0,
        # RMS below which a 30ms chunk counts as quiet. 0 uses
        # asr.SILENCE_RMS. Raise it in a noisy room, where background
        # sound keeps the recorder alive; lower it for a soft voice.
        "silence_rms": 0,
    },
    "sources": {
        "github": {
            "enabled": True,
            # Checked only if `gh auth token` is unavailable.
            "token_env": "MAJORDOMO_GH_TOKEN",
            "api_base": "https://api.github.com",
            "timeout": 30.0,
            # How far back `mj activity` reaches, and how much of the cache is
            # considered current on read. Older entries stay on disk — pruning
            # happens at read time, not by rewriting the log.
            "activity_days": 90,
            # Results per request. 100 is GitHub's maximum.
            "activity_per_page": 100,
            # How many pages to walk per search, so 5 x 100 = 500 each.
            #
            # Set from measurement, not taste: one real 90-day window here held
            # 319 commits, so the first guess of 3 pages still truncated. Five
            # covers a busy quarter with headroom.
            #
            # Bounded on purpose. GitHub caps search at 1000 results however
            # many pages you ask for, and an unbounded loop against a
            # rate-limited endpoint turns a refresh into a stall. When a search
            # still has more than this, `mj activity --refresh` says so rather
            # than silently reporting a ceiling as a count.
            "activity_max_pages": 5,
        },
        "gmail": {
            # A digest source: it never contributes needs-you items.
            #
            # Off by default, because nothing provisions credentials for you.
            # Left on, a fresh install fails this source on every run, and the
            # wake trigger would announce that failure aloud every time. Turn it
            # on in ~/.majordomo/config.yml once GMAIL_ADDRESS and
            # GMAIL_APP_PASSWORD are in ~/.majordomo/.env.
            "enabled": False,
            "address_env": "GMAIL_ADDRESS",
            # An app password, not your account password. Requires 2-Step
            # Verification to be on: myaccount.google.com/apppasswords
            "password_env": "GMAIL_APP_PASSWORD",
            # Gmail search syntax. Both halves earn their place: this account
            # has 18,103 unread and `to:me` only narrows that to 17,882, because
            # it matches anything delivered to the address. Recency plus Gmail's
            # own Primary category is what cuts it to ~17/day.
            "query": "is:unread in:inbox category:primary newer_than:1d",
            # A hard cap regardless of what the query is edited to.
            "max_messages": 20,
            "timeout": 30.0,
            # Per-address connect budget. imap.gmail.com resolves to IPv6
            # before IPv4, and on a host with no IPv6 route the default walk
            # costs ~42s. Short budget + IPv4-first makes that ~0.1s.
            "connect_timeout": 5.0,
        },
        "sessions": {
            "enabled": True,
            # Sessions older than this are stale — a machine that slept for a
            # week should not be briefed about last Tuesday's terminal.
            "stale_after_hours": 72,
            # An `active` session that has not made a sound for this long is
            # presumed gone. SessionEnd cannot fire when a process is killed,
            # so without this a crashed window stayed "active" for three days.
            # Stop fires at every turn end, so a working session refreshes this
            # constantly; only a dead one goes quiet.
            "active_timeout_minutes": 90,
        },
    },
    # What Majordomo has learned about you. One file per fact under
    # ~/.majordomo/memory/, plus an index small enough to send every turn.
    "memory": {
        "enabled": True,
        # How many memory *bodies* get loaded alongside the index. The index is
        # always sent in full; bodies are the expensive part, so only the ones
        # whose description matches the question come along.
        "max_bodies_loaded": 8,
    },
    # `mj start` and the /build command inside a chat.
    "scaffold": {
        # Where new projects are created. `~` is expanded at load time.
        "root": "~/projects",
    },
    # The escalation gate. Deliberately deterministic: we don't spend a model
    # call deciding whether to use a model (spec §5).
    #
    # 50k rather than the spec's 8k: free-tier context windows are now 256k+,
    # so "it won't fit in one prompt" stopped being the real constraint. What
    # escalation actually buys is *attention* — a model handed 50k tokens of
    # mixed PRs and notifications summarises blandly and drops things, where
    # chunk-then-merge forces it to look at each part. Lower this to see the
    # fork fire on ordinary volume.
    "router": {
        "size_threshold_tokens": 50_000,
    },
}


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------


#: The six model roles: label, the ``BrainConfig`` field, and what it is for.
#:
#: One table, because two places need it and they must not disagree. ``mj config``
#: prints it, and ``llm`` reads it backwards — given a model id that a provider
#: rejected permanently, it names which role was pointing at it and therefore
#: which line of config to edit.
#:
#: The purposes are the strings a user reads, so they are phrased for that and
#: are asserted on by the tests for ``mj config``.
MODEL_ROLES: tuple[tuple[str, str, str], ...] = (
    ("worker", "worker_model", "compress each source"),
    ("fuser", "fuser_model", "write the spoken briefing"),
    ("reducer", "reducer_model", "handle an oversized payload"),
    ("chat", "chat_model", "mj ask, mj chat"),
    ("agent", "agent_model", "mj do, /agent"),
    ("fallback", "fallback_model", "when a role's model fails"),
    ("agent-fallback", "agent_fallback_model", "when the agent's model fails"),
)

#: The fields whose requests go to the fallback leg rather than the primary's.
#:
#: Two consumers in ``cli`` — which registry ``--pick`` asks, and which rows get
#: an expiry column — and they must not disagree about it. Both were written as
#: ``field == "fallback_model"`` while there was one such field; a second one
#: would have been silently pointed at the wrong provider's catalogue, and shown
#: expiry dates from a registry that has never heard of it.
FALLBACK_FIELDS = frozenset({"fallback_model", "agent_fallback_model"})


@dataclass(frozen=True)
class RoleNeeds:
    """What a role requires of a model, for ``mj config --pick``.

    A table beside ``MODEL_ROLES`` rather than a fourth element on it. Widening
    that tuple would break all three ``for … in MODEL_ROLES`` unpacks
    (``cli``, ``llm._roles_using``, and the test that checks they agree), and a
    *capability* is a different fact from a *purpose*: the purpose is prose for
    a human, this is a filter. ``test_the_role_needs_cover_every_role`` keeps
    the two tables over one set of keys, which is the derived-not-duplicated
    discipline without the breakage.

    Attributes:
        tools: the role calls tools, so the model must support them.
        min_context: the smallest useful window, or 0 for "anything".
    """

    tools: bool = False
    min_context: int = 0


#: Role label -> what that role needs. Keyed by the same labels as MODEL_ROLES.
ROLE_NEEDS: dict[str, RoleNeeds] = {
    # Compression of one source's payload. Short in, short out.
    "worker": RoleNeeds(),
    # Four sentences of spoken prose; chosen for instruction-following.
    "fuser": RoleNeeds(),
    # The escalation path: it exists *because* a payload was too big, so a
    # small window is the one disqualifying property. `MAX_THRESHOLD` is the
    # figure `limits` already calls "past this, folding less stops helping".
    "reducer": RoleNeeds(min_context=128_000),
    # A conversation, held across twenty turns — and, since the hand-off became
    # a tool call, one tool. `tools.HANDOFF_TOOL` has the measurements: a signal
    # written into prose could not be made reliable in six attempts, and the
    # fix moved it onto the channel the API guarantees.
    #
    # So this role's requirement changed, and the honest place to say so is
    # here, where `--pick chat` reads it. A chat model that cannot call a tool
    # still *works* — `chat._offer_agent` keeps the marker path for a provider
    # with no tool support, which the zero-key Ollama setup needs — but it works
    # in the degraded way, and offering it first in a picker would be
    # recommending that.
    "chat": RoleNeeds(tools=True),
    # `mj do` and `/agent`. Tool calling is not optional — a model without it
    # cannot do anything at all here, which is the failure worth preventing at
    # the point of choosing rather than discovering mid-task.
    "agent": RoleNeeds(tools=True),
    # Stands in for *any* role, including the agent, so it needs the union of
    # what they need. `complete_with_tools` routes through it.
    "fallback": RoleNeeds(tools=True),
    # The agent's own second choice, so it needs exactly what `agent` needs.
    #
    # **Deliberately no `min_context`**, though there is an argument for one:
    # the agent packs history up to `agent_threshold`, which derives from the
    # *primary's* window and is capped at `limits.MAX_THRESHOLD` (128,000), and
    # a fallback with a smaller window would fail on a long task. It is not a
    # filter because it cannot be an honest one. The providers worth falling
    # back to publish no context length at all — NVIDIA's listing is `id` and
    # `owned_by` — so the filter would silently hide every model on exactly the
    # legs this role exists for. Both candidates measured here accepted a
    # 167,000-token prompt; `agent_compact_threshold_tokens` is the setting for
    # a fallback that cannot.
    "agent-fallback": RoleNeeds(tools=True),
}


@dataclass(frozen=True)
class BrainConfig:
    provider: str
    base_url: str
    api_key_env: str
    fuser_model: str
    reducer_model: str
    worker_model: str
    timeout: float
    temperature: float
    # Defaulted so every existing construction of BrainConfig keeps working.
    chat_model: str = "dots-studio/dots-3-note-preview:free"
    agent_model: str = "cohere/north-mini-code:free"
    fallback_model: str = "nvidia/nemotron-3-ultra-550b-a55b:free"
    # Empty means *inherit* `fallback_model`, resolved by `agent_fallback`.
    #
    # Empty on the dataclass while `DEFAULTS` names a model, for the reason the
    # three `fallback_*` endpoint fields below give: every hand-built
    # `BrainConfig` in the suite keeps the behaviour it was written for, and
    # only a config that went through `build` gets the agent its own fallback.
    agent_fallback_model: str = ""
    # 0 means "ask the model how big its context window is". Resolved by
    # `majordomo.limits`, which also holds the fallback for when it cannot be
    # asked — so the real numbers live in exactly one place instead of three.
    chat_compact_threshold_tokens: int = 0
    agent_compact_threshold_tokens: int = 0
    # Off because reasoning spends the reply budget and majordomo discards it.
    # The measurements are in `DEFAULTS`.
    agent_reasoning: bool = False
    # Empty means `tools.shell_name()` — what `shell=True` really invokes.
    agent_shell: str = ""
    # Seconds before `run_command` kills what it started. See DEFAULTS.
    agent_command_timeout: int = 120
    # Model calls one agent task may take. See DEFAULTS for why 24, and
    # why it is not 0-means-derive.
    agent_max_steps: int = 24
    # Empty means Path.home() — resolved by agent._resolve_read_base, never by
    # build(), because Path("").expanduser() gives "." (the cwd), not home.
    agent_read_root: str = ""
    # ── Where the fallback model lives ──────────────────────────────────────
    # Empty means "inherit the primary's", exactly as `asr_*` does for voice —
    # and, as there, empty means *inherit* and not *keyless*. Keyless is spelled
    # by blanking `api_key_env` itself, which then resolves through to here. The
    # one arrangement this cannot express is a keyless fallback beside a keyed
    # primary.
    #
    # Defaulted empty on the dataclass while `DEFAULTS` names NVIDIA, which is
    # deliberate: every hand-built `BrainConfig` in the suite keeps its
    # single-endpoint behaviour, and only a config that went through `build`
    # gets a second provider.
    fallback_provider: str = ""
    fallback_base_url: str = ""
    fallback_api_key_env: str = ""


@dataclass(frozen=True)
class VoiceConfig:
    enabled: bool
    provider: str
    voice_id: str
    model: str
    api_key_env: str
    timeout: float
    repeat_after_minutes: int = 120
    # Riva-only. Defaulted so the ElevenLabs path never has to know they exist.
    function_id: str = ""
    language: str = "en-US"
    sample_rate: int = 44100
    # Speech in. Defaulted so nothing that builds a VoiceConfig by hand breaks.
    asr_function_id: str = ""
    asr_provider: str = ""
    asr_base_url: str = ""
    asr_api_key_env: str = ""
    asr_model: str = ""
    asr_language: str = "en-US"
    asr_sample_rate: int = 16000
    listen_max_seconds: float = 90.0
    listen_key: str = "\x0e"
    # 0 means "use the module default". Both depend on the speaker and the
    # room, which no default can know: how long a thinking pause runs before
    # it means "I have finished", and how quiet the room actually is.
    trailing_silence_ms: int = 0
    silence_rms: int = 0


@dataclass(frozen=True)
class GitHubConfig:
    enabled: bool
    token_env: str
    api_base: str
    timeout: float
    activity_days: int = 90
    activity_per_page: int = 100
    activity_max_pages: int = 5


@dataclass(frozen=True)
class GmailConfig:
    enabled: bool
    address_env: str
    password_env: str
    query: str
    max_messages: int
    timeout: float
    connect_timeout: float = 5.0


@dataclass(frozen=True)
class SessionsConfig:
    enabled: bool
    stale_after_hours: int
    active_timeout_minutes: int = 90


@dataclass(frozen=True)
class SourcesConfig:
    github: GitHubConfig
    gmail: GmailConfig
    sessions: SessionsConfig


@dataclass(frozen=True)
class RouterConfig:
    size_threshold_tokens: int


@dataclass(frozen=True)
class MemoryConfig:
    enabled: bool = True
    max_bodies_loaded: int = 8


@dataclass(frozen=True)
class ScaffoldConfig:
    #: Already expanded — ``~`` is resolved in ``build()``, not by the caller.
    root: str = ""


@dataclass(frozen=True)
class MCPServerConfig:
    """One entry under ``mcp.servers`` in the config file.

    ``transport`` is ``"stdio"`` (spawn a process) or ``"http"`` (POST requests).
    ``command`` is used for stdio; ``url`` and ``api_key_env`` for http.
    """

    name: str
    transport: str = "stdio"
    command: tuple = ()   # sequence of strings; tuple because frozen
    url: str = ""
    api_key_env: str = ""


@dataclass(frozen=True)
class MCPConfig:
    """The ``mcp:`` top-level section.

    ``servers`` lists external tool servers to connect at agent startup.
    ``auto_approve`` lists ``server/tool`` names that run without asking —
    treat these the same as native free reads.
    """

    servers: tuple = ()        # tuple[MCPServerConfig, ...]
    auto_approve: tuple = ()   # tuple[str, ...]


@dataclass(frozen=True)
class Config:
    brain: BrainConfig
    voice: VoiceConfig
    sources: SourcesConfig
    router: RouterConfig
    # Defaulted so a Config built before these existed still constructs.
    memory: MemoryConfig = MemoryConfig()
    scaffold: ScaffoldConfig = ScaffoldConfig()
    mcp: MCPConfig = MCPConfig()


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


#: Said by an adapter whose endpoint is a fixed cloud address, when
#: ``resolve_api_key`` hands it ``""``.
#:
#: ``""`` means "this endpoint wants no key", and that is true of a configurable
#: ``base_url`` pointing at a local server. It is never true of ElevenLabs or of
#: NVIDIA's NVCF endpoint, which are string literals in their adapters — so an
#: empty variable name there is a misconfiguration, and the honest answer is the
#: one ``_transcribe_openai`` already gives about ``asr_model``: name the setting
#: rather than send a request that cannot work and quote the vendor's 401 back.
#:
#: Applying ``if api_key:`` to those three instead — the guard ``llm`` and
#: ``_transcribe_openai`` use — would have been copying a rule past its premise.
KEYLESS_UNSUPPORTED = (
    "{provider} always needs a key, so {setting} cannot be empty — point it at "
    "an environment variable that holds one."
)


def resolve_api_key(env_name: str) -> str | None:
    """The credential a named environment variable holds. Here, once, for all of it.

    Two answers, and the distinction is the whole point:

    - ``""`` — the variable name is empty, meaning *this endpoint wants no key
      at all*. That is how you reach a local server: Ollama, llama.cpp, LM
      Studio, a self-hosted whisper. Every model is a config value and
      ``base_url`` can point anywhere, but without this there is no way to say
      "no key" that does not read as "you forgot the key".
    - ``None`` — a variable *was* named and is unset or empty. Naming a variable
      is a promise that it holds something, so this stays an error. It is also
      the common case, and the one the callers' messages are written for.

    The caller raises, because the three of them genuinely differ: ``llm`` has
    ``MissingApiKey``, ``tts`` has ``TTSError``, ``asr`` has ``ASRError``, and
    each names its own provider in the sentence. What they must *not* differ on
    is the rule, and they did — ``llm._request_one`` learned it and
    ``tts.speak`` and ``asr.listen`` kept the older unconditional form, so an
    empty ``api_key_env`` meant "no key needed" for text and "you forgot your
    key" for audio. One config field, two meanings, chosen by which subsystem
    happened to read it.

    Returning rather than raising is what makes the third caller possible:
    ``chat`` asks this to decide whether to *offer* Ctrl+N at all, which is a
    question about availability, not a failure.

    There is deliberately no ``provider`` argument. Pulling the message in here
    would mean passing the provider name too, and the two facts come from
    different places — a provider that does not match its key variable is how
    you get "set the NVIDIA_API_KEY environment variable with your openai key".
    """
    if not env_name:
        return ""
    return os.environ.get(env_name) or None


@dataclass(frozen=True)
class Leg:
    """One endpoint a request can go to: where, who, and under what name.

    ``brain`` had exactly one of these and read its three fields directly, so
    ``fallback_model`` was only *a different model id sent to the same endpoint
    on the same account* — while the annotated config promised, twice, that a
    fallback should live on a different provider. The documentation described a
    feature the code could not perform.

    A value rather than three ``fallback_x or x`` expressions at each use site,
    and that is the point. The only other inherit-able pair in this package —
    ``asr_base_url`` / ``asr_api_key_env`` — is resolved independently at five
    sites, and ``cli``'s own docstring warns what that costs: *"Re-deriving them
    here from the raw fields would let the report disagree with the code, which
    is worse than no report."* This change does not add a sixth, seventh and
    eighth. It resolves once.
    """

    provider: str
    base_url: str
    api_key_env: str


def primary_leg(brain: BrainConfig) -> Leg:
    """Where a role's own model is sent."""
    return Leg(
        provider=brain.provider,
        base_url=brain.base_url,
        api_key_env=brain.api_key_env,
    )


def fallback_leg(brain: BrainConfig) -> Leg:
    """Where ``fallback_model`` is sent. The one place ``or`` appears."""
    return Leg(
        provider=brain.fallback_provider or brain.provider,
        base_url=brain.fallback_base_url or brain.base_url,
        api_key_env=brain.fallback_api_key_env or brain.api_key_env,
    )


def agent_fallback(brain: BrainConfig) -> str:
    """Which model the agent falls back to. The one place this ``or`` appears.

    The same discipline ``fallback_leg`` states and for the same reason: an
    ``agent_fallback_model or fallback_model`` expression at each use site is how
    two call sites start disagreeing about what empty means. There are two here
    already — ``llm.complete_with_tools`` and ``cli``'s report — and the comment
    at ``llm._explain``'s handler records that "the two paths disagreed" is this
    codebase's recurring defect.

    Note it is **only the model id**. The agent's fallback goes to the same
    ``fallback_leg`` as everything else's, because a second *endpoint* for one
    role would be a third credential to keep and nothing measured asks for it.
    """
    return (brain.agent_fallback_model or brain.fallback_model or "").strip()


def same_account(one: Leg, other: Leg) -> bool:
    """Would a cap on ``one`` also be a cap on ``other``?

    Asked by ``llm._request`` for two separate decisions that reduce to this
    single question: whether a daily or per-minute cap should skip the fallback,
    and whether a fallback whose model id equals the primary's is worth trying.

    **Not the provider names.** ``provider`` is a label for prose and for
    ``mj config``; two configs can name one provider at two endpoints. The
    operational identity is the endpoint and the credential.

    **One shared secret outranks two URLs.** Writing
    ``fallback_api_key_env: MY_OPENROUTER_KEY`` beside
    ``api_key_env: OPENROUTER_API_KEY`` is an ordinary thing to do, and an
    identical secret at two hosts means one issuer — a proxy, not a second
    account. Name equality is the fallback, so a keyless pair and an unset pair
    still compare by configuration rather than by two ``None``s matching;
    ``resolve_api_key`` returns ``None`` for named-but-unset, which is falsy, so
    two unset variables cannot collide here.

    Wrong in only one direction, and cheaply. Calling two names for one account
    "different" spends a single request to learn what the primary already knew —
    the bounded cost ``llm._ACCOUNT_WIDE_MARKERS`` already licenses for itself.
    Calling two accounts "the same" would skip a model that works, and exact
    equality of endpoint and variable cannot do that, because one process reads
    one variable at one URL.

    What no predicate can catch: two *different* keys minted from one account.
    Free-tier caps are per account, not per key, so that configuration spends
    one wasted request per role. Said here rather than hidden, because detecting
    it would mean asking the provider who owns a key.
    """
    one_key = resolve_api_key(one.api_key_env)
    other_key = resolve_api_key(other.api_key_env)
    if one_key and one_key == other_key:
        return True
    return (one.base_url, one.api_key_env) == (other.base_url, other.api_key_env)


# ---------------------------------------------------------------------------
# Changing one value, without losing the file around it
# ---------------------------------------------------------------------------
#
# Every setting here was editable only by opening the YAML in an editor, and the
# cost of that showed up concretely: the agent's model was changed in `DEFAULTS`
# and the change never reached a user whose `config.yml` pinned it — so they ran
# a model that was weeks from being withdrawn, and the only clue was a number in
# `mj config` that nobody had reason to read.


def settable() -> dict[str, Any]:
    """Every dotted key that can be set, mapped to its default.

    Derived from ``DEFAULTS`` rather than listed, for the reason this package
    keeps rediscovering: a second list is a second thing to forget. Scalars
    only — a list or a nested block cannot be replaced one line at a time, and
    pretending otherwise would corrupt the file it was asked to edit.
    """
    found: dict[str, Any] = {}

    def walk(prefix: str, node: dict) -> None:
        for key, value in node.items():
            dotted = f"{prefix}{key}"
            if isinstance(value, dict):
                walk(f"{dotted}.", value)
            elif isinstance(value, (str, int, float, bool)) or value is None:
                found[dotted] = value

    walk("", DEFAULTS)
    return found


def _coerce_like(default: Any, raw: str) -> Any:
    """``raw`` as the same kind of thing as ``default``.

    A bool is the one that needs saying: ``bool("false")`` is ``True``, so a
    naive cast would turn "off" into "on" — and the setting most likely to be
    typed by hand here is a bool.
    """
    text = raw.strip()
    if isinstance(default, bool):
        if text.lower() in ("true", "yes", "on", "1"):
            return True
        if text.lower() in ("false", "no", "off", "0"):
            return False
        raise NoSuchSetting(f"{raw!r} is not a true/false value")
    if isinstance(default, int) and not isinstance(default, bool):
        try:
            return int(text)
        except ValueError:
            raise NoSuchSetting(f"{raw!r} is not a whole number") from None
    if isinstance(default, float):
        try:
            return float(text)
        except ValueError:
            raise NoSuchSetting(f"{raw!r} is not a number") from None
    return text


def _as_yaml_line(key: str, value: Any) -> str:
    """``key: value`` as YAML, quoted by the YAML library rather than by hand.

    This wrote strings bare, and bare is not a format — it is the absence of
    one. Measured, with a config holding two other settings:

    - ``*ref`` became an undefined alias and the file **stopped parsing**. Every
      other setting then silently reverted to its default, because
      ``load_data`` swallows a ``YAMLError`` and merges over ``DEFAULTS`` — so
      the models, the key variable names and the voice configuration all quietly
      stopped being read, and ``--set`` was what did it.
    - ``vendor/m # free`` was truncated at the comment.
    - ``yes`` and ``null`` were retyped to a bool and a None.
    - ``[a, b]`` became a list.
    - ``a\\nbrain:\\n  chat_model: evil/model`` **succeeded**: it injected a
      whole second ``brain:`` block that parsed, and the injected value won.
      That is a config-injection primitive, not merely corruption.

    Asking ``yaml.safe_dump`` is the fix rather than escaping a list of
    metacharacters, which would mean getting that list exactly right forever.
    """
    if value is None:
        value = ""
    dumped = yaml.safe_dump(
        {key: value}, default_flow_style=False, allow_unicode=True, width=10**6
    )
    return dumped.strip()


def _single_line(rendered: str, dotted: str, raw: str) -> str:
    """``rendered``, or a refusal if it is not one line.

    A value containing a newline dumps to a YAML block scalar, which cannot be
    spliced in as one line — and splicing it anyway is how arbitrary YAML gets
    into the file. Refused here, at the point where it is known, rather than
    left for the round-trip check to catch after the damage is on disk.
    """
    if "\n" in rendered.strip():
        raise NoSuchSetting(
            f"{raw!r} cannot be written to {dotted}: a config value has to fit "
            "on one line"
        )
    return rendered


def names_setting(path: Path | str, dotted: str) -> bool:
    """Does the *file* name this setting, whatever value it holds?

    A different question from "what is in force", which ``build`` answers by
    merging over ``DEFAULTS`` — and the difference is load-bearing in one
    direction nobody expected. ``_keep_fallback_together`` treats the presence
    of ``fallback_base_url`` as the opt-in to a second provider, so *writing the
    default value* is the whole of the change: before, the fallback inherited
    the primary's endpoint; after, it goes to NVIDIA.

    ``--set`` compared the built value either side of the write, found the
    default on both sides, and said "was already 'nvidia' — nothing
    changed" — on the write that moved every role onto another provider.
    Measured on 2026-10-27 by doing it and then not believing the output.

    Absent is not the same as empty: ``api_key_env: ""`` is a deliberate "this
    endpoint needs no key", which ``resolve_api_key`` already distinguishes from
    an unset variable. So this asks whether the key is *there*, never what it
    says.
    """
    target = Path(path)
    if not target.is_file():
        return False
    try:
        parsed = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return False
    if not isinstance(parsed, dict) or "." not in dotted:
        return False
    section, _, key = dotted.rpartition(".")
    node: Any = parsed
    for part in section.split("."):
        if not isinstance(node, dict):
            return False
        node = node.get(part)
    return isinstance(node, dict) and key in node


def set_in_file(path: Path | str, dotted: str, raw: str) -> tuple[Any, Any]:
    """Change one setting in a config file. Returns ``(before, after)``.

    **Line-based, not a parse-and-dump.** ``yaml.safe_dump`` would round-trip
    the data and throw away every comment in the file — and in this file the
    comments *are* the documentation: what each model role optimises for, why
    the reasoning default is what it is, the measurements behind it. A command
    that silently deleted all of that in exchange for setting one value would
    be a bad trade even when it worked.

    So the matching line is replaced in place and everything else is left byte
    for byte, the way ``firstrun._write_env`` appends to ``.env`` without
    touching what is already there.

    Raises:
        NoSuchSetting: the key is not a scalar in ``DEFAULTS``, or the value
            cannot be read as the right kind of thing. Refused rather than
            written, because ``build`` ignores unknown keys — so a typo would
            look like it had worked and change nothing.
    """
    known = settable()
    if dotted not in known:
        raise NoSuchSetting(f"no setting called {dotted!r}")
    if "." not in dotted:
        raise NoSuchSetting(f"{dotted!r} is not inside a section")

    section, _, key = dotted.rpartition(".")
    value = _coerce_like(known[dotted], raw)

    target = Path(path)
    existed = target.is_file()
    original = target.read_text(encoding="utf-8") if existed else ""
    before = getattr(_section_of(build(load_data(original)), section), key, None)

    rendered = _single_line(
        f"{_indent_for(section)}{_as_yaml_line(key, value)}", dotted, raw
    )
    updated = _replace_line(original.splitlines(), section, key, rendered)

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(updated) + "\n", encoding="utf-8")

    # ── THE ROUND TRIP ───────────────────────────────────────────────────────
    # The file is read back and the value compared to the one asked for. This
    # function already re-read in order to *report* `after`; it simply never
    # checked it, and that gap was the whole bug: a bare scalar could rewrite
    # the file into something that parsed as a different thing, or into
    # something that did not parse at all.
    #
    # Verification rather than a blocklist, for the reason
    # `_refuse_sensitive_argument` settled on the same discipline: a list of
    # metacharacters is a list you have to keep correct forever, while "did the
    # file come back saying what I asked" is one question that covers every
    # case including the ones nobody has thought of yet.
    #
# Parsed *strictly*. `load_data` swallows a YAMLError and merges over DEFAULTS,
    # so a broken file would look like "the value reverted" rather than "the file
    # is broken" — the same answer, but the wrong sentence.
    #
    # Compared at the **YAML** layer, not against the built `Config`. That
    # distinction was found by this check firing on a correct write:
    # `scaffold.root` goes through `expanduser` in `build`, and `Path` normalises
    # the separators, so `/tmp/projects` legitimately comes back as
    # `\tmp\projects`. "Did the file store what I asked" is a question about the
    # file; what `build` then makes of it is a separate and intended layer.
    try:
        reread = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
        if not isinstance(reread, dict):
            raise yaml.YAMLError("the file is no longer a mapping")
        stored = _raw_at(reread, section, key)
        intact = stored == value
        after = getattr(
            _section_of(build(_deep_merge(DEFAULTS, reread)), section), key, None
        )
    except yaml.YAMLError:
        after, intact = None, False

    if not intact:
        # Put it back. A command for making one small change must not be the
        # reason a config stops working.
        if existed:
            target.write_text(original, encoding="utf-8")
        else:
            target.unlink(missing_ok=True)
        raise NoSuchSetting(
            f"{raw!r} cannot be stored in {dotted} — the file was left unchanged"
        )

    return before, after


def load_data(raw: str) -> dict[str, Any]:
    """A config file's text as the merged dict ``build`` wants. Never raises."""
    try:
        loaded = yaml.safe_load(raw) or {}
    except yaml.YAMLError:
        loaded = {}
    return _deep_merge(DEFAULTS, loaded if isinstance(loaded, dict) else {})


def _raw_at(data: dict, section: str, key: str) -> Any:
    """The value a parsed config file holds at ``section.key``, before ``build``.

    What the round-trip check compares against. Looking at the built ``Config``
    instead conflates two questions — "did the file store what I asked" and
    "what does ``build`` make of it" — and the second has intended answers that
    differ from the first, such as ``expanduser`` on ``scaffold.root``.
    """
    node: Any = data
    for part in (*section.split("."), key):
        if not isinstance(node, dict):
            return None
        node = node.get(part)
    return node


def _section_of(config: "Config", section: str) -> Any:
    """The dataclass a dotted section names, e.g. ``sources.github``."""
    node: Any = config
    for part in section.split("."):
        node = getattr(node, part, None)
    return node


def _indent_for(section: str) -> str:
    """Two spaces per level of nesting, matching the example file."""
    return "  " * len(section.split("."))


def _block_end(lines: list[str], start: int, limit: int, indent: str) -> int:
    """Where a block opened at ``indent`` stops.

    At the first line that is neither blank nor indented deeper than its own
    header. Comments count as part of the block when they are indented with it,
    which is how this file is written — a comment at column zero genuinely does
    end a top-level section.
    """
    for n in range(start, limit):
        line = lines[n]
        if not line.strip():
            continue
        if not line.startswith(indent + "  "):
            return n
    return limit


def _replace_line(
    lines: list[str], section: str, key: str, rendered: str
) -> list[str]:
    """``lines`` with ``key`` under ``section`` set to ``rendered``.

    ``section`` can be nested — ``sources.github`` — and that is where the
    first version of this was wrong twice. It looked only at the first
    component, so ``sources.github.enabled`` wrote ``enabled`` directly under
    ``sources:``; and searching the whole of ``sources:`` for a bare ``enabled:``
    would have matched **gmail's** when asked for github's. Both are silent: the
    file stays valid YAML and means something else.

    So each component is walked in turn, narrowing the span to that block, and a
    missing component is created with everything below it.

    A commented-out ``# agent_reasoning: false`` never matches. That is
    documentation, and overwriting it would lose the note *and* leave the real
    setting unset.
    """
    parts = section.split(".")
    start, end = 0, len(lines)

    for depth, part in enumerate(parts):
        indent = "  " * depth
        header = f"{indent}{part}:"
        found = next(
            (n for n in range(start, end) if lines[n].rstrip() == header), None
        )
        if found is None:
            # This level and every level below it have to be written. Inserted
            # at the end of the enclosing block, so it lands below whatever
            # comment explains that block rather than splitting it.
            at = end
            while at > start and not lines[at - 1].strip():
                at -= 1
            block = [f"{'  ' * d}{p}:" for d, p in enumerate(parts[depth:], depth)]
            block.append(rendered)
            spacer = [""] if depth == 0 and at > 0 and lines[at - 1].strip() else []
            return lines[:at] + spacer + block + lines[at:]
        start = found + 1
        end = _block_end(lines, start, end, indent)

    pattern = re.compile(rf"^{_indent_for(section)}{re.escape(key)}\s*:")
    for n in range(start, end):
        if pattern.match(lines[n]):
            return lines[:n] + [rendered] + lines[n + 1 :]

    at = end
    while at > start and not lines[at - 1].strip():
        at -= 1
    return lines[:at] + [rendered] + lines[at:]


def _deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``over`` onto ``base``, leaving both untouched."""
    merged = dict(base)
    for key, value in over.items():
        existing = merged.get(key)
        if isinstance(existing, dict) and isinstance(value, dict):
            merged[key] = _deep_merge(existing, value)
        else:
            merged[key] = value
    return merged


def load(path: str | None) -> Config:
    """Load configuration.

    - ``path=None`` → read the default location if present, else pure defaults.
    - ``path`` given → the file must exist; its values merge over the defaults.

    Raises:
        ConfigFileNotFound: an explicitly-named config file is absent.
    """
    if path is None:
        candidate = default_config_path()
        if not candidate.is_file():
            return build(DEFAULTS)
        resolved = candidate
    else:
        resolved = Path(path)
        if not resolved.is_file():
            raise ConfigFileNotFound(str(resolved))

    with open(resolved, encoding="utf-8") as fh:
        file_data = yaml.safe_load(fh) or {}
    if not isinstance(file_data, dict):
        file_data = {}

    return build(_deep_merge(DEFAULTS, _keep_fallback_together(file_data)))


#: The keys that mean "I have chosen where my requests go".
#:
#: Naming any of them is choosing a provider, and the fallback's endpoint is part
#: of that choice rather than something to be defaulted around it.
_ENDPOINT_CHOICES = (
    "provider",
    "base_url",
    "api_key_env",
    "fallback_model",
    # ── AND NOT `agent_fallback_model`, WHICH WAS HERE BRIEFLY ──────────────
    # The symmetry with `fallback_model` is appealing and the argument for it
    # does not survive reading why `fallback_model` is here. That one is a
    # *backward-compatibility* claim about a key configs already named when
    # `brain` had one endpoint: the default moving to NVIDIA would have broken
    # files written before there was a second provider.
    #
    # `agent_fallback_model` is new. No file predates it, so there is no
    # arrangement to protect — and membership actively hurt. Naming only
    # `agent_fallback_model`, which is exactly what somebody does after reading
    # `mj config --pick agent-fallback`, took this branch, moved the fallback
    # leg to the primary, and left the NVIDIA id they had just chosen pointed at
    # OpenRouter. The feature's own happy path produced the failure the branch
    # above exists to prevent.
)


def _keep_fallback_together(file_data: dict) -> dict:
    """A config that chose its provider keeps that choice for the fallback too.

    ── WHY THIS EXISTS ──────────────────────────────────────────────────────
    The model id and the endpoint are **one decision**, and merging them from
    two places silently took them apart. Found by running it: this machine's
    config was written by ``mj config --init``, which pins every value, so it
    carries ``fallback_model: nvidia/nemotron-3-ultra-550b-a55b:free`` — an
    *OpenRouter* id. The three endpoint keys are new, so nothing pinned them and
    they came from ``DEFAULTS``, which now say NVIDIA. The result was an
    OpenRouter-spelled id posted to NVIDIA's own endpoint::

        fallback nvidia/nemotron-3-ultra-550b-a55b:free also failed
        (HTTP 404: 404 page not found)

    The `:free` suffix is OpenRouter's listing convention, not part of the
    model's name — so that fallback could never succeed. Every user with an
    existing config would have got a permanently broken fallback, which is worse
    than the shared-endpoint one they had.

    So: if the file names a fallback model and says nothing about where to send
    it, it means the endpoint that was in force when it was written — the
    primary's. Opting in is adding the ``fallback_base_url`` line, which
    ``mj config --set`` and the annotated example both do.

    This is the ``--init`` pinning problem the project already knows about,
    arriving from a new direction: a default that moves cannot reach a config
    that froze its neighbour.

    ── AND THE SAME RULE PROTECTS A LOCAL SETUP ─────────────────────────────
    The rule generalises past ``fallback_model``, because the pinning case is
    only the sharpest instance of it. Any of ``provider``, ``base_url`` and
    ``api_key_env`` is equally a statement about where requests go — and the
    one that matters most is the keyless local setup the example invites::

        brain:
          provider: ollama
          base_url: http://localhost:11434/v1
          api_key_env: ""                  # no key; Ollama wants no auth

    Three lines whose whole point is that nothing leaves the machine. Defaulting
    *that* config's fallback to a cloud provider would be a privacy surprise
    arriving through a key the user never set, and "it is inert without a key"
    is not good enough when the config is a promise about where data goes.

    So the cross-provider default applies only to a config that has not chosen a
    provider at all — a fresh install, or a file that leaves ``brain``'s endpoint
    alone. Everyone else inherits their own choice, and opts in by adding the
    ``fallback_base_url`` line.
    """
    brain = file_data.get("brain")
    if not isinstance(brain, dict):
        return file_data
    if not any(key in brain for key in _ENDPOINT_CHOICES):
        return file_data
    # An explicit fallback endpoint is the opt-in, and it wins over all of this.
    if any(
        key in brain
        for key in ("fallback_base_url", "fallback_provider", "fallback_api_key_env")
    ):
        return file_data
    # Copied rather than mutated: `load` reads a file the caller may hold.
    merged = dict(file_data)
    merged["brain"] = {
        **brain,
        "fallback_provider": "",
        "fallback_base_url": "",
        "fallback_api_key_env": "",
        # And the agent's fallback *model*, which is this branch's own scenario
        # with the providers swapped.
        #
        # This branch has just taken the fallback leg back to the primary, and
        # `DEFAULTS["agent_fallback_model"]` is an id chosen for the NVIDIA leg
        # it took away — so leaving the default in place would have the agent,
        # and only the agent, post `nvidia/nemotron-3.5-super-vl-120b-a12b` to
        # openrouter.ai forever. Measured on the shape `mj config --init`
        # writes, and a strict regression: before there was a second fallback
        # field the agent fell back to `fallback_model`, which keeps its
        # OpenRouter `:free` spelling and works on that leg.
        #
        # `brain.get` rather than `""`, so a file that names the key keeps what
        # it named. Blanking only the default is what lets `agent_fallback` fall
        # through to `fallback_model` — the id the config was actually written
        # with, on the endpoint it was written for.
        #
        # It also repairs something sharper in the keyless-local shape, where
        # `fallback_model: ""` means *disabled*: a defaulted
        # `agent_fallback_model` was resurrecting a fallback the user had
        # switched off, and pointing it at localhost.
        "agent_fallback_model": brain.get("agent_fallback_model", ""),
    }
    return merged


def _build_mcp(raw: dict) -> MCPConfig:
    """Build an ``MCPConfig`` from the ``mcp:`` section of a config file.

    Unknown keys are ignored; missing keys fall back to empty / sensible
    defaults so an ``mcp:`` block with only ``servers:`` still loads.
    """
    servers_raw = raw.get("servers") or []
    servers = []
    for s in servers_raw:
        if not isinstance(s, dict):
            continue
        cmd_raw = s.get("command") or []
        servers.append(
            MCPServerConfig(
                name=str(s.get("name", "")),
                transport=str(s.get("transport", "stdio")),
                command=tuple(str(c) for c in cmd_raw),
                url=str(s.get("url", "")),
                api_key_env=str(s.get("api_key_env", "")),
            )
        )
    auto_approve_raw = raw.get("auto_approve") or []
    auto_approve = tuple(str(x) for x in auto_approve_raw if isinstance(x, str))
    return MCPConfig(servers=tuple(servers), auto_approve=auto_approve)


def build(data: dict[str, Any]) -> Config:
    """Build a Config from a fully-merged dict.

    Unknown keys are ignored rather than fatal — a stale key left over from an
    older version should not brick the app on upgrade. Scalars are coerced, so a
    YAML quoting accident ('8000') doesn't produce a str where an int is
    compared.
    """
    # `or {}` rather than a .get default: a hand-edited config with a bare
    # `brain:` and nothing indented under it parses to {"brain": None}, and a
    # default only applies when the key is *absent*. Without this, a plausible
    # edit gives the user an AttributeError traceback instead of a config.
    brain = data.get("brain") or {}
    voice = data.get("voice") or {}
    sources = data.get("sources") or {}
    github = sources.get("github") or {}
    gmail = sources.get("gmail") or {}
    sessions = sources.get("sessions") or {}
    router = data.get("router") or {}
    memory = data.get("memory") or {}
    scaffold = data.get("scaffold") or {}

    d_brain = DEFAULTS["brain"]
    d_voice = DEFAULTS["voice"]
    d_github = DEFAULTS["sources"]["github"]
    d_gmail = DEFAULTS["sources"]["gmail"]
    d_sessions = DEFAULTS["sources"]["sessions"]
    d_router = DEFAULTS["router"]
    d_memory = DEFAULTS["memory"]
    d_scaffold = DEFAULTS["scaffold"]

    return Config(
        brain=BrainConfig(
            provider=str(brain.get("provider", d_brain["provider"])),
            base_url=str(brain.get("base_url", d_brain["base_url"])).rstrip("/"),
            api_key_env=str(brain.get("api_key_env", d_brain["api_key_env"])),
            fuser_model=str(brain.get("fuser_model", d_brain["fuser_model"])),
            reducer_model=str(brain.get("reducer_model", d_brain["reducer_model"])),
            worker_model=str(brain.get("worker_model", d_brain["worker_model"])),
            chat_model=str(brain.get("chat_model", d_brain["chat_model"])),
            agent_model=str(brain.get("agent_model", d_brain["agent_model"])),
            fallback_model=str(brain.get("fallback_model", d_brain["fallback_model"])),
            agent_fallback_model=str(
                brain.get("agent_fallback_model", d_brain["agent_fallback_model"])
            ),
            fallback_provider=str(
                brain.get("fallback_provider", d_brain["fallback_provider"])
            ),
            # rstrip("/") like base_url and asr_base_url: a trailing slash would
            # make the joined path "…/v1//chat/completions".
            fallback_base_url=str(
                brain.get("fallback_base_url", d_brain["fallback_base_url"])
            ).rstrip("/"),
            fallback_api_key_env=str(
                brain.get("fallback_api_key_env", d_brain["fallback_api_key_env"])
            ),
            chat_compact_threshold_tokens=int(
                brain.get(
                    "chat_compact_threshold_tokens",
                    d_brain["chat_compact_threshold_tokens"],
                )
            ),
            agent_compact_threshold_tokens=int(
                brain.get(
                    "agent_compact_threshold_tokens",
                    d_brain["agent_compact_threshold_tokens"],
                )
            ),
            agent_reasoning=bool(
                brain.get("agent_reasoning", d_brain["agent_reasoning"])
            ),
            agent_shell=str(brain.get("agent_shell", d_brain["agent_shell"])),
            agent_command_timeout=int(
                brain.get("agent_command_timeout", d_brain["agent_command_timeout"])
            ),
            agent_max_steps=int(
                brain.get("agent_max_steps", d_brain["agent_max_steps"])
            ),
            agent_read_root=str(brain.get("agent_read_root", d_brain["agent_read_root"])),
            timeout=float(brain.get("timeout", d_brain["timeout"])),
            temperature=float(brain.get("temperature", d_brain["temperature"])),
        ),
        voice=VoiceConfig(
            enabled=bool(voice.get("enabled", d_voice["enabled"])),
            provider=str(voice.get("provider", d_voice["provider"])),
            voice_id=str(voice.get("voice_id", d_voice["voice_id"])),
            model=str(voice.get("model", d_voice["model"])),
            api_key_env=str(voice.get("api_key_env", d_voice["api_key_env"])),
            timeout=float(voice.get("timeout", d_voice["timeout"])),
            repeat_after_minutes=int(
                voice.get("repeat_after_minutes", d_voice["repeat_after_minutes"])
            ),
            function_id=str(voice.get("function_id", d_voice["function_id"])),
            language=str(voice.get("language", d_voice["language"])),
            sample_rate=int(voice.get("sample_rate", d_voice["sample_rate"])),
            asr_function_id=str(voice.get("asr_function_id", d_voice["asr_function_id"])),
            asr_provider=str(voice.get("asr_provider", d_voice["asr_provider"])),
            # rstrip("/") like brain.base_url: a trailing slash would make the
            # joined path "…/v1//audio/transcriptions".
            asr_base_url=str(
                voice.get("asr_base_url", d_voice["asr_base_url"])
            ).rstrip("/"),
            asr_api_key_env=str(
                voice.get("asr_api_key_env", d_voice["asr_api_key_env"])
            ),
            asr_model=str(voice.get("asr_model", d_voice["asr_model"])),
            asr_language=str(voice.get("asr_language", d_voice["asr_language"])),
            asr_sample_rate=int(voice.get("asr_sample_rate", d_voice["asr_sample_rate"])),
            listen_max_seconds=float(voice.get("listen_max_seconds", d_voice["listen_max_seconds"])),
            listen_key=str(voice.get("listen_key", d_voice["listen_key"])),
            trailing_silence_ms=int(
                voice.get("trailing_silence_ms", d_voice["trailing_silence_ms"])
            ),
            silence_rms=int(voice.get("silence_rms", d_voice["silence_rms"])),
        ),
        sources=SourcesConfig(
            github=GitHubConfig(
                enabled=bool(github.get("enabled", d_github["enabled"])),
                token_env=str(github.get("token_env", d_github["token_env"])),
                api_base=str(github.get("api_base", d_github["api_base"])).rstrip("/"),
                timeout=float(github.get("timeout", d_github["timeout"])),
                activity_days=int(
                    github.get("activity_days", d_github["activity_days"])
                ),
                activity_per_page=int(
                    github.get("activity_per_page", d_github["activity_per_page"])
                ),
                activity_max_pages=int(
                    github.get("activity_max_pages", d_github["activity_max_pages"])
                ),
            ),
            gmail=GmailConfig(
                enabled=bool(gmail.get("enabled", d_gmail["enabled"])),
                address_env=str(gmail.get("address_env", d_gmail["address_env"])),
                password_env=str(gmail.get("password_env", d_gmail["password_env"])),
                query=str(gmail.get("query", d_gmail["query"])),
                max_messages=int(gmail.get("max_messages", d_gmail["max_messages"])),
                timeout=float(gmail.get("timeout", d_gmail["timeout"])),
                connect_timeout=float(
                    gmail.get("connect_timeout", d_gmail["connect_timeout"])
                ),
            ),
            sessions=SessionsConfig(
                enabled=bool(sessions.get("enabled", d_sessions["enabled"])),
                stale_after_hours=int(
                    sessions.get("stale_after_hours", d_sessions["stale_after_hours"])
                ),
                active_timeout_minutes=int(
                    sessions.get(
                        "active_timeout_minutes", d_sessions["active_timeout_minutes"]
                    )
                ),
            ),
        ),
        router=RouterConfig(
            size_threshold_tokens=int(
                router.get("size_threshold_tokens", d_router["size_threshold_tokens"])
            ),
        ),
        memory=MemoryConfig(
            enabled=bool(memory.get("enabled", d_memory["enabled"])),
            max_bodies_loaded=int(
                memory.get("max_bodies_loaded", d_memory["max_bodies_loaded"])
            ),
        ),
        scaffold=ScaffoldConfig(
            # Expanded here so no caller ever has to remember to. A config
            # holding a literal "~/projects" would create a folder called "~".
            root=str(
                Path(str(scaffold.get("root", d_scaffold["root"]))).expanduser()
            ),
        ),
        mcp=_build_mcp(data.get("mcp") or {}),
    )
