"""Speech to text — the other half of the voice loop.

``tts.py`` turns text into speech; this turns speech into text. Together with
``chat.send`` in the middle they make a conversation you can have out loud:

    you speak → asr.listen() → chat.send() → tts.speak() → it answers

Deliberately shaped like ``tts.py``, because the same three things matter and
were already solved there:

- **An adapter per wire protocol**, returning plain text, with a dict at the
  bottom. Two of them: Riva's gRPC, and OpenAI's ``/v1/audio/transcriptions``,
  which Groq and the self-hosted whisper servers speak too — so changing vendor
  is a ``base_url`` in config, not a code path here.
- **Check the hardware before spending an API call.** ``tts._check_playback``
  fails free on a machine with no speaker; this fails free on one with no
  microphone, rather than after recording and uploading.
- **Riva speaks gRPC**, which is why ``nvidia-riva-client`` is an optional
  extra. The ``Auth`` block here is identical to the TTS one bar the function
  id — same endpoint, same key, different NVCF function.

── ON RECORDING ─────────────────────────────────────────────────────────────
Capture stops when the caller says so, or — with no caller watching — after a
pause. ``record`` takes a ``should_stop`` predicate for the first and falls back
to the second without one.

This used to argue the other way, and the argument is worth keeping because the
*reason* it was wrong is not the reason it looked wrong. It said a
press-to-start, press-to-stop design "needs the terminal in raw mode for the
whole recording, which fights with the REPL that called us". The premise was
true and the conclusion was backwards: the REPL is *already* in raw mode and
already owns the keyboard, so the way to read a stop key is to let it do that
and hand us a predicate. Nothing here learns about keyboards.

What was actually wrong was "listening for a pause is closer to how speaking
feels". It is not. A pause is how speaking feels — people stop mid-clause to
think, and no threshold distinguishes that from finishing, because at the moment
the decision is made nothing has been transcribed yet. The old default was
900ms, then 1,800ms, and both cut people off; raising it further only widens the
guess and adds dead air to every utterance. The fix was to stop guessing.

There is always a hard cap as well, plus ``IDLE_STOP_MS`` for push-to-talk,
where no amount of quiet ends a recording. A recorder that never stops is worse
than one that stops too early — which is the one sentence here that survived.
─────────────────────────────────────────────────────────────────────────────
"""
from __future__ import annotations

import io
import wave

from majordomo import install_hint

import os

from majordomo import config as config_mod
from majordomo.config import VoiceConfig


class ASRError(Exception):
    """Capture or transcription failed. Always best-effort — never fatal.

    The caller falls back to typing, which is why this never propagates past
    the REPL: losing a spoken message should cost you the message, not the
    conversation.
    """


class MicrophoneUnavailable(ASRError):
    """No input device, or the capture library is not installed."""


#: Frames per read. 30ms at 16kHz — short enough that silence is noticed
#: promptly, long enough that RMS over the window is meaningful.
CHUNK_MS = 30

#: Fallback threshold when calibration cannot run. A guess, and the reason
#: calibration exists — a fixed number is a claim about a microphone's gain that
#: nobody measured. On one Realtek array mic the room floor sits near 35 while
#: normal speech can sit below 500, so this cut every sentence off mid-word.
SILENCE_RMS = 500

#: How far above the measured noise floor a chunk must be to count as speech.
#: Low enough that a soft filler still registers, high enough that room tone
#: does not hold the recorder open forever.
NOISE_MULTIPLIER = 4.0

#: The threshold never goes below this. Measured: one quiet room's ambient runs
#: 18–87 with a median of 37, so a threshold much under 100 makes an empty room
#: read as continuous speech and the recorder never stops.
MIN_SILENCE_RMS = 100

#: How long to listen to the room before recording. Long enough not to land in
#: one unusually quiet moment and derive a threshold from it.
CALIBRATE_MS = 500

#: Stop after this much continuous quiet once speech has been heard.
#:
#: This was 900ms, which is fine for dictation and wrong for speech. People
#: pause mid-sentence to think — around fillers, between clauses — and 900ms of
#: quiet is a normal part of a sentence, not the end of one. Cutting someone off
#: mid-thought is a worse failure than waiting a beat too long, so the default
#: is generous and ``voice.trailing_silence_ms`` tunes it.
TRAILING_SILENCE_MS = 1_800

#: Give up waiting if nothing is ever said.
LEADING_SILENCE_MS = 6_000

#: The backstop for push-to-talk, where quiet no longer ends a recording.
#:
#: Thirty seconds, which is the point: ``TRAILING_SILENCE_MS`` above is tuned
#: for "has he finished a sentence", and getting that wrong is the bug
#: push-to-talk exists to remove. This one answers "has he left the desk", where
#: being wrong by a few seconds costs nothing. A separate number rather than a
#: multiple of the other, because they are not the same question and tuning one
#: must not move the other.
IDLE_STOP_MS = 30_000


def _rms(block: bytes) -> float:
    """Root-mean-square level of a 16-bit mono buffer.

    Replaces ``audioop.rms``. ``audioop`` was removed from the standard library
    in Python 3.13 and ``requires-python`` permits that install, so a module-level
    import of it was a future ``ModuleNotFoundError` that would have killed the
    chat REPL rather than degrading to typing. One arithmetic loop is a smaller
    thing to own than a dependency that no longer exists.
    """
    if not block:
        return 0.0
    samples = memoryview(block).cast("h")
    total = 0
    for sample in samples:
        total += sample * sample
    return (total / len(samples)) ** 0.5


def _calibrate(stream, chunk: int, rate: int) -> float:
    """Learn this room's noise floor, and derive a threshold from it.

    A fixed threshold assumes a microphone gain. Get that wrong and there is no
    partial failure: either every chunk of your speech reads as silence and the
    recording stops mid-sentence, or the room never reads as silence and it runs
    to the hard cap. Both were observed with a single hard-coded 500.

    Uses the median rather than the mean, so one door slam does not set the
    threshold for the whole recording. Not the lower quartile, which was tried
    first: it sits *below* typical room tone, and a threshold under the room's
    own noise means nothing ever reads as silence and recording runs to the
    hard cap every time.
    """
    samples: list[float] = []
    for _ in range(max(1, int(CALIBRATE_MS / CHUNK_MS))):
        try:
            block, _overflowed = stream.read(chunk)
        except Exception:
            break
        samples.append(_rms(bytes(block)))

    if not samples:
        return float(SILENCE_RMS)

    samples.sort()
    floor = samples[len(samples) // 2]
    return max(float(MIN_SILENCE_RMS), floor * NOISE_MULTIPLIER)


def _open_stream(cfg: VoiceConfig):
    """Open the capture stream, and say what to do when it will not.

    Shared by ``record`` and ``measure``. That sharing is not tidiness: ``mj
    mic`` exists to report the numbers ``record`` actually uses, so if the two
    opened the microphone differently — a different rate, a different chunk
    size — the diagnosis would describe a stream nobody records with.

    Returns ``(stream, chunk_frames)``.
    """
    try:
        sounddevice = _import_sounddevice()
    except ImportError as exc:
        raise MicrophoneUnavailable(
            f"voice input needs an extra package — run: {install_hint('voice')}"
        ) from exc

    rate = cfg.asr_sample_rate
    chunk = int(rate * CHUNK_MS / 1000)
    try:
        stream = sounddevice.RawInputStream(
            samplerate=rate, blocksize=chunk, dtype="int16", channels=1
        )
    except Exception as exc:
        raise MicrophoneUnavailable(f"could not open the microphone: {exc}") from exc
    return stream, chunk


def measure(cfg: VoiceConfig, seconds: float = 10.0, write=print) -> dict:
    """Record without transcribing and report the levels. For tuning.

    Voice failing is almost always one number being wrong for one microphone,
    and that is invisible from the outside: the recording simply stops early,
    or never stops. This makes the number visible.
    """
    stream, chunk = _open_stream(cfg)
    rate = cfg.asr_sample_rate
    levels: list[float] = []
    with stream:
        threshold = float(cfg.silence_rms) if cfg.silence_rms else _calibrate(
            stream, chunk, rate
        )
        write(f"Noise floor measured. Speech must exceed {threshold:.0f}.")
        write(f"Talk normally for {seconds:.0f}s — pauses and fillers included.")
        for _ in range(int(seconds * 1000 / CHUNK_MS)):
            try:
                block, _overflowed = stream.read(chunk)
            except Exception as exc:
                raise ASRError(f"recording failed: {exc}") from exc
            levels.append(_rms(bytes(block)))

    if not levels:
        raise ASRError("captured nothing")

    ordered = sorted(levels)

    def at(fraction: float) -> float:
        return ordered[min(len(ordered) - 1, int(len(ordered) * fraction))]

    longest = run = 0
    for value in levels:
        run = run + 1 if value < threshold else 0
        longest = max(longest, run)

    return {
        "threshold": threshold,
        "min": ordered[0],
        "p10": at(0.10),
        "p50": at(0.50),
        "p90": at(0.90),
        "max": ordered[-1],
        "quiet_fraction": sum(1 for v in levels if v < threshold) / len(levels),
        "longest_quiet_ms": longest * CHUNK_MS,
        "stops_at_ms": cfg.trailing_silence_ms or TRAILING_SILENCE_MS,
    }


def _import_sounddevice():
    """Import the capture library. Kept thin so tests can patch it."""
    import sounddevice

    return sounddevice


def check_microphone() -> None:
    """Fail before recording or spending an API call. Mirrors _check_playback.

    Raises:
        MicrophoneUnavailable: no capture library, or no input device.
    """
    try:
        sounddevice = _import_sounddevice()
    except ImportError as exc:
        raise MicrophoneUnavailable(
            f"voice input needs an extra package — run: {install_hint('voice')}"
        ) from exc

    try:
        devices = sounddevice.query_devices()
        if not any(d.get("max_input_channels", 0) > 0 for d in devices):
            raise MicrophoneUnavailable("no microphone found on this machine")
    except MicrophoneUnavailable:
        raise
    except Exception as exc:
        raise MicrophoneUnavailable(f"could not query audio devices: {exc}") from exc


def record(cfg: VoiceConfig, on_start=None, should_stop=None) -> tuple[bytes, int]:
    """Capture a spoken message. Returns (pcm_bytes, sample_rate).

    ``on_start`` is called once the stream is actually open, so the caller can
    print "listening…" at the moment it becomes true rather than a moment
    before — the gap is small but it is the difference between a prompt you
    trust and one you learn to ignore.

    ── TWO WAYS TO STOP, AND WHY BOTH EXIST ─────────────────────────────────
    ``should_stop`` is a predicate polled once per block. Given one, this is
    push-to-talk: the caller decides when you have finished and the
    trailing-silence rule is **off**. Without one, nothing changes — the
    recording ends after ``trailing_silence_ms`` of quiet, which is what
    ``mj mic`` reports on and what every other caller expects.

    The trailing rule is the only thing the predicate replaces. Leading silence
    still gives up (otherwise a caller that never stops waits out the whole
    cap), ``heard_speech`` still gates the upload, the hard cap still applies,
    and calibration still runs — so the threshold ``mj mic`` prints is the one
    this path used, which is the entire reason ``measure`` exists.

    Args:
        should_stop: polled **before** each read, so stopping consumes no audio
            and a test can assert the block count exactly. It may raise, and
            anything it raises travels out through ``with stream:`` — which
            closes the device — untouched by the ``except`` below, because that
            one wraps only ``stream.read``. A caller uses that for "cancel".
    """
    rate = cfg.asr_sample_rate
    trailing_ms = cfg.trailing_silence_ms or TRAILING_SILENCE_MS
    trailing_needed = max(1, trailing_ms // CHUNK_MS)
    leading_allowed = LEADING_SILENCE_MS // CHUNK_MS
    # The backstop for push-to-talk, where no amount of quiet ends the
    # recording. Thirty seconds cannot be a thinking pause — which is the whole
    # complaint `should_stop` answers — so it cannot reintroduce the cut-off,
    # and it stops "pressed the key and walked away" from uploading minutes of
    # room tone. Deliberately not `trailing_silence_ms`: that number is tuned
    # for "has he finished a sentence" and this one is "has he left".
    idle_allowed = IDLE_STOP_MS // CHUNK_MS
    max_chunks = int(cfg.listen_max_seconds * 1000 / CHUNK_MS)

    frames: list[bytes] = []
    quiet_run = 0
    heard_speech = False
    stopped_by_caller = False

    stream, chunk = _open_stream(cfg)

    with stream:
        # Before "listening…" appears, so the room is sampled while nobody is
        # deliberately talking. An explicit setting skips it entirely — if you
        # have measured your own microphone, that beats anything derived here.
        quiet_below = float(cfg.silence_rms) if cfg.silence_rms else _calibrate(
            stream, chunk, rate
        )

        if on_start is not None:
            on_start()
        for _ in range(max_chunks):
            # Before the read, not after: stopping then costs no audio, and a
            # test driving a stream that raises past its last block can assert
            # the exact chunk count.
            if should_stop is not None and should_stop():
                stopped_by_caller = True
                break

            try:
                block, _overflowed = stream.read(chunk)
            except Exception as exc:
                raise ASRError(f"recording failed: {exc}") from exc

            data = bytes(block)
            frames.append(data)

            if _rms(data) >= quiet_below:
                heard_speech = True
                quiet_run = 0
                continue

            quiet_run += 1
            if heard_speech and quiet_run >= trailing_needed:
                # The rule `should_stop` exists to replace. A pause is not an
                # ending when somebody is going to tell us the ending.
                if should_stop is None:
                    break
                if quiet_run >= idle_allowed:
                    break
            if not heard_speech and quiet_run >= leading_allowed:
                break

    if not heard_speech:
        if stopped_by_caller:
            # You pressed start and then stop. `heard nothing above a level of
            # 147` is true and useless here: there is no threshold to tune,
            # nothing was said, and naming a number invites you to change the
            # one setting that is not the problem.
            raise ASRError("stopped before you said anything")
        # Naming the threshold turns "it didn't work" into something you can act
        # on: if this number is far above your speaking level, voice.silence_rms
        # is the setting to change.
        raise ASRError(f"heard nothing above a level of {quiet_below:.0f}")

    return b"".join(frames), rate


# ---------------------------------------------------------------------------
# Provider adapters — each takes PCM and returns text
# ---------------------------------------------------------------------------


def _transcribe_nvidia(pcm: bytes, rate: int, api_key: str, cfg: VoiceConfig) -> str:
    """NVIDIA Riva ASR over NVCF gRPC. Same auth shape as the TTS adapter."""
    # Before the import, matching `tts._synth_nvidia`, whose comment gives the
    # reason: a misconfiguration should be named, not discovered after a package
    # load and a round trip. The endpoint below is a string literal, so an empty
    # key here is never "this endpoint wants none".
    #
    # Placed *after* the import at first, which made the order platform-
    # dependent — on a machine without the `nvidia` extra the import error won,
    # so the two adapters disagreed about which problem to report. Caught by the
    # Linux run, not by the Windows one.
    if not api_key:
        raise ASRError(
            config_mod.KEYLESS_UNSUPPORTED.format(
                provider="NVIDIA Riva", setting="voice.api_key_env"
            )
        )

    try:
        import riva.client
        from riva.client.proto.riva_audio_pb2 import AudioEncoding
    except ImportError as exc:
        raise ASRError(
            f"NVIDIA Riva ASR not installed — run: {install_hint('nvidia')}"
        ) from exc
    if not cfg.asr_function_id:
        raise ASRError(
            "NVIDIA Riva ASR needs voice.asr_function_id set to an NVCF function "
            "id — find it on the model's page at build.nvidia.com. It is a "
            "different function from the TTS one."
        )

    try:
        auth = riva.client.Auth(
            uri="grpc.nvcf.nvidia.com:443",
            use_ssl=True,
            metadata_args=[
                ["function-id", cfg.asr_function_id],
                ["authorization", f"Bearer {api_key}"],
            ],
        )
        service = riva.client.ASRService(auth)
        config = riva.client.RecognitionConfig(
            encoding=AudioEncoding.LINEAR_PCM,
            sample_rate_hertz=rate,
            language_code=cfg.asr_language,
            max_alternatives=1,
            enable_automatic_punctuation=True,
        )
        response = service.offline_recognize(pcm, config)
    except ASRError:
        raise
    except Exception as exc:
        raise ASRError(str(exc)) from exc

    for result in getattr(response, "results", []):
        alternatives = getattr(result, "alternatives", [])
        if alternatives:
            text = (alternatives[0].transcript or "").strip()
            if text:
                return text

    raise ASRError("nothing recognised in the recording")


#: How long to wait for one transcription upload, in seconds.
#:
#: Not ``cfg.timeout``, which is 90s and was chosen for *chunked* Riva
#: synthesis — one number answering two different questions. This one is about
#: a single multipart POST of at most ``listen_max_seconds`` of audio, so it is
#: derived from that: the recording, plus headroom for the upload and the model.
UPLOAD_HEADROOM = 30.0


def _wav(pcm: bytes, rate: int) -> bytes:
    """Wrap raw PCM in a WAV container, in memory.

    ``record`` returns headerless little-endian 16-bit mono PCM, which is what
    Riva's gRPC call wants and what no HTTP transcription endpoint will accept —
    they take a file, and a file has a header.

    The three parameters are the ones ``tts`` already writes
    (``setnchannels(1)``, ``setsampwidth(2)``, ``setframerate(rate)``) and they
    are a property of what ``_open_stream`` captures, not of either direction.
    Stated twice, they could drift; so ``tts`` imports this rather than keeping
    its own copy.

    In memory rather than ``tts``'s temporary file, and that is not a change of
    mind: ``tts`` needs a *path* because ``_play`` hands one to the OS. An
    upload needs bytes. ``Wave_write.close`` only closes the underlying object
    when ``wave`` opened it itself, so ``getvalue()`` after the ``with`` is
    sound.
    """
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)  # 16-bit PCM
        out.setframerate(rate)
        out.writeframes(pcm)
    return buffer.getvalue()


def _iso_639_1(language: str) -> str:
    """``en-US`` as ``en``: the OpenAI shape wants ISO-639-1, Riva wants BCP-47.

    One config field, two vocabularies. ``voice.asr_language`` is documented and
    defaulted as BCP-47 because that is what Riva's ``language_code`` takes, and
    the same string was posted verbatim to ``/v1/audio/transcriptions``, which
    rejects it — so the Groq setup the README advertises returned a 400 on every
    keypress.

    A rendering, not a round trip: the stored value stays BCP-47 and only this
    request sees the short form.
    """
    return (language or "").split("-")[0].strip()


def _transcribe_openai(pcm: bytes, rate: int, api_key: str, cfg: VoiceConfig) -> str:
    """Transcribe over HTTP, against OpenAI's ``/v1/audio/transcriptions`` shape.

    Registered as ``openai`` — the name of the *wire protocol*, not of a vendor
    and not of a model. That is the whole point of having it: Groq speaks this
    shape, so does OpenAI, and so do the self-hosted whisper servers, which is
    why swapping between them is a URL rather than a code path. An adapter per
    vendor does not scale; an adapter per protocol is two.

    Deliberately *not* also registered as ``whisper``. The ``nvidia``/``riva``
    pair aliases two names for one vendor's engine; pairing a protocol name with
    a model name would teach that this is Whisper-specific, which is wrong the
    first time somebody points it at a model that is not Whisper. ``ADAPTERS``
    is also the menu printed by ``listen``'s unknown-provider error, and four
    names for two engines is a worse menu than two.
    """
    # Lazy, like every other import in this module. `httpx` is a core dependency
    # rather than an extra, so a module-level import would work — but `asr` is
    # uniformly lazy about sounddevice and riva, and a reader should not have to
    # wonder why one is different. It also keeps `import majordomo.asr` cheap.
    import httpx

    if not cfg.asr_base_url:
        raise ASRError(
            "set voice.asr_base_url to an OpenAI-compatible endpoint, "
            "e.g. https://api.groq.com/openai/v1"
        )
    # Guarded rather than sent empty, for the reason `voice_id` and
    # `asr_function_id` are: the alternative is a vendor's 400 body quoted at
    # the user instead of a sentence naming the config key they have to set.
    if not cfg.asr_model:
        raise ASRError(
            "set voice.asr_model to a transcription model, "
            "e.g. whisper-large-v3"
        )

    headers = {}
    if api_key:
        # Only when there is one, matching `llm`: a server that rejects
        # `Bearer ` with nothing after it is worse than one that never saw the
        # header, and an empty credential is worse than no credential.
        headers["Authorization"] = f"Bearer {api_key}"

    request_data = {"model": cfg.asr_model}
    language = _iso_639_1(cfg.asr_language)
    if language:
        request_data["language"] = language

    try:
        response = httpx.post(
            f"{cfg.asr_base_url}/audio/transcriptions",
            headers=headers,
            files={"file": ("speech.wav", _wav(pcm, rate), "audio/wav")},
            # The language key is omitted when blank rather than sent empty:
            # `asr_language: ""` is the natural spelling of "detect it", and
            # `language=""` is rejected.
            data=request_data,
            timeout=cfg.listen_max_seconds + UPLOAD_HEADROOM,
        )
        if not response.is_success:
            raise ASRError(
                f"transcription HTTP {response.status_code}: "
                f"{response.text[:200]}"
            )
        text = (response.json().get("text") or "").strip()
    except ASRError:
        raise
    except httpx.HTTPError as exc:
        raise ASRError(f"transcription request failed: {exc}") from exc
    except ValueError as exc:
        # A 200 whose body is not JSON. Reachable: point `asr_base_url` at a web
        # server by mistake and it answers 200 with HTML.
        raise ASRError(f"transcription returned no JSON: {exc}") from exc

    if not text:
        raise ASRError("nothing recognised in the recording")
    return text


#: Keyed by **wire protocol**, not by vendor. `nvidia` and `riva` are two names
#: for one engine; `openai` is the HTTP shape that Groq, OpenAI and the
#: self-hosted whisper servers all speak, so pointing at a different one of
#: those is a URL in config rather than an entry here.
#:
#: This used to say "adding Whisper later is one function and one entry here",
#: in two places (the module docstring said it too). It was not quite true: the
#: key was read and required *before* dispatch, so a keyless local server was
#: rejected by a check that did not apply to it. One function, one entry, and
#: one rule about keys that lives in `config.resolve_api_key`.
ADAPTERS = {
    "nvidia": _transcribe_nvidia,
    "riva": _transcribe_nvidia,
    "openai": _transcribe_openai,
}


def needs_function_id(provider: str) -> bool:
    """Does this speech provider need a hand-filled NVCF function id?

    One question, one home. `cli._print_voice` gated its hint on a literal
    ``("nvidia", "riva")`` — a second copy of the aliasing ``ADAPTERS`` owns —
    and `firstrun._question_voice` gated on nothing at all, so a user pointed at
    Groq was told by one of them to go and find an NVIDIA function id.

    Asked of the adapter rather than of the name, so a third alias for the same
    engine needs no edit here.
    """
    return ADAPTERS.get((provider or "").strip().lower()) is _transcribe_nvidia


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def listen(
    cfg: VoiceConfig, on_start=None, should_stop=None, on_transcribe=None
) -> str:
    """Record one utterance and return what was said.

    Args:
        should_stop: handed straight to ``record``. Given one, recording is
            push-to-talk and no amount of quiet ends it; see ``record``. Passed
            through rather than interpreted, because which blocks to keep is
            ``record``'s business and which provider to ask is this function's.
        on_transcribe: called once recording has finished and before the upload,
            so a caller can say so. This is the only function that knows that
            boundary exists.

    Raises:
        ASRError: no microphone, nothing said, or transcription failed. The
            caller falls back to typing.
    """
    provider = (cfg.asr_provider or cfg.provider).lower()
    adapter = ADAPTERS.get(provider)
    if adapter is None:
        raise ASRError(
            f"unknown speech provider '{provider}' — use one of: "
            f"{', '.join(sorted(ADAPTERS))}"
        )

    # Before anything is recorded or uploaded.
    check_microphone()

    # Which variable holds the speech-to-text key. One name, resolved once, so
    # the check and the error message cannot disagree about it.
    # `asr_api_key_env` first, falling back to the shared one — the same
    # two-level shape as `asr_provider or provider` above, so speech in can have
    # its own vendor *and* its own key without a second config section.
    #
    # Empty therefore means "inherit", not "keyless". Keyless is spelled by
    # blanking `api_key_env`, which is the rule `brain` documents, and it
    # resolves through to here.
    key_env = cfg.asr_api_key_env or cfg.api_key_env

    # The same rule `llm` and `tts` use, from the one place that states it.
    # Named-but-unset is an error; an empty name means this endpoint wants no
    # key, which is what makes a local whisper server reachable.
    #
    # `key_env` rather than `cfg.api_key_env` in the message: with
    # `asr_api_key_env` set, the variable that was actually consulted is not the
    # shared one, and naming the wrong variable is worse than naming none.
    api_key = config_mod.resolve_api_key(key_env)
    if api_key is None:
        raise ASRError(
            f"Set the {key_env} environment variable with your "
            f"{provider} speech-to-text key."
        )

    pcm, rate = record(cfg, on_start=on_start, should_stop=should_stop)
    # Between the two, because this is the only place that knows where the
    # boundary is. Both adapters are whole-buffer, so there is a second or two
    # here in which the microphone is closed, nothing is on screen, and the
    # obvious move is to press the stop key again.
    if on_transcribe is not None:
        on_transcribe()
    return adapter(pcm, rate, api_key, cfg)
