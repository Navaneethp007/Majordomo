"""Tests for speech input and the chat trigger key. No microphone, no network."""
from __future__ import annotations

import io
import re
import struct
from unittest import mock

import pytest

from majordomo import asr, chat, keys, tts
from majordomo import config as config_module

CFG = config_module.build(config_module.DEFAULTS)
VOICE = CFG.voice


def tone(chunks: int, amplitude: int, samples: int = 480) -> list[bytes]:
    """`chunks` blocks of 16-bit mono at a fixed level."""
    block = struct.pack(f"<{samples}h", *([amplitude] * samples))
    return [block] * chunks


#: Blocks consumed learning the noise floor before recording begins. Tests that
#: drive `record` must supply room tone first, as the room does in life.
CALIBRATION = asr.CALIBRATE_MS // asr.CHUNK_MS


def room(chunks: int = CALIBRATION) -> list[bytes]:
    """Quiet room tone, for calibration to measure."""
    return tone(chunks, 20)


def fake_stream(blocks):
    """A sounddevice RawInputStream that yields canned audio then silence."""
    supply = list(blocks)

    stream = mock.MagicMock()
    stream.__enter__.return_value = stream
    stream.__exit__.return_value = False

    def read(_n):
        return (supply.pop(0) if supply else tone(1, 0)[0]), False

    stream.read.side_effect = read
    module = mock.MagicMock()
    module.RawInputStream.return_value = stream
    return module


# ---------------------------------------------------------------------------
# Failing before spending anything
# ---------------------------------------------------------------------------


def test_a_missing_capture_library_names_the_extra():
    with mock.patch.object(asr, "_import_sounddevice", side_effect=ImportError):
        with pytest.raises(asr.MicrophoneUnavailable, match=r"\[voice\]"):
            asr.check_microphone()


def test_no_input_device_is_reported_as_such():
    module = mock.MagicMock()
    module.query_devices.return_value = [{"max_input_channels": 0}]
    with mock.patch.object(asr, "_import_sounddevice", return_value=module):
        with pytest.raises(asr.MicrophoneUnavailable, match="no microphone"):
            asr.check_microphone()


def test_a_present_microphone_passes():
    module = mock.MagicMock()
    module.query_devices.return_value = [{"max_input_channels": 2}]
    with mock.patch.object(asr, "_import_sounddevice", return_value=module):
        asr.check_microphone()


def test_listen_checks_hardware_before_the_api_key(monkeypatch):
    """Mirrors tts._check_playback: fail free rather than after uploading."""
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    with mock.patch.object(asr, "_import_sounddevice", side_effect=ImportError):
        with pytest.raises(asr.MicrophoneUnavailable):
            asr.listen(VOICE)


def test_a_missing_key_is_reported_before_recording(monkeypatch):
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    with mock.patch.object(asr, "check_microphone"), mock.patch.object(
        asr, "record"
    ) as record:
        with pytest.raises(asr.ASRError, match="NVIDIA_API_KEY"):
            asr.listen(VOICE)
    assert not record.called


def test_an_unknown_provider_is_named(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "k")
    cfg = config_module.build(
        config_module._deep_merge(
            config_module.DEFAULTS, {"voice": {"asr_provider": "nonsense"}}
        )
    ).voice
    with pytest.raises(asr.ASRError, match="unknown speech provider"):
        asr.listen(cfg)


# ---------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------


def test_recording_stops_after_you_stop_talking():
    speech = tone(10, 8000)          # loud
    module = fake_stream(room() + speech)   # then silence forever

    with mock.patch.object(asr, "_import_sounddevice", return_value=module):
        pcm, rate = asr.record(VOICE)

    assert rate == VOICE.asr_sample_rate
    # speech plus roughly the trailing-silence window, nowhere near the cap
    expected_max = (10 + asr.TRAILING_SILENCE_MS // asr.CHUNK_MS + 2) * 960
    assert 0 < len(pcm) <= expected_max


def test_silence_throughout_gives_up_rather_than_recording_forever():
    module = fake_stream([])         # nothing but silence
    with mock.patch.object(asr, "_import_sounddevice", return_value=module):
        with pytest.raises(asr.ASRError, match="heard nothing"):
            asr.record(VOICE)


def test_a_noisy_room_still_hits_the_hard_cap():
    """Silence detection can be defeated; a recorder that never stops is worse
    than one that stops early."""
    cfg = config_module.build(
        config_module._deep_merge(
            config_module.DEFAULTS, {"voice": {"listen_max_seconds": 0.3}}
        )
    ).voice
    module = fake_stream(room() + tone(1000, 8000))    # never quiet

    with mock.patch.object(asr, "_import_sounddevice", return_value=module):
        pcm, _ = asr.record(cfg)

    assert len(pcm) <= int(0.3 * 1000 / asr.CHUNK_MS) * 960


def test_on_start_fires_once_the_stream_is_open():
    """The prompt should appear when listening becomes true, not before."""
    called = []
    module = fake_stream(room() + tone(6, 8000))
    with mock.patch.object(asr, "_import_sounddevice", return_value=module):
        asr.record(VOICE, on_start=lambda: called.append(True))
    assert called == [True]


def test_an_unopenable_microphone_is_reported():
    module = mock.MagicMock()
    module.RawInputStream.side_effect = OSError("device in use")
    with mock.patch.object(asr, "_import_sounddevice", return_value=module):
        with pytest.raises(asr.MicrophoneUnavailable, match="device in use"):
            asr.record(VOICE)


# ---------------------------------------------------------------------------
# Transcription
# ---------------------------------------------------------------------------


def test_a_missing_asr_function_id_says_it_is_a_different_one():
    """The TTS function id will not work here, and the error should say so.

    Riva is faked rather than required. `_transcribe_nvidia` checks the import
    before the function id — correctly, since there is no point validating
    configuration for a library that is absent — so without the stub this test
    passed only on a machine where the `nvidia` extra happened to be installed,
    and reported the import error instead of the thing it is about. It passed
    locally for exactly that reason and would have failed on any clean runner,
    Windows included.
    """
    riva = mock.MagicMock()
    with mock.patch.dict(
        "sys.modules",
        {
            "riva": riva,
            "riva.client": riva.client,
            "riva.client.proto": mock.MagicMock(),
            "riva.client.proto.riva_audio_pb2": mock.MagicMock(),
        },
    ):
        with pytest.raises(asr.ASRError, match="different function"):
            asr._transcribe_nvidia(b"\x00\x00", 16000, "key", VOICE)


# ---------------------------------------------------------------------------
# The line editor
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _clean_history():
    keys.reset_history()
    yield
    keys.reset_history()


def _raw(script, burst=False):
    """Patch msvcrt to hand back these characters in order.

    ``kbhit`` matters as much as ``getwch`` now that `read_line` asks it whether
    a newline arrived as part of a paste. The whole module is a ``MagicMock``,
    so without the line below ``kbhit()`` returns a *truthy Mock* — and every
    scripted ``\r`` in this file would read as the middle of a paste. A correct
    implementation and a broken one would then fail identically, with
    ``IndexError: pop from empty list``.

    ── WHY THE FLAG IS PER CHARACTER ────────────────────────────────────────
    It used to be one predicate over the whole supply, which is the same answer
    for every key in a script. That could express a human (never queued) or a
    paste (always queued) and *nothing in between* — so dictation, where the
    stop key is already buffered and the Enter after it is not, could not be
    scripted at all. Modelling what ``kbhit`` actually answers — "is the next
    character already in the console buffer?" — covers all three.

    Both previous behaviours are reproduced exactly, which is what makes this
    safe to change under an existing suite: with ``burst=False`` every pair is
    ``(c, False)`` and ``kbhit`` is always False; with ``burst=True`` it is True
    while anything remains and False once the supply empties.

    Args:
        script: characters in order. An item may be a bare ``str`` — taking
            ``burst`` as its flag — or a ``(char, already_queued)`` pair, which
            is how a dictation script says "this key was waiting, that one was
            not".
        burst: the default flag for bare characters. True scripts a paste.
    """
    supply = [(c, burst) if isinstance(c, str) else tuple(c) for c in script]
    module = mock.MagicMock()
    module.getwch.side_effect = lambda: supply.pop(0)[0]
    module.kbhit.side_effect = lambda: bool(supply) and supply[0][1]
    return mock.patch.dict("sys.modules", {"msvcrt": module})


TRIGGER = "\x0e"
ENTER = "\r"
BS = "\b"
UP = "\xe0H"
DOWN = "\xe0P"
LEFT = "\xe0K"
RIGHT = "\xe0M"
HOME = "\xe0G"
END = "\xe0O"
DELETE = "\xe0S"


def typed(chars, trigger=TRIGGER):
    """Run read_line over a scripted key sequence."""
    with mock.patch.object(keys, "raw_reads_available", return_value=True), _raw(chars):
        return keys.read_line("> ", trigger)


def pasted(chars, trigger=TRIGGER):
    """Run read_line over a paste rather than a person typing."""
    with mock.patch.object(keys, "raw_reads_available", return_value=True), \
         _raw(chars, burst=True):
        return keys.read_line("> ", trigger)


def test_a_pipe_falls_back_to_plain_input():
    """Scripted input has no use for a hotkey or history."""
    with mock.patch.object(keys, "raw_reads_available", return_value=False):
        with mock.patch("builtins.input", return_value="typed"):
            assert keys.read_line("> ", TRIGGER) == "typed"


def test_ordinary_typing_returns_the_line():
    assert typed("hello" + ENTER) == "hello"


def test_the_trigger_key_returns_the_sentinel():
    """With no dictation offered. This is the contract a caller without speech
    configured still gets, and it is why `dictate` is a parameter rather than a
    rewrite of the trigger branch."""
    assert typed(TRIGGER) is keys.TRIGGERED


# ---------------------------------------------------------------------------
# Dictating into the line
#
# The transcript lands at the cursor and you send it yourself, so the stop key
# and Enter do the same thing and a second Enter is what submits. These drive
# `read_line` with a scripted keyboard and a fake dictation; the recording side
# is tested separately, against `record`.
# ---------------------------------------------------------------------------


def dictating(script, spoken="add tests for the parser", trigger=TRIGGER, now=False):
    """Run `read_line` over a scripted dictation. Returns (line, statuses).

    Script items follow `_raw`: mark the stop key ``(TRIGGER, True)`` so the
    first `should_stop` poll finds it already buffered, and leave the final
    Enter ``(ENTER, False)`` so it submits rather than reading as a paste.
    """
    statuses: list[str] = []

    def dictate(d):
        statuses.extend(["polled"] if d.should_stop() else [])
        d.status("[listening...]")
        return spoken

    with mock.patch.object(keys, "raw_reads_available", return_value=True), _raw(script):
        line = keys.read_line(
            PROMPT, trigger, dictate=dictate, dictate_now=now
        )
    return line, statuses


def test_dictation_lands_on_the_line_rather_than_sending_it():
    line, _ = dictating([(TRIGGER, True), (ENTER, False)])
    assert line == "add tests for the parser"


def test_enter_stops_the_recording_and_a_second_enter_sends():
    """Both endings do the same thing, which is why the stop key never has to be
    told apart from Enter."""
    line, _ = dictating([(TRIGGER, True), (ENTER, True), (ENTER, False)])
    assert line == "add tests for the parser"


def test_dictated_text_lands_at_the_cursor_not_at_the_end():
    line, _ = dictating(
        [*"xy", *LEFT, (TRIGGER, True), (ENTER, False)], spoken="word"
    )
    assert line == "x word y"


def test_dictated_text_is_spaced_from_what_you_typed():
    """Otherwise Ctrl+N after `hello` gives `helloworld`."""
    assert dictating([*"hello", (TRIGGER, True), (ENTER, False)], spoken="world")[0] == (
        "hello world"
    )


def test_an_existing_space_is_not_doubled():
    assert dictating([*"fix ", (TRIGGER, True), (ENTER, False)], spoken="the parser")[
        0
    ] == "fix the parser"


def test_a_dictated_newline_does_not_collapse_the_line_to_a_paste_label():
    """The highest-value line in the feature.

    `on_one_line` turns a buffer containing a newline into `[pasted 2 lines, …]`
    — right for a real paste, fatal here, because the editable line this exists
    to produce would vanish behind a label. Whisper returns newlines freely and
    neither adapter promises one line.
    """
    line, _ = dictating(
        [(TRIGGER, True), (ENTER, False)], spoken="first line\nsecond line"
    )
    assert line == "first line second line"
    assert "pasted" not in line


def test_dictation_that_heard_nothing_leaves_the_line_alone():
    line, _ = dictating([*"typed", (TRIGGER, True), (ENTER, False)], spoken="")
    assert line == "typed"


def test_the_stop_key_is_consumed_rather_than_landing_in_the_line():
    line, _ = dictating([(TRIGGER, True), (ENTER, False)], spoken="hello")
    assert TRIGGER not in line and "\r" not in line


def test_an_arrow_pressed_while_recording_does_not_leak_its_scan_code():
    """A prefix and a scan code arrive as two reads.

    Consuming only the prefix leaves the scan code queued, and if the recording
    ends on that same poll the main loop reads it as a bare `H` and types it
    into the line.
    """
    line, _ = dictating(
        [(TRIGGER, True), ("\xe0", True), ("H", True), (TRIGGER, True), (ENTER, False)],
        spoken="hello",
    )
    assert line == "hello"


def test_escape_while_recording_cancels_it_and_keeps_the_line():
    def dictate(d):
        d.should_stop()  # raises _Cancelled
        raise AssertionError("should not get here")

    with mock.patch.object(keys, "raw_reads_available", return_value=True), _raw(
        [*"typed", (TRIGGER, True), ("\x1b", True), (ENTER, False)]
    ):
        line = keys.read_line(PROMPT, TRIGGER, dictate=dictate)
    assert line == "typed"


def test_ctrl_c_while_recording_abandons_the_recording_not_the_session():
    """Asymmetric with Ctrl+C at the prompt, deliberately.

    `chat.run` catches `KeyboardInterrupt` around `read_line` by *leaving the
    conversation*, so an interrupt meant as "stop listening" would have ended
    the session. It is caught here instead.
    """
    def dictate(d):
        d.should_stop()  # raises KeyboardInterrupt
        raise AssertionError("should not get here")

    with mock.patch.object(keys, "raw_reads_available", return_value=True), _raw(
        [*"typed", (TRIGGER, True), ("\x03", True), (ENTER, False)]
    ):
        line = keys.read_line(PROMPT, TRIGGER, dictate=dictate)
    assert line == "typed"


def test_voice_can_arm_the_line_before_the_first_keystroke():
    """`/voice` arrives as typed text, after its own prompt is gone, so it arms
    the next line rather than dictating into one that no longer exists."""
    line, _ = dictating([(ENTER, False)], now=True)
    assert line == "add tests for the parser"


def test_a_dictated_line_enters_history_once():
    """By the normal route: `remember` means "a line you submitted", and the
    Enter branch already stores the composed line. The old trigger path skipped
    it only because the buffer was being thrown away."""
    keys.reset_history()
    dictating([*"fix", (TRIGGER, True), (ENTER, False)], spoken="the parser")
    assert keys.history() == ["fix the parser"]


def test_a_pipe_never_dictates():
    """No raw reads means no trigger key to press, so there is nothing to offer."""
    called = []
    with mock.patch.object(keys, "raw_reads_available", return_value=False):
        with mock.patch("builtins.input", return_value="typed"):
            line = keys.read_line(PROMPT, TRIGGER, dictate=lambda d: called.append(1))
    assert line == "typed" and not called


def test_typing_while_recording_is_dropped():
    """The microphone has the floor.

    Buffering stray keystrokes and replaying them afterwards would mean a second
    queue inside `read_line` and a second thing that can fall out of step with
    the console. So they go — which is worth a test, because it is a decision
    rather than an oversight.
    """
    def dictate(d):
        d.should_stop()
        return "spoken"

    with mock.patch.object(keys, "raw_reads_available", return_value=True), _raw(
        [(TRIGGER, True), ("x", True), (TRIGGER, True), (ENTER, False)]
    ):
        line = keys.read_line(PROMPT, TRIGGER, dictate=dictate)
    assert line == "spoken", "a key pressed mid-recording reached the line"


def test_paste_detection_still_works_after_a_dictation():
    """The collision regression.

    `read_line` asks `kbhit` whether a newline arrived as part of a paste, and
    `should_stop` consumes keys through that same queue. So: dictate, stop, then
    paste a two-line block and check the first newline is still read as part of
    the paste rather than as a submit.
    """
    def dictate(d):
        d.should_stop()
        return "spoken"

    with mock.patch.object(keys, "raw_reads_available", return_value=True), _raw(
        [
            (TRIGGER, True),   # starts it
            (TRIGGER, True),   # stops it, and nothing else is consumed
            ("a", True),
            ("\r", True),      # queued, so: a paste newline, not a submit
            ("b", True),
            (ENTER, False),    # not queued, so: submit
        ]
    ):
        line = keys.read_line(PROMPT, TRIGGER, dictate=dictate)
    assert line == "spokena\nb"


def test_ctrl_c_is_re_raised_not_treated_as_a_message():
    """msvcrt hands it back as a character rather than raising, so the REPL
    would take an interrupt as input unless we re-raise it deliberately."""
    with pytest.raises(KeyboardInterrupt):
        typed("\x03")


@pytest.mark.parametrize("char", ["\x1a", "\x04"])
def test_eof_on_an_empty_line_raises_eoferror(char):
    with pytest.raises(EOFError):
        typed(char)


@pytest.mark.parametrize("char", ["\x1a", "\x04"])
def test_eof_mid_message_is_ignored(char):
    """As in a shell: only an empty line ends the session, so a stray Ctrl+D
    cannot close a conversation you were halfway through writing."""
    assert typed("hi" + char + ENTER) == "hi"


def test_enter_on_an_empty_prompt_returns_empty():
    assert typed(ENTER) == ""


# --- the bug that started this ---------------------------------------------


def test_an_arrow_key_does_not_leak_into_the_line():
    """getwch returns a prefix and leaves the scan code queued. Reading only
    the prefix echoed it and handed input() a stray 'H'."""
    assert typed(UP + "hi" + ENTER) == "hi"


def test_up_recalls_the_previous_line():
    typed("first" + ENTER)
    assert typed(UP + ENTER) == "first"


def test_up_walks_further_back_than_one_entry():
    typed("one" + ENTER)
    typed("two" + ENTER)
    assert typed(UP + UP + ENTER) == "one"


def test_down_walks_forward_again():
    typed("one" + ENTER)
    typed("two" + ENTER)
    assert typed(UP + UP + DOWN + ENTER) == "two"


def test_a_recalled_line_becomes_the_most_recent():
    """Submitting something you recalled makes it the newest entry, as a shell
    does — otherwise Up twice in a row would walk past what you just sent."""
    typed("one" + ENTER)
    typed("two" + ENTER)
    typed(UP + UP + ENTER)          # recalls and submits "one"

    assert keys.history() == ["one", "two", "one"]
    assert typed(UP + ENTER) == "one"


def test_down_from_history_restores_what_you_were_typing():
    """Browsing away from a half-written line and back must not lose it."""
    typed("old" + ENTER)
    assert typed("draft" + UP + DOWN + ENTER) == "draft"


def test_up_at_the_start_of_history_stays_put():
    typed("only" + ENTER)
    assert typed(UP + UP + UP + ENTER) == "only"


def test_history_skips_blanks_and_repeats():
    typed("same" + ENTER)
    typed(ENTER)
    typed("same" + ENTER)
    assert keys.history() == ["same"]


def test_history_is_capped():
    for n in range(keys.MAX_HISTORY + 20):
        keys.remember(f"line {n}")
    assert len(keys.history()) == keys.MAX_HISTORY
    assert keys.history()[-1] == f"line {keys.MAX_HISTORY + 19}"


# --- editing ---------------------------------------------------------------


def test_backspace_deletes_before_the_cursor():
    assert typed("hello" + BS + ENTER) == "hell"


def test_backspace_on_an_empty_line_does_nothing():
    assert typed(BS + BS + "hi" + ENTER) == "hi"


def test_left_then_typing_inserts_mid_line():
    assert typed("helo" + LEFT + "l" + ENTER) == "hello"


def test_delete_removes_at_the_cursor_where_backspace_removes_before():
    # cursor sits between 'a' and 'x': Delete takes 'x', Backspace takes 'a'
    assert typed("axb" + LEFT + LEFT + DELETE + ENTER) == "ab"
    assert typed("axb" + LEFT + LEFT + BS + ENTER) == "xb"


def test_backspace_at_the_start_of_a_line_does_nothing():
    assert typed("axb" + HOME + BS + ENTER) == "axb"


def test_delete_at_the_end_of_a_line_does_nothing():
    assert typed("axb" + END + DELETE + ENTER) == "axb"


def test_home_and_end_move_to_the_edges():
    assert typed("world" + HOME + "hello " + ENTER) == "hello world"
    assert typed("hello" + HOME + END + "!" + ENTER) == "hello!"


def test_right_does_not_run_past_the_end():
    assert typed("hi" + RIGHT + RIGHT + "!" + ENTER) == "hi!"


def test_ctrl_u_clears_the_line():
    assert typed("throw away\x15keep" + ENTER) == "keep"


def test_unhandled_control_characters_are_not_inserted():
    """A stray Ctrl+key should not put an invisible byte into a message."""
    assert typed("a\x07b" + ENTER) == "ab"


def test_an_unhandled_scan_code_is_consumed_whole():
    """F1 is prefix + ';'. Consuming both is the point; leaking either half
    is not."""
    assert typed("\xe0;ok" + ENTER) == "ok"


def test_ctrl_m_cannot_be_distinguished_from_enter():
    """Documented rather than supported: Ctrl+M *is* byte 13. Binding it would
    make Enter start recording, which is why the default is Ctrl+N."""
    assert "\r" == "\x0d"
    assert CFG.voice.listen_key != "\r"


# ---------------------------------------------------------------------------
# How the chat loop degrades
# ---------------------------------------------------------------------------


def _dictation():
    """A `keys.Dictation` that records what it was shown.

    Returns ``(dictation, shown)``. Nothing stops: these cases are about what
    happens when recording *fails*, which it does before any key is pressed.
    """
    shown: list[str] = []
    return keys.Dictation(should_stop=lambda: False, status=shown.append), shown


def test_a_missing_microphone_returns_you_to_typing():
    dictation, shown = _dictation()
    with mock.patch.object(asr, "listen", side_effect=asr.MicrophoneUnavailable("no mic")):
        assert chat._listen(CFG, dictation) == ""
    assert "no microphone" in shown[0]


def test_a_failed_transcription_returns_you_to_typing():
    dictation, shown = _dictation()
    with mock.patch.object(asr, "listen", side_effect=asr.ASRError("heard nothing")):
        assert chat._listen(CFG, dictation) == ""
    assert "could not hear you" in shown[0]


def test_a_failure_is_reported_through_status_not_as_a_printed_line():
    """A printed line would land above the row `read_line` is tracking.

    `row` is the caller's only state, so that drift is permanent and every later
    repaint goes to the wrong place — which is why `_listen` takes a `Dictation`
    rather than a `Terminal` now. Pinned because the obvious maintenance edit is
    to reach for `terminal.write` again.
    """
    dictation, shown = _dictation()
    printed = []
    with mock.patch.object(asr, "listen", side_effect=asr.ASRError("heard nothing")):
        with mock.patch.object(chat.Terminal, "write", printed.append):
            chat._listen(CFG, dictation)
    assert shown and not printed


def test_a_successful_transcription_is_returned_without_being_echoed():
    """The words are on the line in front of you now.

    Echoing them would print a duplicate *and* desync the row counter, which is
    the same fault one layer over.
    """
    dictation, shown = _dictation()
    with mock.patch.object(asr, "listen", return_value="what did I ship"):
        assert chat._listen(CFG, dictation) == "what did I ship"
    assert not any("what did I ship" in message for message in shown)


# ---------------------------------------------------------------------------
# Silence detection
# ---------------------------------------------------------------------------


import struct


def pcm(*samples):
    return struct.pack(f"<{len(samples)}h", *samples)


def test_rms_matches_the_stdlib_it_replaces():
    """audioop was removed in Python 3.13 and requires-python permits that
    install, so a module-level import of it was a ModuleNotFoundError waiting
    to kill the chat REPL. The arithmetic has to agree with what it replaced."""
    for block in (pcm(0, 0, 0), pcm(1000, -1000), pcm(32767, -32768), pcm(3, -4, 5)):
        expected = (sum(s * s for s in struct.unpack(f"<{len(block)//2}h", block))
                    / (len(block) // 2)) ** 0.5
        assert abs(asr._rms(block) - expected) < 1e-9


def test_rms_of_nothing_is_zero():
    assert asr._rms(b"") == 0.0


def test_silence_reads_below_the_threshold_and_speech_above():
    assert asr._rms(pcm(0, 1, -1)) < asr.SILENCE_RMS
    assert asr._rms(pcm(9000, -9000)) > asr.SILENCE_RMS


def test_the_default_pause_is_long_enough_for_a_thinking_pause():
    """900ms was fine for dictation and wrong for speech: people pause
    mid-sentence around fillers, and being cut off mid-thought is a worse
    failure than waiting a beat too long."""
    assert asr.TRAILING_SILENCE_MS >= 1_500


def test_the_pause_and_threshold_come_from_config():
    from majordomo import config as config_module

    tuned = config_module.build(
        {**config_module.DEFAULTS,
         "voice": {"trailing_silence_ms": 2_500, "silence_rms": 700}}
    ).voice

    assert tuned.trailing_silence_ms == 2_500
    assert tuned.silence_rms == 700


def test_zero_means_use_the_module_default():
    assert CFG.voice.trailing_silence_ms == 0
    assert CFG.voice.silence_rms == 0


def test_recording_stops_after_the_configured_pause():
    """Drives the loop directly: speech, then quiet, and the number of chunks
    captured says which threshold was used."""
    from majordomo import config as config_module

    voice = config_module.build(
        {**config_module.DEFAULTS, "voice": {"trailing_silence_ms": 300}}
    ).voice

    size = int(voice.asr_sample_rate * asr.CHUNK_MS / 1000)
    loud = pcm(*([9000] * size))
    quiet = pcm(*([20] * size))
    blocks = [quiet] * CALIBRATION + [loud] * 3 + [quiet] * 100

    module = mock.MagicMock()
    module.RawInputStream.return_value = canned_stream(blocks)

    with mock.patch.object(asr, "_import_sounddevice", return_value=module):
        audio, rate = asr.record(voice)

    # calibration is consumed, then 3 loud chunks + 10 quiet (300ms / 30ms)
    assert len(audio) == len(loud) * 3 + len(quiet) * 10
    assert rate == voice.asr_sample_rate


# ---------------------------------------------------------------------------
# Push to talk
#
# `should_stop` replaces the trailing-silence rule and nothing else. These pin
# both halves of that: the pause no longer ends a recording, and a caller that
# passes no predicate is byte-for-byte unaffected.
# ---------------------------------------------------------------------------


def stops_after(n):
    """A `should_stop` that says yes on its ``n``-th poll. Counts the calls."""
    polls = [0]

    def requested():
        polls[0] += 1
        return polls[0] > n

    requested.polls = polls
    return requested


def test_push_to_talk_ignores_a_thinking_pause():
    """The regression this whole change exists for.

    Three seconds of silence mid-utterance is a pause, not an ending. Under the
    old rule it ended the recording at 1,800ms and the second half of the
    sentence was simply lost, with nothing on screen to say so.
    """
    speech = tone(10, 8000)
    pause = tone(100, 0)  # 3s, well past TRAILING_SILENCE_MS
    module = fake_stream(room() + speech + pause + speech)

    with mock.patch.object(asr, "_import_sounddevice", return_value=module):
        pcm_out, _ = asr.record(VOICE, should_stop=stops_after(220))

    kept = len(pcm_out) // len(speech[0])
    assert kept == 220, "the pause ended the recording"


def test_silence_still_stops_a_recording_with_no_stop_key():
    """The other half. `mj mic` and every non-interactive caller rely on it."""
    speech = tone(10, 8000)
    module = fake_stream(room() + speech)

    with mock.patch.object(asr, "_import_sounddevice", return_value=module):
        pcm_out, _ = asr.record(VOICE)

    # 10 of speech, then TRAILING_SILENCE_MS of quiet, and no more.
    expected = 10 + asr.TRAILING_SILENCE_MS // asr.CHUNK_MS
    assert len(pcm_out) // len(speech[0]) == expected


def test_the_stop_key_ends_the_recording_mid_speech():
    """Stopping is not conditional on a pause — you can stop while still loud."""
    module = fake_stream(room() + tone(200, 8000))

    with mock.patch.object(asr, "_import_sounddevice", return_value=module):
        pcm_out, _ = asr.record(VOICE, should_stop=stops_after(5))

    assert len(pcm_out) // 960 == 5


def test_the_stop_key_is_polled_before_the_block_is_read():
    """So stopping consumes no audio, and the chunk count is exact.

    Polled after the read, a stop would keep one block nobody asked for, and a
    test driving a stream that runs dry would see an `IndexError` instead of a
    clean stop.
    """
    size = int(VOICE.asr_sample_rate * asr.CHUNK_MS / 1000)
    loud = pcm(*([9000] * size))
    blocks = [pcm(*([20] * size))] * CALIBRATION + [loud] * 3

    module = mock.MagicMock()
    module.RawInputStream.return_value = canned_stream(blocks)

    # Exactly three blocks exist past calibration; the stream raises after
    # them. A fourth read would be an IndexError rather than a stop.
    with mock.patch.object(asr, "_import_sounddevice", return_value=module):
        audio, _ = asr.record(VOICE, should_stop=stops_after(3))

    assert len(audio) == len(loud) * 3


def test_a_long_idle_ends_a_push_to_talk_recording():
    """Pressed start, walked away. Thirty seconds is not a thinking pause.

    Without this the only backstop is the hard cap, and the whole recording —
    minutes of room tone — gets uploaded to a provider.
    """
    module = fake_stream(room() + tone(10, 8000))

    with mock.patch.object(asr, "_import_sounddevice", return_value=module):
        pcm_out, _ = asr.record(VOICE, should_stop=lambda: False)

    kept = len(pcm_out) // 960
    idle = asr.IDLE_STOP_MS // asr.CHUNK_MS
    assert idle <= kept <= idle + 20
    assert kept < int(VOICE.listen_max_seconds * 1000 / asr.CHUNK_MS), "hit the cap"


def test_the_idle_backstop_is_reachable_before_the_hard_cap():
    """A guard that can never fire is not a guard.

    When the cap was 30s this was exactly true: both worked out to 1,000 blocks
    and the cap always won, so raising the cap is what made the backstop real.
    """
    assert asr.IDLE_STOP_MS // asr.CHUNK_MS < int(
        VOICE.listen_max_seconds * 1000 / asr.CHUNK_MS
    )


def test_leading_silence_still_gives_up_when_nothing_is_said():
    """Otherwise a caller that never stops waits out the entire cap in silence."""
    module = fake_stream(room())

    with mock.patch.object(asr, "_import_sounddevice", return_value=module):
        with pytest.raises(asr.ASRError):
            asr.record(VOICE, should_stop=lambda: False)


def test_the_hard_cap_still_ends_a_push_to_talk_recording():
    """A noisy room defeats every silence rule; the cap is what is left."""
    module = fake_stream(room() + tone(10_000, 8000))

    with mock.patch.object(asr, "_import_sounddevice", return_value=module):
        pcm_out, _ = asr.record(VOICE, should_stop=lambda: False)

    assert len(pcm_out) // 960 == int(VOICE.listen_max_seconds * 1000 / asr.CHUNK_MS)


def test_stopping_before_saying_anything_says_so():
    """Not "heard nothing above a level of 100", which is true and useless here:
    there is no threshold to tune and naming one sends you to the wrong setting.
    """
    module = fake_stream(room() + tone(50, 0))

    with mock.patch.object(asr, "_import_sounddevice", return_value=module):
        with pytest.raises(asr.ASRError, match="before you said anything"):
            asr.record(VOICE, should_stop=stops_after(1))


def test_calibration_still_runs_under_push_to_talk():
    """Deliberately not skipped to save its 500ms.

    `MIN_SILENCE_RMS` as a fixed gate is a guess about microphone gain that this
    module records being measurably wrong in the dangerous direction — and a
    branch here would mean the threshold `mj mic` prints is not the one the
    interactive path used, which is the coupling `measure` exists to maintain.
    """
    seen = []
    real = asr._calibrate

    def spy(stream, chunk, rate):
        seen.append(True)
        return real(stream, chunk, rate)

    module = fake_stream(room() + tone(10, 8000))
    with mock.patch.object(asr, "_import_sounddevice", return_value=module):
        with mock.patch.object(asr, "_calibrate", spy):
            asr.record(VOICE, should_stop=stops_after(30))

    assert seen == [True]


def test_listen_passes_the_stop_key_and_the_transcribe_hook_through():
    """`listen` chooses the provider; `record` decides which blocks to keep.

    The hook sits between them because this is the only function that knows
    recording has finished and the upload has not started.
    """
    order = []
    stop = lambda: False  # noqa: E731

    def fake_record(cfg, on_start=None, should_stop=None):
        assert should_stop is stop
        order.append("recorded")
        return b"\x00\x00", cfg.asr_sample_rate

    with mock.patch.object(asr, "record", fake_record):
        with mock.patch.dict(
            asr.ADAPTERS, {"nvidia": lambda *a: order.append("uploaded") or "hi"}
        ):
            with mock.patch.object(asr, "check_microphone"):
                with mock.patch(
                    "majordomo.config.resolve_api_key", return_value="k"
                ):
                    text = asr.listen(
                        VOICE,
                        should_stop=stop,
                        on_transcribe=lambda: order.append("said transcribing"),
                    )

    assert text == "hi"
    assert order == ["recorded", "said transcribing", "uploaded"]


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------


def canned_stream(blocks):
    """A bare stream (not a module) that yields exactly these blocks."""
    stream = mock.MagicMock()
    stream.__enter__ = lambda self: self
    stream.__exit__ = lambda self, *a: False
    stream.read.side_effect = lambda n: (blocks.pop(0), False)
    return stream


def chunk_of(level, cfg=None):
    size = int((cfg or CFG.voice).asr_sample_rate * asr.CHUNK_MS / 1000)
    return pcm(*([level] * size))


def test_the_threshold_is_derived_from_the_room():
    """A fixed threshold is a claim about a microphone's gain that nobody
    measured. Get it wrong and there is no partial failure: either every chunk
    of speech reads as silence, or the room never does."""
    quiet_room = [chunk_of(40) for _ in range(CALIBRATION + 4)]
    stream = canned_stream(quiet_room)

    threshold = asr._calibrate(stream, 480, 16000)

    assert threshold == 40 * asr.NOISE_MULTIPLIER


def test_a_silent_room_does_not_produce_a_threshold_of_nothing():
    """Otherwise the recorder listens until the hard cap."""
    stream = canned_stream([chunk_of(0) for _ in range(20)])

    assert asr._calibrate(stream, 480, 16000) >= asr.MIN_SILENCE_RMS


def test_one_loud_chunk_does_not_raise_the_floor():
    """Someone may already be talking when calibration runs, so the quietest
    moments are the better estimate."""
    blocks = ([chunk_of(40)] * (CALIBRATION - 3)) + ([chunk_of(9000)] * 3)
    assert asr._calibrate(canned_stream(blocks), 480, 16000) < 500


def test_calibration_survives_a_stream_that_fails():
    stream = mock.MagicMock()
    stream.read.side_effect = RuntimeError("device went away")

    assert asr._calibrate(stream, 480, 16000) == float(asr.SILENCE_RMS)


def test_an_explicit_setting_skips_calibration():
    """If you have measured your own microphone, that beats anything derived."""
    from majordomo import config as config_module

    voice = config_module.build(
        {**config_module.DEFAULTS, "voice": {"silence_rms": 90, "trailing_silence_ms": 300}}
    ).voice

    loud = chunk_of(400, voice)
    quiet = chunk_of(10, voice)
    stream = canned_stream([loud] * 3 + [quiet] * 100)   # no calibration: skipped
    module = mock.MagicMock()
    module.RawInputStream.return_value = stream

    with mock.patch.object(asr, "_import_sounddevice", return_value=module):
        audio, _rate = asr.record(voice)

    # 400 clears a threshold of 90, so all three loud chunks counted as speech —
    # with the old fixed 500 they would all have read as silence.
    assert len(audio) == len(loud) * 3 + len(quiet) * 10


def test_speech_quieter_than_the_old_fixed_threshold_is_still_heard():
    """The reported symptom: recording stopped after exactly the trailing pause,
    no matter what you did, because nothing ever cleared 500."""
    from majordomo import config as config_module

    voice = config_module.build(
        {**config_module.DEFAULTS, "voice": {"trailing_silence_ms": 300}}
    ).voice

    ambient = chunk_of(30, voice)
    speech = chunk_of(300, voice)          # real speech, well under the old 500
    blocks = [ambient] * CALIBRATION + [speech] * 20 + [ambient] * 100

    module = mock.MagicMock()
    module.RawInputStream.return_value = canned_stream(blocks)

    with mock.patch.object(asr, "_import_sounddevice", return_value=module):
        audio, _rate = asr.record(voice)

    # Calibration consumes the ambient preamble, then all 20 speech chunks are
    # captured plus the 300ms of quiet that ends the recording. Under the old
    # fixed 500, none of the speech registered and this recorded nothing.
    assert len(audio) == len(speech) * 20 + len(ambient) * 10


def test_measure_reports_what_you_need_to_tune_it():
    from majordomo import config as config_module

    voice = config_module.build(config_module.DEFAULTS).voice
    module = mock.MagicMock()
    module.RawInputStream.return_value = canned_stream(
        [chunk_of(30, voice)] * 10 + [chunk_of(900, voice)] * 400
    )

    with mock.patch.object(asr, "_import_sounddevice", return_value=module):
        result = asr.measure(voice, seconds=6.0, write=lambda *_: None)

    assert result["p50"] > 800
    assert result["threshold"] < 200
    assert result["quiet_fraction"] == 0
    assert result["stops_at_ms"] == asr.TRAILING_SILENCE_MS


def test_a_quiet_room_reads_as_quiet_not_as_speech():
    """Measured: one room's ambient runs 15–103 with a median near 35. A
    threshold below that makes an empty room read as continuous speech, and the
    recorder then never stops. The lower quartile did exactly that."""
    from majordomo import config as config_module

    voice = config_module.build(config_module.DEFAULTS).voice
    ambient = [chunk_of(35, voice) for _ in range(40)]

    threshold = asr._calibrate(canned_stream(ambient), 480, voice.asr_sample_rate)

    assert threshold > 103          # above that room's loudest ambient chunk


def test_the_threshold_still_sits_well_under_speech():
    from majordomo import config as config_module

    voice = config_module.build(config_module.DEFAULTS).voice
    ambient = [chunk_of(35, voice) for _ in range(40)]

    threshold = asr._calibrate(canned_stream(ambient), 480, voice.asr_sample_rate)

    assert threshold < 1_000        # ordinary speech clears this comfortably


def test_mj_mic_fails_cleanly_without_the_capture_extra():
    """It exists to diagnose voice, so it must not traceback on the machine
    most likely to need it: one without the extra installed."""
    with mock.patch.object(asr, "_import_sounddevice", side_effect=ImportError("no module")):
        with pytest.raises(asr.MicrophoneUnavailable, match=r"\[voice\]"):
            asr.measure(CFG.voice, seconds=1.0, write=lambda *_: None)


def test_record_and_measure_open_the_microphone_the_same_way():
    """`mj mic` exists to report the numbers `record` uses. If the two opened
    the stream differently — a different rate, a different chunk size — the
    diagnosis would describe a stream nobody records with."""
    seen = []

    class Spy:
        def RawInputStream(self, **kwargs):
            seen.append(kwargs)
            # Quiet room for calibration, then endless speech. This test is
            # about how the stream is opened, not about when recording stops,
            # so it must never run out of audio.
            counter = {"n": 0}

            def read(_n):
                counter["n"] += 1
                level = 20 if counter["n"] <= CALIBRATION else 8000
                return tone(1, level)[0], False

            stream = mock.MagicMock()
            stream.__enter__ = lambda self: self
            stream.__exit__ = lambda self, *a: False
            stream.read.side_effect = read
            return stream

    with mock.patch.object(asr, "_import_sounddevice", return_value=Spy()):
        asr.record(VOICE)
        asr.measure(VOICE, seconds=1.0, write=lambda *_: None)

    assert len(seen) == 2
    assert seen[0] == seen[1]


def test_the_stream_helper_reports_a_device_that_will_not_open():
    module = mock.MagicMock()
    module.RawInputStream.side_effect = OSError("device in use")

    with mock.patch.object(asr, "_import_sounddevice", return_value=module):
        with pytest.raises(asr.MicrophoneUnavailable, match="device in use"):
            asr._open_stream(VOICE)


def test_the_chunk_size_matches_the_sample_rate():
    module = mock.MagicMock()
    with mock.patch.object(asr, "_import_sounddevice", return_value=module):
        _stream, chunk = asr._open_stream(VOICE)

    assert chunk == int(VOICE.asr_sample_rate * asr.CHUNK_MS / 1000)


# ---------------------------------------------------------------------------
# Lines that wrap
# ---------------------------------------------------------------------------


class Screen:
    """A terminal small enough to wrap, that understands what `_redraw` emits.

    Asserting on the raw escape sequence would test the implementation. What
    matters is what ends up on screen, so this applies the codes and reports
    the rows — which is how the repeating-prompt bug is visible at all.
    """

    #: Cursor movement and erasure, plus SGR (`m`) — colour and reverse video,
    #: which move nothing and so are consumed and discarded. Without `m` here,
    #: a highlighted row's escape bytes land in the text and the row no longer
    #: reads as what a person would see.
    #:
    #: `?` and `h`/`l` are here for the same reason: DECSET/DECRST private
    #: modes, of which synchronized output (`\x1b[?2026h`) is the one this
    #: package emits. They move nothing either. Note what happens without
    #: them — the pattern simply fails to match, `write` falls through to
    #: `_put`, and the escape bytes are *typed onto the screen as text*. The
    #: `lines ==` assertions then fail with a diff that reads like a rendering
    #: bug rather than a gap in this emulator, which is a bad half-hour.
    ESCAPE = re.compile(r"\x1b\[\??(\d*)([ABCJmhl])")

    def __init__(self, width=24):
        self.width = width
        self.rows = [""]
        self.row = self.column = 0
        #: Every byte written, escapes included. `rows` is what a person sees;
        #: this is what went down the wire, which is the only way to assert
        #: that a repaint was *not* issued — an absent escape sequence leaves
        #: no trace on the screen, by definition.
        self.text = ""

    def _put(self, char):
        while len(self.rows) <= self.row:
            self.rows.append("")
        line = self.rows[self.row].ljust(self.column)
        self.rows[self.row] = line[: self.column] + char + line[self.column + 1 :]
        self.column += 1
        if self.column >= self.width:
            self.column = 0
            self.row += 1

    def write(self, text):
        self.text += text
        i = 0
        while i < len(text):
            match = self.ESCAPE.match(text[i:])
            if match:
                count, kind = int(match.group(1) or 0), match.group(2)
                if kind == "A":
                    self.row = max(0, self.row - count)
                elif kind == "B":
                    self.row += count
                elif kind == "C":
                    self.column += count
                elif kind == "J":
                    while len(self.rows) <= self.row:
                        self.rows.append("")
                    self.rows[self.row] = self.rows[self.row][: self.column]
                    del self.rows[self.row + 1 :]
                i += match.end()
                continue
            char = text[i]
            if char == "\r":
                self.column = 0
            elif char == "\n":
                self.row += 1
                self.column = 0
            else:
                self._put(char)
            i += 1

    def flush(self):
        pass

    @property
    def lines(self):
        return [row.rstrip() for row in self.rows]


PROMPT = "you > "


def painted(text, cursor=None, width=24, before=None):
    """Type `text` into a `width`-column terminal; return the screen."""
    screen = Screen(width)
    row = 0
    with mock.patch.object(keys, "_terminal_width", return_value=width),          mock.patch.object(keys, "_ansi_available", return_value=True):
        if before is not None:
            row = keys._redraw(PROMPT, before, len(before), row, stream=screen)
        row = keys._redraw(
            PROMPT, text, len(text) if cursor is None else cursor, row, stream=screen
        )
    return screen


def test_a_wrapped_line_does_not_repeat_itself():
    """The reported bug: past the terminal width, `\r` returns to the start of
    the *visual* row rather than the line, so every keystroke repainted the
    prompt and the first row's worth of text underneath — once per character."""
    screen = painted("tell me about the coffee")

    assert screen.lines == ["you > tell me about the", "coffee"]
    assert screen.lines.count("you > tell me about the") == 1


def test_a_line_that_shrinks_gives_its_second_row_back():
    """The old space-padding only ever cleared the tail of one row, so deleting
    back past a boundary left the rest of the text below the cursor."""
    screen = painted("tell me", before="tell me about the coffee")

    assert screen.lines == ["you > tell me"]


@pytest.mark.parametrize("cursor,row,column", [(0, 0, 6), (3, 0, 9), (24, 1, 6)])
def test_the_cursor_lands_where_it_belongs_on_a_wrapped_line(cursor, row, column):
    screen = painted("tell me about the coffee", cursor=cursor)

    assert (screen.row, screen.column) == (row, column)


def test_text_ending_exactly_at_the_margin():
    """Terminals differ on whether the cursor has wrapped yet, so the
    arithmetic has to hold either way."""
    screen = painted("x" * 18, width=24)

    assert screen.lines[0] == "you > " + "x" * 18


def test_a_line_that_fits_is_unchanged():
    screen = painted("short")
    assert screen.lines == ["you > short"]


def test_finishing_a_wrapped_line_lands_below_all_of_it():
    """A bare newline from mid-wrap leaves the tail above it and the next
    prompt written over the middle."""
    screen = Screen(24)
    with mock.patch.object(keys, "_terminal_width", return_value=24),          mock.patch.object(keys, "_ansi_available", return_value=True):
        row = keys._redraw(PROMPT, "tell me about the coffee", 3, 0, stream=screen)
        keys._finish_line(PROMPT, "tell me about the coffee", row, stream=screen)

    assert screen.row == 2          # past both rows of the line
    assert screen.column == 0


def test_the_width_is_never_zero():
    """A division by it happens on every keystroke."""
    with mock.patch.object(keys.shutil, "get_terminal_size", side_effect=OSError):
        assert keys._terminal_width() > 0


# ---------------------------------------------------------------------------
# The arrow-key picker
#
# Same machinery as the line editor, so the same test approach: drive it from
# scripted keystrokes and assert on what the Screen emulator says is visible.
# Asserting on the escape codes would test the implementation.
# ---------------------------------------------------------------------------

OPTIONS = [f"202609{i:02d}-1200   {i} turns  topic {i}" for i in range(1, 4)]


def pick(chars, options=OPTIONS, width=60):
    """Run `choose` over a scripted key sequence against a fake screen."""
    screen = Screen(width=width)
    with mock.patch.object(keys, "raw_reads_available", return_value=True), _raw(chars):
        with mock.patch.object(keys, "_ansi_available", return_value=True):
            with mock.patch.object(keys, "_terminal_width", return_value=width):
                chosen = keys.choose("Which conversation?", options, stream=screen)
    return chosen, screen


def test_enter_takes_the_first_option_by_default():
    chosen, screen = pick([ENTER])
    assert chosen == 0
    assert "Which conversation?" in screen.rows[0]


def test_down_then_enter_takes_the_second():
    chosen, _ = pick([*DOWN, ENTER])
    assert chosen == 1


def test_up_from_the_top_wraps_to_the_bottom():
    """Wrapping, because a list you cannot get to the end of in one keypress is
    a list you scroll past."""
    chosen, _ = pick([*UP, ENTER])
    assert chosen == len(OPTIONS) - 1


def test_home_and_end_jump():
    assert pick([*END, ENTER])[0] == len(OPTIONS) - 1
    assert pick([*END, *HOME, ENTER])[0] == 0


def test_the_selected_row_is_marked_as_well_as_highlighted():
    """A highlight alone is invisible in a terminal whose theme ignores reverse
    video, and in a screenshot."""
    _, screen = pick([*DOWN, ENTER])
    marked = [row for row in screen.rows if row.strip().startswith(">")]
    assert len(marked) == 1
    assert "topic 2" in marked[0]


def test_escape_cancels_without_choosing():
    chosen, _ = pick(["\x1b"])
    assert chosen is None


def test_ctrl_c_is_an_interrupt_not_a_refusal():
    """`cli.ask` was fixed to keep this distinction: "I changed my mind" is not
    the same as "I picked nothing"."""
    with pytest.raises(KeyboardInterrupt):
        pick(["\x03"])


def test_the_list_does_not_repeat_itself_as_you_move():
    """The bug the line editor had: without tracking how many rows went down,
    every keystroke repaints below the last paint instead of over it."""
    _, screen = pick([*DOWN, *DOWN, *UP, ENTER])
    prompts = [row for row in screen.rows if "Which conversation?" in row]
    assert len(prompts) == 1


def test_a_long_list_scrolls_rather_than_painting_everything():
    """A picker taller than the terminal cannot be repainted — the rows it would
    move back up to have already scrolled away."""
    many = [f"session {i}" for i in range(40)]
    _, screen = pick([*DOWN] * 15 + [ENTER], options=many)

    visible = [row for row in screen.rows if row.strip().startswith(("session", "> session"))]
    assert len(visible) <= keys.VISIBLE_OPTIONS
    assert any("16/40" in row for row in screen.rows)   # says where you are


def test_an_empty_list_chooses_nothing_without_reading_a_key():
    """No keys are scripted, so this would hang if it tried to read one."""
    assert keys.choose("Which?", [], stream=Screen()) is None


def test_without_raw_reads_it_falls_back_to_a_number():
    """A pipe has no arrow keys. Same degradation as `read_line`."""
    screen = Screen(width=60)
    with mock.patch.object(keys, "raw_reads_available", return_value=False):
        with mock.patch("builtins.input", return_value="2"):
            assert keys.choose("Which?", OPTIONS, stream=screen) == 1

    printed = "\n".join(screen.rows)
    assert "1." in printed and "2." in printed      # numbered, so a number means something


@pytest.mark.parametrize("answer", ["", "nonsense", "0", "99"])
def test_a_bad_number_cancels_rather_than_guessing(answer):
    with mock.patch.object(keys, "raw_reads_available", return_value=False):
        with mock.patch("builtins.input", return_value=answer):
            assert keys.choose("Which?", OPTIONS, stream=Screen()) is None


def test_the_picker_prints_nothing_a_windows_console_cannot_encode():
    """It writes straight to the stream, not through `cli.safe_print`, so there
    is nothing to catch a UnicodeEncodeError — and a default Windows console is
    cp1252, which has no arrow glyphs. An "up/down" hint written with ↑↓ would
    crash the picker on the one platform this is written for.
    """
    screen = Screen(width=60)
    pick([*DOWN, ENTER], options=[f"session {i}" for i in range(40)])

    _, screen = pick([ENTER], options=[f"session {i}" for i in range(40)])
    everything = "\n".join(screen.rows)
    everything.encode("cp1252")        # raises if anything is unencodable


# ---------------------------------------------------------------------------
# pick_conversation — the callers, which nothing reached
#
# `mj chat --resume` with no id crashed on its first real use: the signature
# changed and the call site did not follow. Zero tests touched either caller,
# and the reason is worth recording — the branch is guarded by
# `stdin_is_interactive()`, which is the right guard for scripts and also what
# makes it invisible to a test harness. The condition that makes it safe is the
# condition that hides it. The `stream=` seam existed precisely so a test could
# aim it somewhere; it simply had no test using it.
# ---------------------------------------------------------------------------


def saved(home, *stems):
    chats = home / "chats"
    chats.mkdir(parents=True, exist_ok=True)
    for stem in stems:
        (chats / f"{stem}.jsonl").write_text(
            '{"role": "user", "content": "hello there", "at": ""}\n', encoding="utf-8"
        )


def test_the_resume_flag_with_no_id_opens_the_picker(isolated_home, monkeypatch):
    """The crash: cmd_chat passed the chat *module* as the output stream."""
    from majordomo import cli

    saved(isolated_home, "20260921-1102", "20260926-1431")
    monkeypatch.setattr(cli, "stdin_is_interactive", lambda: True)

    chosen = {}
    monkeypatch.setattr(
        "majordomo.chat.run",
        lambda config, **kwargs: chosen.update(kwargs),
    )
    # Enter takes the first, which is the newest.
    with mock.patch.object(keys, "choose", return_value=0) as picker:
        cli.main(["chat", "--resume"])

    assert picker.called
    assert chosen["transcript"].name == "20260926-1431.jsonl"
    assert chosen["resume"] is True


def test_cancelling_the_picker_resumes_nothing(isolated_home, monkeypatch, capsys):
    from majordomo import cli

    saved(isolated_home, "20260926-1431")
    monkeypatch.setattr(cli, "stdin_is_interactive", lambda: True)
    monkeypatch.setattr("majordomo.chat.run", lambda *a, **k: pytest.fail("should not open"))

    with mock.patch.object(keys, "choose", return_value=None):
        cli.main(["chat", "--resume"])

    assert "nothing resumed" in capsys.readouterr().out


def test_a_script_passing_resume_still_takes_the_newest(isolated_home, monkeypatch):
    """The guard earns its place: a pipe must not block on a picker."""
    from majordomo import cli

    saved(isolated_home, "20260926-1431")
    monkeypatch.setattr(cli, "stdin_is_interactive", lambda: False)

    seen = {}
    monkeypatch.setattr("majordomo.chat.run", lambda config, **kwargs: seen.update(kwargs))
    with mock.patch.object(keys, "choose", side_effect=AssertionError("no picker")):
        cli.main(["chat", "--resume"])

    assert seen["transcript"] is None      # `run` resolves the newest itself
    assert seen["resume"] is True


def test_the_picker_reports_having_nothing_through_the_caller(isolated_home):
    """`write` is injected, which was the only real reason this lived in cli."""
    from majordomo import session as session_mod

    said = []
    assert session_mod.pick_conversation(said.append) is None
    assert "No saved conversations yet." in said


def test_the_repl_and_the_cli_use_the_same_picker():
    """Two of them would drift, and the second is the one nobody tests."""
    from majordomo import chat, session as session_mod

    assert chat.pick_conversation is session_mod.pick_conversation


def test_the_repl_does_not_import_the_cli():
    """`cli` is the outermost layer — the one module that catches the typed
    exceptions raised below it — and nothing imported it until the picker did,
    which made a chat -> cli -> chat cycle that worked only because the imports
    sat inside functions."""
    import pathlib

    source = pathlib.Path(chat.__file__).read_text(encoding="utf-8")
    assert "import cli" not in source


# --- clamping to the terminal ---------------------------------------------


@pytest.mark.parametrize(
    "lines,expected",
    [(24, 10), (12, 10), (11, 9), (8, 6), (3, 1), (2, 1), (1, 1)],
)
def test_the_window_fits_the_terminal(monkeypatch, lines, expected):
    """A list taller than the terminal cannot be repainted — the rows it would
    move back up to have already scrolled away. The docstring named that hazard
    and the first version measured only the width."""
    monkeypatch.setattr(keys, "_terminal_height", lambda stream=None: lines)
    assert keys._visible_count() == expected


def test_a_short_terminal_paints_within_its_height(monkeypatch):
    """Prompt + options + hint must fit, or the move-up arithmetic lands wrong."""
    monkeypatch.setattr(keys, "_terminal_height", lambda stream=None: 8)
    _, screen = pick([ENTER], options=[f"session {i}" for i in range(40)])
    assert len(screen.rows) <= 8


# ---------------------------------------------------------------------------
# The prompt holds still
#
# Measured before any of this: typing 51 characters cost 51 full repaints, 51
# `SetConsoleMode` calls (an uncached Win32 *state write*, per character) and
# 2,197 bytes. The reported symptom was the prompt "vibrating" while typing.
# ---------------------------------------------------------------------------


def _typed(chars, width=80, ansi=True):
    """Drive `read_line` over a fake console. Returns (line, what was written)."""
    screen = Screen(width)
    supply = list(chars)
    module = mock.MagicMock()
    module.getwch.side_effect = lambda: supply.pop(0)

    with _raw(chars), \
         mock.patch.object(keys, "raw_reads_available", return_value=True), \
         mock.patch.object(keys, "_ansi_available", return_value=ansi), \
         mock.patch.object(keys, "_terminal_width", return_value=width), \
         mock.patch("sys.stdout", screen):
        line = keys.read_line(PROMPT)
    return line, screen


def test_the_console_is_asked_about_once_per_line_not_once_per_keystroke():
    """`_ansi_available` reaches `render.supports_ansi`, which on Windows calls
    `SetConsoleMode` — a state write — and is uncached."""
    asked = []

    with _raw("hello\r"), \
         mock.patch.object(keys, "raw_reads_available", return_value=True), \
         mock.patch.object(keys, "_terminal_width", return_value=80), \
         mock.patch.object(keys, "_ansi_available",
                           side_effect=lambda *a: asked.append(1) or True), \
         mock.patch("sys.stdout", Screen(80)):
        keys.read_line(PROMPT)

    assert len(asked) == 1


def test_ordinary_typing_emits_no_escape_codes():
    """The append fast path. A terminal echoing one character cannot flicker,
    because there is no frame in which the line is missing."""
    _line, screen = _typed("hello there\r")

    assert "\x1b" not in screen.text
    assert screen.lines == [PROMPT + "hello there"]


def _dictated_on_screen(script, spoken, width=80):
    """Drive a dictation against a fake console. Returns (line, screen)."""
    screen = Screen(width)

    def dictate(d):
        d.should_stop()
        d.status("[listening...]")
        return spoken

    with _raw(script), \
         mock.patch.object(keys, "raw_reads_available", return_value=True), \
         mock.patch.object(keys, "_ansi_available", return_value=True), \
         mock.patch.object(keys, "_terminal_width", return_value=width), \
         mock.patch("sys.stdout", screen):
        line = keys.read_line(PROMPT, TRIGGER, dictate=dictate)
    return line, screen


def test_the_status_leaves_nothing_behind_on_the_line():
    """It is a transient suffix, erased by the next repaint's erase-to-end.

    A printed line would have put a newline above the row `read_line` is
    tracking — and `row` is its only state, so every later repaint would land
    in the wrong place. That is why `_listen` reports through `status`.
    """
    line, screen = _dictated_on_screen(
        [(TRIGGER, True), (TRIGGER, True), (ENTER, False)], "hello there"
    )

    assert line == "hello there"
    assert screen.lines == [PROMPT + "hello there"]
    assert "listening" not in "\n".join(screen.lines)
    assert "warming up" not in "\n".join(screen.lines)


def test_a_status_on_a_wrapped_line_leaves_no_debris():
    """The suffix can push the line past the margin on its own.

    It sits at or below the cursor's row, so erase-to-end-of-screen reaches it —
    but only if `row` was carried through every status paint. Dropping one
    return value strands a row that nothing can erase afterwards.
    """
    spoken = "tell me about the coffee machine on the third floor"
    line, screen = _dictated_on_screen(
        [(TRIGGER, True), (TRIGGER, True), (ENTER, False)], spoken, width=24
    )

    assert line == spoken
    assert len(screen.lines) > 1, "the line did not actually wrap"

    # `rows` rather than `lines`: the latter rstrips, which would eat the space
    # a wrap falls on and make the reconstruction look broken when it is not.
    visible = " ".join("".join(screen.rows).split())
    assert visible == " ".join((PROMPT + spoken).split())


def test_the_line_still_reads_correctly_after_a_fast_append():
    line, _screen = _typed("coffee\r")

    assert line == "coffee"


def test_editing_mid_line_still_repaints():
    """The fast path is for appends. An insert moves everything after it."""
    _line, screen = _typed("abc" + LEFT + "X\r")

    assert "\x1b" in screen.text              # it had to repaint
    assert screen.lines == [PROMPT + "abXc"]


def test_a_character_landing_in_the_last_column_repaints():
    """Derived from `_redraw`'s own arithmetic: `(L + 1) % width == 0` is the
    one keystroke where `row` increments, so echoing it would leave `row` wrong
    for every keystroke after."""
    width = len(PROMPT) + 4             # the 4th character lands in the margin
    _line, screen = _typed("abcd\r", width=width)

    assert screen.lines[0] == PROMPT + "abcd"


@pytest.mark.parametrize("n", [3, 4, 5])
def test_the_cursor_is_right_either_side_of_the_margin(n):
    """One column either side as well as on it — an off-by-one here puts the
    cursor on the wrong row for the rest of the line."""
    width = len(PROMPT) + 4
    text = "abcde"[:n]
    _line, screen = _typed(text + "\r", width=width)

    assert "".join(screen.lines).replace(PROMPT, "", 1).strip() == text


def test_the_fast_path_is_refused_without_ansi():
    """The guard that would have shipped silently.

    In the no-ANSI branch `_redraw` writes `"\\r" + prompt + text + " "` and then
    `back = len(text) - cursor`, which is 0 at the end of a line — so the
    `if back > 0` guard never fires, no backspaces are emitted, and the cursor
    is left one column *past* the pad space. Echoing there writes into the wrong
    cell. That branch has no other coverage.
    """
    assert keys._appendable(PROMPT, "ab", 2, ansi=False) is False
    assert keys._appendable(PROMPT, "ab", 2, ansi=True) is True


def test_a_no_ansi_line_is_still_read_correctly():
    """The fallback branch had no test at all before this."""
    line, _screen = _typed("hello\r", ansi=False)

    assert line == "hello"


def test_a_repaint_is_one_synchronized_frame():
    """So the erase and the rewrite are never presented separately."""
    screen = painted("tell me about the coffee")

    assert screen.text.count(keys._SYNC_BEGIN) == screen.text.count(keys._SYNC_END)
    assert screen.text.index(keys._SYNC_BEGIN) < screen.text.index("\x1b[0J")
    # The frame closes after the cursor is placed, not mid-move.
    assert screen.text.rstrip().endswith(keys._SYNC_END)


def test_the_picker_is_synchronized_too():
    """`/resume` and `/forget` both use it, and it repaints on every keypress."""
    screen = Screen(40)
    with mock.patch.object(keys, "_terminal_width", return_value=40), \
         mock.patch.object(keys, "_terminal_height", return_value=24):
        keys._paint_options("Which?", ["one", "two"], 0, 0, 0, 2, screen, ansi=True)

    assert keys._SYNC_BEGIN in screen.text
    assert keys._SYNC_END in screen.text


def test_the_synchronized_frame_is_invisible_on_screen():
    """An unrecognised DECSET is ignored, which is why it is safe to emit
    without feature detection. The emulator models that by consuming it."""
    screen = painted("hi")

    assert screen.lines == [PROMPT + "hi"]
    assert "2026" not in "".join(screen.lines)


# ---------------------------------------------------------------------------
# The shared key rule
#
# "An empty variable name means this endpoint wants no key; a named variable
# that is unset is an error." It was stated correctly in `llm._request_one` and
# nowhere else, so `api_key_env: ""` — the spelling `brain` documents for a
# local server — meant "no key needed" for text and "you forgot your key" for
# audio. One config field, two meanings, chosen by subsystem.
# ---------------------------------------------------------------------------


def test_an_unnamed_variable_means_no_key_is_wanted():
    assert config_module.resolve_api_key("") == ""


def test_a_named_variable_that_is_unset_is_an_error(monkeypatch):
    """Naming a variable is a promise that it holds something."""
    monkeypatch.delenv("SOME_KEY", raising=False)
    assert config_module.resolve_api_key("SOME_KEY") is None


def test_a_named_variable_that_is_set_is_the_key(monkeypatch):
    monkeypatch.setenv("SOME_KEY", "abc123")
    assert config_module.resolve_api_key("SOME_KEY") == "abc123"


def test_an_empty_value_is_as_absent_as_no_value(monkeypatch):
    """`KEY=` in a .env file is a promise unkept, not a keyless endpoint."""
    monkeypatch.setenv("SOME_KEY", "")
    assert config_module.resolve_api_key("SOME_KEY") is None


def _voice(**over):
    return config_module.build(
        config_module._deep_merge(config_module.DEFAULTS, {"voice": over})
    ).voice


def test_listening_needs_no_key_when_none_is_named():
    """The case the old unconditional check made unreachable — and the whole
    point of the HTTP adapter, since a local whisper server wants no key."""
    cfg = _voice(
        api_key_env="",
        asr_provider="openai",
        asr_base_url="http://localhost:8000/v1",
        asr_model="small",
    )
    seen = {}

    def fake_post(url, **kwargs):
        seen["url"] = url
        seen["headers"] = kwargs["headers"]
        return mock.Mock(is_success=True, json=lambda: {"text": "hello"})

    with mock.patch.object(asr, "check_microphone"), \
         mock.patch.object(asr, "record", return_value=(b"\x00\x00", 16000)), \
         mock.patch("httpx.post", fake_post):
        assert asr.listen(cfg) == "hello"

    assert seen["url"] == "http://localhost:8000/v1/audio/transcriptions"
    # Absent, not empty: a server that rejects `Bearer ` with nothing after it
    # is worse than one that never saw the header.
    assert "Authorization" not in seen["headers"]


@pytest.mark.parametrize(
    "provider,voice_id",
    [("elevenlabs", "v"), ("nvidia", "Magpie-Multilingual.EN-US.Sofia")],
)
def test_a_fixed_endpoint_names_the_setting_instead_of_sending_no_key(provider, voice_id):
    """This test asserted the opposite, on a premise that does not hold.

    `""` means "this endpoint wants no key" — true of a configurable `base_url`
    pointing at a local server, which is why `llm` and `_transcribe_openai`
    guard with `if api_key:`. Both TTS adapters hardcode their endpoint
    (`api.elevenlabs.io`, `grpc.nvcf.nvidia.com:443`), so there an empty
    variable name is a *misconfiguration* — and sending `xi-api-key: ""` or
    `Bearer ` buys a vendor's 401 quoted back instead of a sentence naming the
    setting to fix. Copying the guard there would have been copying a rule past
    its premise.

    Both providers are parametrized because the first attempt guarded
    ElevenLabs and left Riva — my own review had claimed Riva already guarded,
    and it did not.
    """
    cfg = _voice(api_key_env="", provider=provider, voice_id=voice_id, model="m")

    with mock.patch.object(tts, "_check_playback"), \
         mock.patch.object(tts, "_play"), \
         mock.patch("httpx.post") as posted:
        with pytest.raises(tts.TTSError, match="voice.api_key_env"):
            tts.speak("hi", cfg)

    posted.assert_not_called()      # named before anything was sent


def test_the_same_guard_covers_riva_speech_to_text():
    """The third site. `_transcribe_openai` guarded, `_transcribe_nvidia` did
    not, so the asymmetry this closes existed inside `asr` as well as between
    `asr` and `tts`."""
    cfg = _voice(api_key_env="", asr_function_id="f")

    with pytest.raises(asr.ASRError, match="voice.api_key_env"):
        asr._transcribe_nvidia(b"\x00\x00", 16000, "", cfg)


def test_a_named_but_unset_listening_key_still_errors(monkeypatch):
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    with mock.patch.object(asr, "check_microphone"), \
         mock.patch.object(asr, "record") as record:
        with pytest.raises(asr.ASRError, match="NVIDIA_API_KEY"):
            asr.listen(_voice())
    assert not record.called        # before anything is recorded or uploaded


def test_the_error_names_the_variable_that_was_actually_consulted(monkeypatch):
    """With `asr_api_key_env` set, the shared variable is not the one checked —
    and naming the wrong variable is worse than naming none."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("NVIDIA_API_KEY", "nv")
    cfg = _voice(asr_provider="openai", asr_api_key_env="GROQ_API_KEY")

    with mock.patch.object(asr, "check_microphone"):
        with pytest.raises(asr.ASRError, match="GROQ_API_KEY"):
            asr.listen(cfg)


# ---------------------------------------------------------------------------
# The OpenAI-compatible adapter
# ---------------------------------------------------------------------------


def test_the_adapters_are_keyed_by_protocol_not_vendor():
    """Two entries for one vendor's engine, one for a wire shape that Groq,
    OpenAI and the self-hosted whisper servers all speak.

    No `whisper` alias: that would pair a protocol name with a model name and
    teach that the adapter is Whisper-specific. `ADAPTERS` is also the menu
    `listen` prints for an unknown provider.
    """
    assert sorted(asr.ADAPTERS) == ["nvidia", "openai", "riva"]


def test_pcm_is_wrapped_in_a_wav_container():
    """`record` returns headerless PCM; no HTTP endpoint will take that."""
    import io
    import wave

    data = asr._wav(b"\x01\x02" * 50, 16000)
    with wave.open(io.BytesIO(data)) as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, 16000)
        assert w.getnframes() == 50


def test_tts_and_asr_agree_about_the_container():
    """One fact, one place. Stated in both modules they could drift."""
    import inspect

    assert "from majordomo.asr import _wav" in inspect.getsource(tts.speak)


def test_a_missing_base_url_names_the_setting():
    cfg = _voice(asr_provider="openai", asr_model="whisper-1")
    with pytest.raises(asr.ASRError, match="asr_base_url"):
        asr._transcribe_openai(b"\x00\x00", 16000, "k", cfg)


def test_a_missing_model_names_the_setting():
    """Rather than letting the vendor's 400 body be the error message."""
    cfg = _voice(asr_provider="openai", asr_base_url="http://x/v1")
    with pytest.raises(asr.ASRError, match="asr_model"):
        asr._transcribe_openai(b"\x00\x00", 16000, "k", cfg)


def test_an_http_failure_is_reported_with_its_status():
    cfg = _voice(asr_provider="openai", asr_base_url="http://x/v1", asr_model="m")
    with mock.patch("httpx.post", return_value=mock.Mock(is_success=False, status_code=401, text="nope")):
        with pytest.raises(asr.ASRError, match="401"):
            asr._transcribe_openai(b"\x00\x00", 16000, "k", cfg)


def test_a_two_hundred_that_is_not_json_is_reported(monkeypatch):
    """Point asr_base_url at a web server by mistake and it answers 200/HTML."""
    cfg = _voice(asr_provider="openai", asr_base_url="http://x/v1", asr_model="m")
    bad = mock.Mock(is_success=True)
    bad.json.side_effect = ValueError("not json")
    with mock.patch("httpx.post", return_value=bad):
        with pytest.raises(asr.ASRError, match="no JSON"):
            asr._transcribe_openai(b"\x00\x00", 16000, "k", cfg)


def test_the_key_is_sent_when_there_is_one():
    cfg = _voice(asr_provider="openai", asr_base_url="http://x/v1", asr_model="m")
    seen = {}

    def fake_post(url, **kwargs):
        seen.update(kwargs)
        return mock.Mock(is_success=True, json=lambda: {"text": "ok"})

    with mock.patch("httpx.post", fake_post):
        asr._transcribe_openai(b"\x00\x00", 16000, "sk-123", cfg)

    assert seen["headers"]["Authorization"] == "Bearer sk-123"
    assert seen["data"]["model"] == "m"


def test_the_upload_timeout_is_derived_from_the_recording_length():
    """Not `voice.timeout`, which is 90s chosen for chunked Riva synthesis —
    one number answering two different questions."""
    cfg = _voice(asr_provider="openai", asr_base_url="http://x/v1", asr_model="m")
    seen = {}

    def fake_post(url, **kwargs):
        seen.update(kwargs)
        return mock.Mock(is_success=True, json=lambda: {"text": "ok"})

    with mock.patch("httpx.post", fake_post):
        asr._transcribe_openai(b"\x00\x00", 16000, "k", cfg)

    assert seen["timeout"] == cfg.listen_max_seconds + asr.UPLOAD_HEADROOM
    assert seen["timeout"] != cfg.timeout


def test_an_empty_asr_key_variable_inherits_the_shared_one(monkeypatch):
    """Empty means "inherit", matching how asr_provider falls back to provider.
    Keyless is spelled by blanking api_key_env, which resolves through."""
    monkeypatch.setenv("NVIDIA_API_KEY", "nv-key")
    cfg = _voice(asr_provider="openai", asr_base_url="http://x/v1", asr_model="m")
    seen = {}

    def fake_post(url, **kwargs):
        seen.update(kwargs)
        return mock.Mock(is_success=True, json=lambda: {"text": "ok"})

    with mock.patch.object(asr, "check_microphone"), \
         mock.patch.object(asr, "record", return_value=(b"\x00\x00", 16000)), \
         mock.patch("httpx.post", fake_post):
        asr.listen(cfg)

    assert seen["headers"]["Authorization"] == "Bearer nv-key"


# ---------------------------------------------------------------------------
# Pasting a block sends one message
#
# `_ENTER` is ("\r", "\n") and `read_line` returned on the first one, so a
# pasted article became one message per line — and any line starting with `/`
# was dispatched as a command, so a pasted document containing `/exit` ended
# the session.
# ---------------------------------------------------------------------------


def test_a_pasted_block_is_one_message():
    """The bug. Three lines in, one string out, with the newlines kept."""
    assert pasted("one\rtwo\rthree\r") == "one\ntwo\nthree"


def test_a_typed_enter_still_submits():
    """`kbhit` is False for a person: their next keystroke is 100ms away, not
    microseconds. Everything about typing has to be untouched."""
    assert typed("hello\r") == "hello"


def test_a_paste_ending_without_a_newline_waits_for_one():
    """The burst runs out mid-line, so the last `\r` is a real Enter."""
    assert pasted("x\ry\r") == "x\ny"


def test_crlf_does_not_double_space():
    """A Windows paste can deliver both. Nothing normalised them before, so the
    pair would have become two newlines and a blank line between every line."""
    assert pasted("a\r\nb\r\n\r") == "a\nb"


def test_trailing_blank_lines_come_off():
    """Whether the last newline arrives as content depends on the line endings,
    which is not a difference worth exposing."""
    assert pasted("only\r\r\r\r") == "only"


def test_a_pasted_tab_survives_as_spaces():
    """Pasted code is indented, and dropping tabs mangles it — but keeping the
    tab byte breaks every calculation in the module, which counts one character
    as one column while a console expands a tab to the next 8-stop.

    So the indentation survives and the byte does not. This test asserted the
    byte at first, which is how the arithmetic defect shipped: the thing worth
    guarding is that pasted code still *looks* pasted correctly.
    """
    assert pasted("def f():\r\tpass\r") == "def f():\n" + " " * 8 + "pass"


def test_an_expanded_tab_moves_the_cursor_by_its_full_width():
    """`cursor += 1` for an eight-character insert left the cursor inside the
    run of spaces, so everything typed after a tab landed in the middle of it."""
    assert pasted("a\r\tbc\r") == "a\n" + " " * 8 + "bc"


def test_other_control_characters_are_still_dropped():
    """The guard it makes an exception to still has to hold."""
    assert pasted("a\x01b\r") == "ab"


# --- the single-line contract -----------------------------------------------


def test_a_pasted_block_shows_as_one_line():
    """`_redraw`'s arithmetic treats every character as a column. A newline
    costs a row and no columns, so a painted block drifts the cursor
    permanently — `row` is the caller's only state."""
    screen = Screen(80)
    supply = list("one\rtwo\rthree\r")
    module = mock.MagicMock()
    module.getwch.side_effect = lambda: supply.pop(0)
    module.kbhit.side_effect = lambda: bool(supply)

    with mock.patch.object(keys, "raw_reads_available", return_value=True), \
         mock.patch.dict("sys.modules", {"msvcrt": module}), \
         mock.patch.object(keys, "_ansi_available", return_value=True), \
         mock.patch.object(keys, "_terminal_width", return_value=80), \
         mock.patch("sys.stdout", screen):
        keys.read_line(PROMPT)

    assert len(screen.lines) == 1
    assert "pasted 3 lines" in screen.lines[0]


def test_redraw_is_never_handed_a_newline():
    """The invariant that keeps the cursor arithmetic true. Asserted at the
    seam, because every call site goes through `_paint`."""
    seen = []

    with mock.patch.object(keys, "_redraw", lambda p, t, c, r, **k: seen.append(t) or 0):
        keys._paint(PROMPT, "a\nb\nc", 5, 0, True)

    assert seen and "\n" not in seen[0]


def test_a_single_line_is_passed_through_unchanged():
    """Identity, not a copy — the common keystroke must pay nothing, and the
    real cursor must be used so ordinary editing is untouched."""
    text = "an ordinary line"

    assert keys.on_one_line(text) is text


def test_the_label_states_lines_and_size():
    shown = keys.on_one_line("intro:\n" + "x" * 2000)

    assert shown.startswith("intro:")
    assert "2 lines" in shown
    assert "KB" in shown


def test_a_block_with_a_blank_first_line_is_just_the_label():
    assert keys.on_one_line("\nsecond\nthird").startswith("[pasted 3 lines")


def test_the_collapsed_form_fits_a_narrow_terminal():
    """It is one visual row or it is not a collapsed form."""
    with mock.patch.object(keys, "_terminal_width", return_value=40):
        shown = keys.on_one_line("a very long first line indeed, quite long\nmore\nmore")

    assert len(shown) <= 40


def test_the_fast_path_refuses_a_multi_line_buffer():
    """`_appendable` derives its margin from len(prompt) + len(text), which is
    meaningless once a newline is in there."""
    assert keys._appendable(PROMPT, "a\nb", 3, ansi=True) is False


def test_recalling_a_pasted_entry_shows_it_collapsed():
    """History stores what was submitted, so a recalled paste is the same
    problem by another route. One rendering rule, both routes."""
    keys.reset_history()
    keys.remember("first\nsecond\nthird")

    assert typed(UP + "\r") == "first\nsecond\nthird"


def test_the_fast_path_does_not_leave_row_stale_past_the_margin():
    """The regression the first fast path shipped.

    `_appendable`'s derivation is stated for the length *before* the insert; the
    call site inserts first and then asks. Transcribing the `+ 1` literally
    shifted the guard one cell, so the fast path fired on exactly the keystroke
    that wraps the cursor and `row` was never updated.

    This types *past* the margin and then forces a repaint with Backspace.
    `test_a_character_landing_in_the_last_column_repaints` misses it because it
    presses Enter immediately, so nothing ever repaints against the stale `row`
    — which is how a duplicated prompt reached a passing suite.
    """
    screen = Screen(10)                      # prompt is 6 columns, so 'd' wraps
    with mock.patch.object(keys, "raw_reads_available", return_value=True), \
         _raw("abcde\b\r"), \
         mock.patch.object(keys, "_ansi_available", return_value=True), \
         mock.patch.object(keys, "_terminal_width", return_value=10), \
         mock.patch("sys.stdout", screen):
        keys.read_line(PROMPT)

    assert screen.lines.count(PROMPT + "abcd") == 1


@pytest.mark.parametrize("n", [3, 4, 5, 6])
def test_the_fast_path_agrees_with_the_wrap_point(n):
    """Asserted against the margin arithmetic rather than against a screen, so
    the boundary is pinned at every cell either side of it."""
    width = 10
    text = "abcdef"[:n]
    with mock.patch.object(keys, "_terminal_width", return_value=width):
        fast = keys._appendable(PROMPT, text, len(text), True)

    lands_in_last_column = (len(PROMPT) + len(text)) % width == 0
    assert fast is not lands_in_last_column


# --- Stage 2: the paste input defects -------------------------------------


@pytest.mark.parametrize(
    "script,want",
    [
        ("para one\n\npara two\n\r", "para one\n\npara two"),
        ("a\n\n\n\nb\n\r", "a\n\n\n\nb"),
        ("one\r\n\r\ntwo\r\n\r", "one\n\ntwo"),
        ("a\r\nb\r\n\r", "a\nb"),
    ],
    ids=["lf-paragraph", "lf-three-blanks", "crlf-paragraph", "crlf-simple"],
)
def test_blank_lines_survive_either_line_ending(script, want):
    """The CR-LF guard keyed off "the buffer ends in a newline", which is true
    after *any* accepted newline — so with LF-only endings the second LF of a
    paragraph break was eaten as though it were a CR's partner.

    Measured before the fix: 'a\\n\\n\\n\\nb' arrived as 'a\\nb'. Every blank line
    gone, silently, and LF-only is what VS Code, WSL and most web pages produce.
    Both endings are parametrized here because fixing one broke the other on the
    first attempt.
    """
    assert pasted(script) == want


def test_the_collapsed_label_is_ascii_at_every_width():
    """It is written straight to the stream, so there is no `safe_print` to
    catch a UnicodeEncodeError — the rule `_dictate_into`'s status line and
    `choose`'s hint already follow, measured in this module: the single-character
    ellipsis raises on cp437 and cp850.
    """
    block = "a fairly long first line of text here\nsecond\nthird"
    for width in (10, 20, 28, 40, 80):
        with mock.patch.object(keys, "_terminal_width", return_value=width):
            shown = keys.on_one_line(block)
        assert shown.isascii(), (width, shown)
        shown.encode("cp437")                 # the console this would have killed


def test_the_collapsed_label_fits_the_terminal():
    """One visual row or it is not a collapsed form. Below ~28 columns the label
    was returned untruncated and wrapped to a second row."""
    block = "a long first line\nsecond\nthird"
    for width in (8, 12, 20, 26, 28, 40, 80):
        with mock.patch.object(keys, "_terminal_width", return_value=width):
            assert len(keys.on_one_line(block)) < width, width


def test_a_throw_mid_repaint_still_closes_the_synchronized_frame():
    """Otherwise the terminal is left in synchronized-update mode with no close
    ever sent, and stops redrawing entirely — a wedged display on top of
    whatever raised."""

    class Breaks(io.StringIO):
        def write(self, text):
            if "boom" in text:
                raise UnicodeEncodeError("charmap", text, 0, 1, "nope")
            return super().write(text)

    out = Breaks()
    with mock.patch.object(keys, "_terminal_width", return_value=80):
        with pytest.raises(UnicodeEncodeError):
            keys._redraw("> ", "boom", 4, 0, stream=out, ansi=True)

    written = out.getvalue()
    assert written.count(keys._SYNC_BEGIN) == written.count(keys._SYNC_END) == 1


def test_the_language_is_rendered_for_the_shape_that_receives_it():
    """One config field, two vocabularies. `voice.asr_language` is BCP-47
    because that is what Riva's `language_code` takes, and the same string went
    verbatim to `/v1/audio/transcriptions`, which wants ISO-639-1 — so the Groq
    setup the README advertises returned a 400 on every keypress."""
    cfg = _voice(asr_provider="openai", asr_base_url="http://x/v1", asr_model="m")
    seen = {}

    def fake_post(_url, **kwargs):
        seen.update(kwargs)
        return mock.Mock(is_success=True, json=lambda: {"text": "ok"})

    with mock.patch("httpx.post", fake_post):
        asr._transcribe_openai(b"\x00\x00", 16000, "k", cfg)

    assert cfg.asr_language == "en-US"          # stored form is unchanged
    assert seen["data"]["language"] == "en"     # sent form is rendered


def test_a_blank_language_is_omitted_rather_than_sent_empty():
    """`asr_language: ""` is the natural spelling of "detect it", and
    `language=""` is rejected."""
    cfg = _voice(
        asr_provider="openai", asr_base_url="http://x/v1", asr_model="m", asr_language=""
    )
    seen = {}

    def fake_post(_url, **kwargs):
        seen.update(kwargs)
        return mock.Mock(is_success=True, json=lambda: {"text": "ok"})

    with mock.patch("httpx.post", fake_post):
        asr._transcribe_openai(b"\x00\x00", 16000, "k", cfg)

    assert "language" not in seen["data"]


# ---------------------------------------------------------------------------
# A character the console hands over in halves
#
# `getwch` returns one UTF-16 code unit, so every emoji is two calls. Inserted
# separately they stay two code points, and nothing can encode a lone
# surrogate. Measured in a real session, after one was pasted into a message:
#
#     the model call failed: ... ('utf-8' codec can't encode characters in
#     position 36585-36586: surrogates not allowed)
#     [your message was not sent]
#
# Both the primary model and the fallback failed identically, three bytes
# apart, because the request body could not be built at all.
# ---------------------------------------------------------------------------

LOCK = "\U0001f512"
LOCK_HALVES = [
    chr(int.from_bytes(LOCK.encode("utf-16-le")[at : at + 2], "little"))
    for at in (0, 2)
]


def test_the_halves_are_one_character_by_the_time_they_reach_the_line():
    """The whole fix: two reads, one character, and a line that can be sent."""
    assert len(LOCK_HALVES) == 2
    line = typed(LOCK_HALVES + ["!", ENTER])

    assert line == f"{LOCK}!"
    assert len(line) == 2
    line.encode("utf-8")


def test_a_pasted_emoji_is_joined_too():
    """A paste arrives through the same reader, one code unit at a time -- and
    pasting a block is how the measured failure happened."""
    line = pasted(["h", "i", " "] + LOCK_HALVES + [ENTER])

    assert line == f"hi {LOCK}"
    line.encode("utf-8")


def test_a_half_with_no_partner_does_not_eat_the_next_key():
    """The console should never send one, and dropping the orphan must not cost
    the keystroke that did arrive."""
    assert typed([LOCK_HALVES[0], "a", "b", ENTER]) == "ab"


def test_an_orphan_half_before_an_arrow_still_leaves_the_arrow_working():
    """The partner read can itself be a `_PREFIXES` byte, whose scan code is
    still queued. Keeping the key rather than dropping it is what lets the
    branch below complete it -- the same fault `_PREFIXES` exists to document,
    one alphabet over."""
    # `LEFT` is two characters and `_raw` hands back one script item per
    # `getwch` call, so the prefix and its scan code are separate items --
    # which is exactly the shape the console delivers them in.
    script = ["a", "b", LOCK_HALVES[0], *LEFT, "X", ENTER]

    assert typed(script) == "aXb"


class _LegacyConsole:
    """A console on a codepage that cannot encode an emoji.

    ``encoding`` is a parameter because the two faults need different
    codepages: cp1252 refuses an emoji and accepts the prompt, cp437 refuses
    both.
    """

    encoding = "cp1252"

    def __init__(self, encoding=None, really=None):
        if encoding is not None:
            self.encoding = encoding
        #: What `write` actually encodes to, when that is not what `encoding`
        #: says. A stream whose attribute lies is the only thing left for
        #: `_paint`'s `except` to catch, and a console that simply changed
        #: codepage does not exercise it -- which is how the first version of
        #: the test below passed with the fix disabled.
        self.really = really or self.encoding
        self.written: list[str] = []

    def write(self, text):
        text.encode(self.really)
        self.written.append(text)

    def flush(self):
        pass

    def isatty(self):
        return True


def test_a_line_the_console_cannot_encode_is_drawn_degraded_not_dropped():
    """Now that the buffer holds a real emoji, the echo can be refused by the
    codepage. The buffer keeps the character -- it is what was typed and what
    will be sent -- and only the drawing degrades, because a traceback in the
    key reader costs the whole line instead of one glyph."""
    console = _LegacyConsole()

    with mock.patch("sys.stdout", console):
        keys._paint("> ", f"hi {LOCK}", 4, 0, ansi=False)

    drawn = "".join(console.written)
    assert "hi ?" in drawn
    assert LOCK not in drawn


def _ascents(written):
    """How many rows the repaint moved up, in total."""
    return sum(int(n or 1) for n in re.findall(r"\x1b\[(\d*)A", written))


def _two_keystrokes(glyph, console=None, prompt="you > "):
    """Type into a wrapped line, then one more character. Returns row, ascents."""
    console = console or _LegacyConsole()
    text = "add tests for the parser?" + glyph
    with mock.patch("sys.stdout", console), mock.patch.object(
        keys, "_terminal_width", return_value=24
    ):
        row = keys._paint(prompt, text, len(text), 0, ansi=True)
        row = keys._paint(prompt, text + "!", len(text) + 1, row, ansi=True)
    return row, _ascents("".join(console.written))


def test_a_character_the_codepage_refuses_does_not_walk_the_line_up_the_screen():
    """`_redraw` moves the cursor and then writes, so a refusal part-way through
    has already spent its climb. Retrying with the same `row` climbed twice and
    drew the line a row higher, erasing what was there — and once it reached row
    0 it stayed, repainting over the top of the screen on every keystroke.

    Measured before the fix, cp1252 at width 24: three rows of scrollback gone.
    The invariant is that an unencodable character costs the same cursor
    movement as an encodable one, since the drawing is the only thing allowed to
    differ."""
    refused = _two_keystrokes(LOCK)
    accepted = _two_keystrokes("x")

    assert refused == accepted

    # And it got there without the `except`. The two halves of the fix are
    # separable and both are load-bearing: retrying at row 0 would keep the
    # movement right on its own, but only degrading up front keeps the repaint
    # to a single pass over the stream. Measured by disabling each in turn --
    # with the pre-pass gone, this is 2.
    entries = []
    real = keys._redraw
    with mock.patch.object(
        keys, "_redraw", lambda *a, **k: (entries.append(1), real(*a, **k))[1]
    ):
        _two_keystrokes(LOCK)

    assert entries == [1, 1], "one _redraw per _paint, not an attempt and a retry"


def test_the_net_does_not_climb_either_when_the_stream_lies_about_its_codepage():
    """`_drawable` asks the stream what it can encode. A stream that answers
    utf-8 and then refuses leaves the `except` as the mechanism again — so it
    retries at row 0, which is not a guess: everything written before the text
    is ASCII, so the climb and the erase both landed and the cursor is already
    on the line's first row."""
    liar = _LegacyConsole(encoding="utf-8", really="cp1252")

    row, ascents = _two_keystrokes(LOCK, console=liar)

    # One climb for the second keystroke, not two, and not three across the
    # failed attempt and its retry.
    assert ascents == 1
    assert row == _two_keystrokes("x")[0]


def test_the_prompt_itself_is_degraded_so_a_legacy_codepage_can_show_it():
    """The prompt `chat.run` passes ends in U+203A, which cp437 and cp850 have
    no byte for. `_paint` only rewrote the text, and `read_line` writes the
    prompt raw before the loop in any case — so this was a traceback out of
    ``mj chat`` before a key was pressed, and `chat.run` catches ``EOFError``
    and ``KeyboardInterrupt`` only."""
    for encoding in ("utf-8", "cp1252", "cp437", "cp850"):
        console = _LegacyConsole(encoding=encoding)
        with mock.patch("sys.stdout", console), mock.patch.object(
            keys, "raw_reads_available", return_value=True
        ), _raw(["a", ENTER]):
            assert keys.read_line("you \u203a ", TRIGGER) == "a", encoding


def test_a_surrogate_half_that_survives_the_join_never_reaches_the_buffer():
    """The join pairs a high half with a low one and drops an orphan. Two
    scripts get past it: a high half followed by another high half, and a low
    half arriving first, which is never offered to the join at all. Both produce
    a line that cannot be sent *or* saved, which is why the invariant is
    enforced where the buffer is written rather than inferred from the join."""
    high, low = LOCK_HALVES

    assert typed([high, high, ENTER]) == ""
    assert typed([low, "x", ENTER]) == "x"


def test_the_picker_degrades_the_labels_it_was_handed():
    """`choose` draws model names and session titles, which the caller does not
    filter and the console may not be able to encode. The same fault as the line
    editor's, one function over."""
    # Both branches, because they draw the list with different code and the
    # first version of this test only reached the one without cursor control.
    for ansi in (False, True):
        console = _LegacyConsole()
        with mock.patch.object(keys, "_terminal_width", return_value=40):
            keys._paint_options(
                f"pick {LOCK}", [f"model {LOCK}"], 0, 0, 0, 1, console, ansi=ansi
            )

        drawn = "".join(console.written)
        assert LOCK not in drawn, ansi
        assert "model ?" in drawn, ansi
        assert "pick ?" in drawn, ansi


def test_the_picker_asks_whatever_its_caller_is_asking(isolated_home):
    """Defaulted, so `--resume` and `/resume` are untouched; overridden by the
    delete, because a picker that looks identical for "which one do you want
    back" and "which one shall I destroy" is a trap."""
    from majordomo import session as session_mod

    saved(isolated_home, "20260101-000000")
    asked = []

    with mock.patch.object(keys, "choose", lambda prompt, options, stream=None: (
        asked.append(prompt) or 0
    )):
        session_mod.pick_conversation(lambda _t: None)
        session_mod.pick_conversation(lambda _t: None, prompt="Which to delete?")

    assert asked == ["Which conversation?", "Which to delete?"]
