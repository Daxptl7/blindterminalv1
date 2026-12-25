"""
main.py — BlindAssist Project
Production-ready orchestrator with graceful degradation.
"""

import sys
import signal
import logging
from logging.handlers import RotatingFileHandler
import json
import threading
import time
from modules.privacy_policy import PUBLIC, current_policy, processing_session
from services.live_ai_controls import LiveAIRequested

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# ── Ensure Python can find modules/ and services/ from any CWD ──
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

LOG_PATH = BASE_DIR / "logs" / "main.log"
CONFIG_PATH = BASE_DIR / "config" / "settings.json"

LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

logfire_handler = None
try:
    import os
    import json
    token = None
    if CONFIG_PATH.exists():
        try:
            with open(CONFIG_PATH, 'r') as f:
                config_data = json.load(f)
                token = config_data.get("logfire_token")
        except Exception:
            pass
    if token and config_data.get("telemetry_enabled", False):
        os.environ["LOGFIRE_TOKEN"] = token
        import logfire
        logfire.configure(send_to_logfire='if-token-present')
        logfire_handler = logfire.LogfireLoggingHandler()
except Exception as e:
    pass

logging_handlers = [
    RotatingFileHandler(LOG_PATH, maxBytes=2_000_000, backupCount=3),
    logging.StreamHandler(sys.stdout)
]
if logfire_handler:
    logging_handlers.append(logfire_handler)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=logging_handlers
)
logger = logging.getLogger("MainController")
_shutdown_done = False
_live_ai_controller = None


def _load_settings() -> dict:
    from modules.config_loader import load_settings
    return load_settings()


_settings = _load_settings()

from modules.privacy_policy import PrivateLogFilter
# ── SAFE IMPORTS ────────────────────────────────────────────
# Each module is optional — app starts even if some are missing

_modules = {}

def _safe_import(module_name, alias):
    """Import a module, log if missing, but don't crash."""
    try:
        mod = __import__(f"modules.{module_name}", fromlist=[alias])
        _modules[alias] = getattr(mod, alias) if hasattr(mod, alias) else mod
        logger.info(f"Module loaded: {module_name}")
        return True
    except Exception as e:
        logger.warning(f"Module unavailable: {module_name} — {e}")
        _modules[alias] = None
        return False

# Core modules (app works without these but degraded)
_safe_import("tts", "tts")
_safe_import("voice", "voice")
_safe_import("ai_query", "ai_query")
_safe_import("morse", "morse")
_safe_import("ocr", "ocr")
_safe_import("translator", "translator")
_safe_import("live_translator", "live_translator")
_safe_import("math_solver", "mathsolver")

# Optional modules (app works fine without)
_safe_import("gesture_control", "gesture")
_safe_import("emotion_engine", "emotion")
_safe_import("gps_navigator", "gps")
_safe_import("confidential_mode", "privacy")
_safe_import("object_detection", "objdetect")

# NEW — bridge to the physical Pico W Morse buttons over USB serial.
# Optional: if no Pico W is plugged in (e.g. testing on a laptop),
# this simply stays unavailable and Mode 2 falls back to keyboard typing.
_morse_serial_singleton = None
try:
    from modules.morse_serial import MorseSerial
    _morse_serial_singleton = MorseSerial()
    logger.info("Pico W Morse buttons connected.")
except Exception as e:
    logger.warning(f"Pico W Morse buttons unavailable, using keyboard fallback: {e}")
    _morse_serial_singleton = None

# Hand the Pico connection to voice.py so it reads buttons through this one
# reader instead of opening /dev/ttyACM0 a second time. Two readers on the
# same port steal messages from each other's queue — and voice.py's own
# attempt would simply fail here, because main.py already holds the port.
# Without this, voice.py's confidentiality prompt can never see Button 1 or 2
# and every answer would fall through to its timeout default.
if _morse_serial_singleton is not None and _modules.get("voice") is not None:
    try:
        _modules["voice"].set_morse_serial(_morse_serial_singleton)
    except Exception as e:
        logger.warning(f"Could not share the button connection with voice.py: {e}")

for configured_logger in [logging.getLogger(), *[
        value for value in logging.Logger.manager.loggerDict.values()
        if isinstance(value, logging.Logger)]]:
    for configured_handler in configured_logger.handlers:
        if not any(isinstance(item, PrivateLogFilter) for item in configured_handler.filters):
            configured_handler.addFilter(PrivateLogFilter())

# Helper to check if module is available
def _has(mod_name):
    return _modules.get(mod_name) is not None

def _speak(text, block=False, lang="eng", stop_check=None, device=None):
    """Safe TTS — works even if tts module failed to load.

    `lang` picks the voice. It matters for exactly one thing today — reading a
    translation aloud — but it has to be threaded through here, because the
    default English voice reads Devanagari and Gujarati script as either
    silence or nonsense.
    """
    controller = globals().get("_live_ai_controller")
    if controller is not None:
        controller.check_requested()
    try:
        if _has("tts"):
            options = {"lang": lang, "block": block or current_policy().private}
            if stop_check is not None:
                options["stop_check"] = stop_check
            if device is not None:
                return _modules["tts"].speak_on_device(text, device, **options)
            return _modules["tts"].speak(text, **options)
        elif not current_policy().private:
            print(f"[TTS OFFLINE] {text}")
    finally:
        if controller is not None:
            controller.check_requested()


def _deliver_result(text, lang="eng", *, serial=None, choose_output=None,
                    stop_check=None, before_play=None):
    """Ask where to hear a completed result, or auto-route when earphones are connected."""
    if not text:
        return None
    if not _has("privacy"):
        _speak("Audio output selection is unavailable. The result was not spoken.")
        return None
    if choose_output is None and _has("tts"):
        tts_mod = _modules.get("tts")
        earphone_fn = getattr(tts_mod, "connected_earphone_device", None)
        if callable(earphone_fn) and earphone_fn():
            choose_output = lambda: "PRIVATE"
        elif not getattr(tts_mod, "IS_MACOS", True):
            avail_fn = getattr(tts_mod, "_alsa_playback_devices", None)
            if callable(avail_fn) and avail_fn():
                choose_output = lambda: "NORMAL"
    try:
        return _modules["privacy"].speak_document_with_privacy_check(
            text, lang, _morse_serial_singleton if serial is None else serial,
            speak_fn=_speak, choose_output=choose_output, stop_check=stop_check,
            before_play=before_play)
    except Exception as error:
        if stop_check and stop_check():
            raise
        logger.warning("Result playback failed (%s).", type(error).__name__)
        _speak("The selected audio output is unavailable. The result was not spoken.")
        return None


def _flush_speech():
    """Drop queued-but-unspoken audio (e.g. stale 'still working…' messages)."""
    if _has("tts"):
        try:
            _modules["tts"].flush()
        except Exception as e:
            logger.debug(f"TTS flush failed: {e}")


def _process_cancellable(operation, timeout=90):
    from modules.processing_feedback import run_with_feedback, ProcessingCancelled
    stop_check, cancel_watcher = _button3_stop_signal()
    try:
        return run_with_feedback(operation, _speak, stop_check, timeout=timeout)
    except ProcessingCancelled:
        _flush_speech()
        _speak("Operation cancelled.", block=True)
    except TimeoutError:
        _flush_speech()
        _speak("Processing timed out. Please try again.", block=True)
    finally:
        cancel_watcher()


def _play_earcon(kind: str):
    """Play a non-speech audio cue ('ready', 'thinking', 'error') when available."""
    if _has("tts"):
        fn = getattr(_modules["tts"], "play_earcon", None)
        if callable(fn):
            try:
                fn(kind)
            except Exception:
                pass


def _ask_ai_cancellable(prompt, **kwargs):
    # Only the caller may speak. A cancelled provider cannot enqueue a late answer.
    _play_earcon("thinking")
    kwargs.update(speak_fn=None, flush_fn=None)
    return _process_cancellable(lambda: _modules["ai_query"].ask_ai(prompt, **kwargs))


def _listen(lang: str = "en-IN", announce: bool = False):
    """Capture one utterance. Returns text or None, never raises.

    Every voice call site used to swallow exceptions and then say the same
    "I didn't catch that" regardless of cause — so a missing microphone, a
    dead internet connection and genuine mishearing were indistinguishable to
    a user who cannot read the logs. voice.get_last_error() gives a reason
    written to be spoken aloud; _speak_voice_failure() delivers it.
    """
    if not _has("voice"):
        return None

    # Let the speaker finish before opening the microphone. tts.speak() is a
    # non-blocking queue, so every "Ask your question now" prompt was still
    # playing when capture started — the device recorded its own voice, the
    # VAD triggered on it, and the AI was asked to answer the prompt it had
    # just spoken. This is why voice input appeared to "hear the wrong thing"
    # even when the microphone was working perfectly.
    if _has("tts"):
        try:
            _modules["tts"].wait_until_idle(timeout=15)
        except Exception as e:
            logger.debug(f"Could not wait for TTS to drain: {e}")

    try:
        return _modules["voice"].listen(lang, speak_fn=_speak if announce else None)
    except Exception as e:
        logger.warning(f"Voice capture error: {e}")
        return None


# How many presses of Button 3 end an open-ended recording, and how long the
# user may take between them. Three presses (rather than one) so that a stray
# knock against the button cannot cut a question short.
_STOP_PRESSES = int(_settings.get("voice_stop_press_count", 1))
_STOP_PRESS_WINDOW_S = float(_settings.get("voice_stop_press_window_seconds", 4.0))


def _button3_stop_signal(required_presses=None, confirm_stops=False, *, capture_event=None):
    """Watch Button 3 in the background; return (stop_check, cancel).

    stop_check() is polled by voice.listen() and returns True once Button 3 has
    been pressed the requested number of times in a row, each within
    _STOP_PRESS_WINDOW_S of the last. cancel() stops the watcher thread.
    OCR can also pass capture_event to receive Button 1 through this same
    queue consumer, rather than starting a competing button reader.

    Live Translation passes ``required_presses=2`` and ``confirm_stops=True``
    because its public control is a double-press. Voice recording keeps the
    normal three-press safety rule.

    Only presses of Button 3 count. The Pico firmware emits RAW:3 on every
    press of it and follows up with WORD_SPACE or CONFIRM once it has decided
    whether the press was single or double. Voice mode ignores those follow-ups
    except for the existing safety accounting; Live Translation treats CONFIRM
    as its explicit double-press stop signal.

    Returns (None, no-op) when no Pico W is attached, so callers degrade to the
    keyboard/backstop path instead of recording into a recording that nothing
    can end.
    """
    serial = _morse_serial_singleton      # bound once: one reader, one queue
    if serial is None:
        return None, (lambda: None)

    press_limit = _STOP_PRESSES if required_presses is None else int(required_presses)
    stopped = threading.Event()
    finished = threading.Event()

    def _watch():
        presses = 0
        last_press = 0.0
        while not finished.is_set():
            try:
                msg = serial.get_message(timeout=0.3)
            except LiveAIRequested:
                stopped.set()
                return
            except Exception as e:
                logger.debug(f"Button read error while recording: {e}")
                time.sleep(0.3)
                continue
            if msg is None:
                continue
            if capture_event is not None and msg == "RAW:1":
                capture_event.set()
                continue

            now = time.time()
            if msg.startswith("RAW:3"):
                presses = presses + 1 if (now - last_press) <= _STOP_PRESS_WINDOW_S else 1
            elif msg == "CONFIRM" and confirm_stops:
                stopped.set()
                return
            elif msg == "CONFIRM":
                # The firmware only emits CONFIRM when it has decided two
                # presses were a double-press, and while it is making that
                # decision it stops scanning the pins — so one of the two
                # presses may never have reached us as a RAW:3. Treat CONFIRM
                # as proof that two presses happened, otherwise a user who taps
                # quickly could press four or five times and never reach three.
                presses = max(presses, 2)
            else:
                continue

            last_press = now
            logger.info(f"Stop button press {presses} of {press_limit}")
            if presses >= press_limit:
                stopped.set()
                return

    watcher = threading.Thread(target=_watch, daemon=True)
    watcher.start()

    def _cancel():
        finished.set()
        watcher.join(timeout=1)

    return stopped.is_set, _cancel


def _settle_button_input():
    """Let the Pico finish classifying the mode-selection press.

    Buttons 1 and 2 are Morse symbols. The firmware emits their decoded
    LETTER message after the letter gap, even when the raw press already
    selected a menu item. If voice/live input starts immediately, that late
    message can be mistaken for the next input mode's data. Wait out that
    classification window and discard only the stale messages before opening
    the microphone or live interpreter.
    """
    if _morse_serial_singleton is None:
        return
    time.sleep(_BUTTON_LETTER_SETTLE_S)
    _drain_button_messages()


def _listen_until_stopped(lang: str = "en-IN", prompt: str | None = None):
    """Record for as long as the user needs, ending on three Button 3 presses.

    The 8-second phrase cap was cutting people off mid-question in every mode
    where they compose a sentence. Those modes now call this instead: the
    recording runs until the user signals they are done (or, with no buttons
    attached, until ENTER on a terminal / the safety backstop in voice.py).
    """
    if not _has("voice"):
        return None

    if _morse_serial_singleton is not None:
        try:
            _drain_button_messages()
        except Exception as e:
            logger.debug(f"Could not clear stale button presses before recording: {e}")

    if prompt:
        _speak(prompt)
    if _morse_serial_singleton is not None:
        stop_cue = ("Press button 3 when done." if _STOP_PRESSES == 1
                    else f"Press button 3 {_STOP_PRESSES} times when done.")
        _speak(stop_cue, block=True)
    elif _STDIN_IS_TTY:
        _speak("Press Enter when done.", block=True)

    # Let the speaker finish before the microphone opens — otherwise the device
    # records its own prompt and tries to answer it.
    if _has("tts"):
        try:
            _modules["tts"].wait_until_idle(timeout=15)
        except Exception as e:
            logger.debug(f"Could not wait for TTS to drain: {e}")

    # Do not start the recording watcher until the selection prompt and all
    # delayed Morse classification messages are finished. This keeps a
    # Button-1/3 mode selection from becoming input for the new voice mode.
    _settle_button_input()
    _play_earcon("ready")
    stop_check, cancel = _button3_stop_signal()

    try:
        options = dict(stop_check=stop_check, manual_stop=True)
        controller = globals().get("_live_ai_controller")
        if controller is not None:
            options.update(cancel_check=controller.router.requested.is_set,
                           process_fn=controller.process_cancellable)
        return _modules["voice"].listen(lang, **options)
    except Exception as e:
        logger.warning(f"Voice capture error: {e}")
        return None
    finally:
        cancel()


def _speak_voice_failure(default: str = "I didn't catch that. Please try again."):
    """Explain the most recent listen() failure in the user's own words."""
    reason = None
    if _has("voice"):
        try:
            reason = _modules["voice"].get_last_error()
        except Exception:
            reason = None
    _play_earcon("error")
    _speak(reason or default)


# ── HEADLESS-SAFE INPUT ─────────────────────────────────────
# The production device is a headless Pi with no keyboard: stdin is not a TTY
# and input() either blocks forever or raises. Several modes used to call
# input() directly as a "fallback", which on real hardware meant the device
# hung with no way out. Every keyboard read now goes through this guard.
_STDIN_IS_TTY = sys.stdin is not None and sys.stdin.isatty()


def _keyboard_input(prompt: str = "", default=None):
    """Read a line from the keyboard, or return `default` when there is no TTY."""
    if not _STDIN_IS_TTY:
        logger.debug(f"Keyboard input skipped (no TTY): {prompt!r}")
        return default
    try:
        return input(prompt).strip()
    except (EOFError, KeyboardInterrupt):
        return default

# ── MODE HANDLERS ───────────────────────────────────────────

def _speak_ocr_document(text):
    """Let Button 3 pause OCR playback for a skip confirmation."""
    from modules import confidential_mode

    serial = _morse_serial_singleton
    skip_requested = False

    def check_skip():
        nonlocal skip_requested
        if not skip_requested:
            button = serial.wait_for_raw_button(timeout=0.01)
            skip_requested = str(button) == "3"
        return skip_requested

    def prepare_playback():
        _drain_button_messages()
        _speak("Press button 3 to skip.", block=True)

    def confirm_skip():
        nonlocal skip_requested
        response = _select_with_buttons(
            ("1", "2"),
            "Skip the remaining reading? Button 1 yes, button 2 continue.",
        )
        skip_requested = False
        _drain_button_messages()
        return response == "1"

    choose_output = None
    if _has("tts"):
        tts_mod = _modules.get("tts")
        earphone_fn = getattr(tts_mod, "connected_earphone_device", None)
        if callable(earphone_fn) and earphone_fn():
            choose_output = lambda: "PRIVATE"
        elif not getattr(tts_mod, "IS_MACOS", True):
            avail_fn = getattr(tts_mod, "_alsa_playback_devices", None)
            if callable(avail_fn) and avail_fn():
                choose_output = lambda: "NORMAL"

    return confidential_mode.speak_document_with_privacy_check(
        text, "eng", serial, speak_fn=_speak,
        choose_output=choose_output,
        stop_check=check_skip if serial is not None else None,
        before_play=prepare_playback if serial is not None else None,
        on_interrupt=confirm_skip if serial is not None else None,
    )


def mode_ocr_scan():
    """Mode 1: OCR Scan → AI → TTS"""
    logger.info("Mode 1: OCR Scan")

    if not _has("ocr"):
        _speak("OCR module is not available.")
        return

    # UPDATED FOR NEW ocr.py: open_camera() now returns a single bool
    # (camera handling is fully internal to ocr.py's CameraManager
    # singleton) instead of a (cap, cam_type) tuple.
    if not _modules["ocr"].open_camera():
        _speak("Camera not available.")
        return

    try:
        _drain_button_messages()
        capture_requested = threading.Event()
        stop_check, stop_watcher = _button3_stop_signal(capture_event=capture_requested)
        try:
            if stop_check is not None:
                cancel_cue = ("Press button 3 to cancel." if _STOP_PRESSES == 1
                              else f"Press button 3 {_STOP_PRESSES} times to cancel.")
                _speak(cancel_cue, block=True)
            def guidance_speak(message, stop_check=None):
                # Wait for each short prompt; the preview reader keeps only
                # the newest image while speech plays. A capture request can
                # interrupt guidance without cancelling the OCR operation.
                if not _has("tts"):
                    return _speak(message, block=True)
                try:
                    return _speak(message, block=True, stop_check=stop_check)
                except _modules["tts"].SpeechCancelled:
                    if stop_check is None or not stop_check():
                        raise
            text = _modules["ocr"].scan_and_read(
                lang='eng', speak_fn=guidance_speak, stop_check=stop_check,
                capture_check=capture_requested.is_set)
            if stop_check and stop_check():
                text = "OCR scan cancelled."
        except KeyboardInterrupt:
            text = "OCR scan cancelled."
        except Exception:
            logger.exception("Guided OCR capture failed")
            text = "OCR guidance unavailable. Please check the camera and try again."
        finally:
            stop_watcher()
        if text and text.startswith(("OCR scan cancelled", "OCR guidance unavailable", "OCR positioning timed out")):
            _speak(text)
            return

        # UPDATED: the old check ("Could not" / capital-E "Error") never
        # matched any of the new ocr.py's real failure/status strings, so
        # a genuine failure slipped through silently and got spoken as if
        # it were scanned content. This now matches what ocr.py actually
        # returns on failure:
        #   "Camera not available. Please check the ribbon cable connection."
        #   "Image capture failed. Please try again."
        #   "Image processing error."
        #   "OCR unavailable: ..."
        #   "No text detected in the image."
        #   "OCR error: ..."
        failure_markers = (
            "camera not available.", "image capture failed.", "image processing error.",
            "ocr unavailable:", "ocr error:",
        )
        if (not text or text.lower().startswith(failure_markers)
                or text.strip().lower() == "no text detected in the image."):
            if text and text.lower().startswith(("ocr unavailable", "ocr error")):
                _speak("The reader could not complete processing. Returning to the menu.")
            else:
                _speak("I could not read the text clearly. Keep the page flat, or brighten the phone "
                       "screen and tilt it away from reflections. Select scan to try again.")
            return

        # The page is processed before asking where to hear this result.
        try:
            document_mode = _speak_ocr_document(text)
            if document_mode not in ("PRIVATE", "NORMAL"):
                return
        except Exception as e:
            # Never leak recognized document text to the public speaker when
            # privacy routing fails.  The user can safely retry after checking
            # the earphones/audio devices.
            logger.error(f"OCR result playback failed: {e}")
            _speak(
                "I read the page, but the selected audio output is unavailable. "
                "The document was not spoken. Please check the audio devices "
                "and try again."
            )
            return

        logger.info("OCR completed (%s characters).", len(text))

        # The selector drains before speaking, preserves presses during the
        # prompt, and starts the full response window after speech completes.
        while True:
            response = _select_with_buttons(
                ("1", "2", "3"),
                "Would you like an explanation? Button 1 yes, 2 no, 3 repeat.",
            )
            if response == "3":
                try:
                    document_mode = _speak_ocr_document(text)
                    if document_mode not in ("PRIVATE", "NORMAL"):
                        return
                except Exception as e:
                    logger.error(f"OCR result playback failed: {e}")
                    _speak(
                        "I read the page, but the selected audio output is unavailable. "
                        "The document was not spoken. Please check the audio devices "
                        "and try again."
                    )
                    return
                continue
            break
        if response == "1":
            _speak("Analyzing...")
            if _has("ai_query"):
                answer = _ask_ai_cancellable(
                    "Explain this in simple terms for a visually impaired student:",
                    context=text, speak_fn=_speak, flush_fn=_flush_speech)
                _deliver_result(answer)
            else:
                _speak("AI module is not available.")

        # Index after the question flow so skipping playback cannot leave the
        # user waiting for embeddings before hearing the explanation prompt.
        if (current_policy().allow_persistence
                and _has("ai_query") and hasattr(_modules["ai_query"], "index_text_in_rag")):
            if _modules["ai_query"].index_text_in_rag(text):
                logger.info("OCR text indexed into RAG vector store.")

    finally:
        # UPDATED FOR NEW ocr.py: release_camera() takes no arguments and
        # needs no cam_type branching — ocr.py's CameraManager tracks its
        # own camera type internally (rpicam vs usb) and releases whichever
        # one is active. The old cap.release()/cap.stop() branching is gone
        # because main.py no longer holds a cap/cam_type reference at all.
        _modules["ocr"].release_camera()
        if _has("privacy"):
            try:
                _modules["privacy"].reset_to_normal()
            except Exception:
                pass

def _morse_type_sentence(intro_message, timeout=90):
    """
    Shared helper: types a full sentence via the real Pico W buttons,
    speaking live feedback after every letter and every finished word
    (FIX — previously a blind user got zero feedback until the entire
    sentence was done, with no way to know a button press even
    registered). Falls back to keyboard typing if no Pico W is present.

    Button behaviour while typing (unchanged, just documented clearly):
    - dot/dash on Buttons 1/2  -> builds up the current letter
    - single press Button 3    -> finishes the letter, adds a space,
                                    keeps typing (does NOT send yet)
    - double press Button 3    -> finished — send the whole sentence
    - long press Button 3      -> backspace (deletes the last letter)

    Returns the typed sentence (str), or "" if nothing was typed.
    """
    if _morse_serial_singleton is not None:
        _speak(intro_message, block=True)
        _speak("Button 3: 1 press space, 2 send, hold delete.", block=True)
        _drain_button_messages()

        def _on_update(event, letter, current_text):
            if event == "letter":
                _speak(letter)
            elif event == "space":
                last_word = current_text.strip().split(" ")[-1] if current_text.strip() else ""
                if last_word:
                    _speak(f"word: {last_word}")
            elif event == "backspace":
                _speak("deleted")

        try:
            text = _morse_serial_singleton.type_word(timeout=timeout, on_update=_on_update).strip()
        except Exception as e:
            logger.error(f"Morse serial read error: {e}")
            text = ""
        if text:
            _speak(f"Full sentence: {text}")
        return text
    else:
        _speak(intro_message + " Type it, then press Enter.")
        try:
            text = _keyboard_input("Type: ", default="")
            if text is None:
                return ""
        except EOFError:
            return ""

        # Simple Morse decode if input looks like Morse (keyboard fallback path)
        if text and all(c in '.- /' for c in text):
            words = text.split(' / ') if ' / ' in text else text.split('  ')
            decoded = []
            morse_mod = _modules.get("morse")
            for word in words:
                for letter in word.strip().split(' '):
                    if letter:
                        decoded.append(morse_mod.MORSE_CODE_DICT.get(letter, '?'))
                decoded.append(' ')
            text = ''.join(decoded).strip()
            _speak(f"You typed: {text}")
        return text


def mode_morse_type():
    """Mode 2: Type a question via buttons (with live feedback) → AI → TTS"""
    logger.info("Mode 2: Morse Type")

    question = _morse_type_sentence("Type your question on the buttons.")
    if not question:
        _speak("No question received.")
        return

    _speak("Thinking...")
    if _has("ai_query"):
        answer = _ask_ai_cancellable(
            question, speak_fn=_speak, flush_fn=_flush_speech
        )
        _deliver_result(answer)
    else:
        _speak("AI module is not available.")

def _speak_voice_answer(answer):
    """Read an answer; return True when Button 1 requests an early follow-up."""

    serial = _morse_serial_singleton
    interrupted = False

    def follow_up_requested():
        nonlocal interrupted
        if interrupted:
            return True
        try:
            button = serial.wait_for_raw_button(timeout=0.01)
        except Exception as e:
            logger.debug("Could not read the answer interrupt button: %s", type(e).__name__)
            return False
        if str(button) == "1":
            interrupted = True
        return interrupted

    # Select the output after processing. Clear the selection press before
    # arming Button 1 as a playback interrupt for the next question.
    try:
        _deliver_result(answer, stop_check=follow_up_requested if serial is not None else None,
                        before_play=_drain_button_messages)
    except Exception:
        if not interrupted:
            raise
    if interrupted:
        logger.info("Voice answer interrupted by Button 1 for a follow-up.")
    return interrupted


def mode_voice_ask():
    """Mode 3 (Voice): spoken questions with auto-math and conversational follow-ups."""
    logger.info("Mode 3: Voice Ask")

    if not _has("voice"):
        _speak("Voice recognition is not available.")
        return

    if not _has("ai_query"):
        _speak("AI module is not available.")
        return

    # Each answer gets a fresh output choice. Prompts remain on the speaker.
    conversation = ""
    while True:
        prompt = ("Ask your follow-up question now." if conversation
                  else "Voice mode. Ask your question now.")
        question = _listen_until_stopped("en-IN", prompt=prompt)
        if not question:
            _speak_voice_failure()
            return

        _speak(f"You asked: {question}")
        logger.info("Voice question captured (%s characters).", len(question))

        math_mod = globals().get("_modules", {}).get("mathsolver")
        math_handled = False
        answer = None
        if _has("mathsolver") and math_mod is not None:
            math_result = math_mod.solve(question)
            if math_result.ok:
                logger.info(f"Ask assistant solved math locally: kind={math_result.kind}, exact={math_result.exact}")
                answer = math_result.spoken
                math_handled = True
            elif math_result.error_code != "UNSUPPORTED":
                logger.warning(f"Local math rejected input: {math_result.error_code}")
                answer = math_result.spoken
                math_handled = True

        if not math_handled:
            _speak("Thinking...")
            options = {"detailed": True}
            if conversation:
                options["context"] = (
                    "Previous conversation from this Voice Ask session. Use it to "
                    "understand follow-up references and answer the current question.\n\n"
                    + conversation
                )
            answer = _ask_ai_cancellable(question, **options)
            if not answer:
                return

        while True:
            interrupted = _speak_voice_answer(answer)
            if interrupted:
                break
            choice = _select_with_buttons(
                ("1", "2", "3"),
                "Button 1 follow-up, 2 menu, 3 repeat.",
            )
            if choice == "3":
                continue
            if choice != "1":
                _speak("Returning to the main menu.")
                return
            break

        answer_label = "Assistant (playback interrupted)" if interrupted else "Assistant"
        conversation = (
            conversation + f"\nUser: {question[:1500]}\n{answer_label}: {answer[:3500]}\n"
        )[-5500:]


def _ask_with_morse():
    """Handle Morse-typed questions in Ask Assistant with auto-math and AI Q&A."""
    question = _morse_type_sentence("Type your question on the buttons.")
    if not question:
        _speak("No question received.")
        return

    math_mod = _modules.get("mathsolver")
    if _has("mathsolver") and math_mod is not None:
        math_result = math_mod.solve(question)
        if math_result.ok:
            logger.info(f"Ask assistant (Morse) solved math locally: kind={math_result.kind}, exact={math_result.exact}")
            _deliver_result(math_result.spoken)
            return
        if math_result.error_code != "UNSUPPORTED":
            logger.warning(f"Local math rejected Morse input: {math_result.error_code}")
            _speak(math_result.spoken)
            return

    _speak("Thinking...")
    if _has("ai_query"):
        answer = _ask_ai_cancellable(
            question, speak_fn=_speak, flush_fn=_flush_speech
        )
        _deliver_result(answer)
    else:
        _speak("AI module is not available.")


def mode_ask_assistant():
    """Mode 3: Ask Assistant — choose Voice (Q&A + auto math) or Morse."""
    logger.info("Mode 3: Ask Assistant")
    method = _select_with_buttons(
        ("1", "2"),
        "Ask assistant. Button 1 voice, button 2 Morse.",
    )
    if method == "1":
        return mode_voice_ask()
    if method == "2":
        return _ask_with_morse()
    _speak("No input method selected. Returning to the main menu.")

def _decode_morse_input(morse_text: str) -> str:
    """Decode a Morse code string (e.g. '.... . .-.. .-.. --- / .-- --- .-. .-.. -..') to English."""
    morse_mod = _modules.get("morse")
    if not morse_mod:
        return ""

    morse_dict = morse_mod.MORSE_CODE_DICT
    decoded = []

    # Words are separated by ' / ' or triple space '   '
    words = morse_text.split(' / ') if ' / ' in morse_text else morse_text.split('   ')
    for word in words:
        letters = word.strip().split(' ')
        for letter_code in letters:
            letter_code = letter_code.strip()
            if letter_code:
                decoded.append(morse_dict.get(letter_code, '?'))
        decoded.append(' ')

    return ''.join(decoded).strip()


# ── BUTTON-ONLY MENU SELECTION ──────────────────────────────
# Mode 4 answers its menus with the three physical buttons and nothing else.
# It used to try the buttons, then open the microphone and transcribe a spoken
# answer, then read the keyboard. On the real device that meant every menu sat
# through a recording and a speech-to-text round trip — the lag the buttons
# were there to avoid.
#
# Timing note: the Pico flushes its Morse buffer into a LETTER message
# LETTER_GAP_MS (1500 ms) after the last symbol, so a button pressed to answer
# a menu ALSO arrives a moment later as a stray letter. Menus therefore drop
# whatever is already queued before they read, and Morse typing waits for that
# gap to pass so a word never starts with a phantom letter.
_BUTTON_CHOICE_TIMEOUT_S = float(_settings.get("button_choice_timeout_seconds", 15.0))
_BUTTON_DOUBLE_WINDOW_S = float(_settings.get("button_double_press_seconds", 2.0))
_BUTTON_LETTER_SETTLE_S = 1.8          # must exceed the Pico's LETTER_GAP_MS


def _drain_button_messages():
    """Drop button traffic that arrived before this menu started listening.

    Without this, the press that entered a mode is still sitting in the queue
    and instantly answers the next question — the same failure the stdin drain
    fixes for the keyboard.
    """
    serial = _morse_serial_singleton
    if serial is None:
        return
    try:
        while serial.get_message(timeout=0.02) is not None:
            pass
    except Exception as e:
        logger.debug(f"Could not drain the button queue: {e}")


def _button_choice(valid: tuple, timeout: float = None, double: str = None,
                   drain: bool = True) -> str | None:
    """One menu answer from the physical buttons. No microphone, no keyboard.

    Returns "1"/"2"/"3", or `double` repeated (e.g. "22") when that button is
    pressed twice within _BUTTON_DOUBLE_WINDOW_S, or None if nothing was
    pressed in time.
    """
    serial = _morse_serial_singleton
    if serial is None:
        return None

    if drain:
        _drain_button_messages()
    deadline = time.time() + (_BUTTON_CHOICE_TIMEOUT_S if timeout is None else timeout)

    while True:
        remaining = deadline - time.time()
        if remaining <= 0:
            return None
        try:
            pressed = serial.wait_for_raw_button(timeout=remaining)
        except Exception as e:
            logger.warning(f"Button read failed: {e}")
            return None
        if pressed is None:
            return None

        key = str(pressed)
        if key not in valid:
            continue                    # a button this menu does not use

        if double and key == double:
            # A single press only means what it says once the window for a
            # second press has passed, so resolve that before returning.
            try:
                again = serial.wait_for_raw_button(timeout=_BUTTON_DOUBLE_WINDOW_S)
            except Exception:
                again = None
            if again is not None and str(again) == double:
                return double * 2
            if again is not None:
                logger.debug(f"Ignored button {again} inside the double-press window.")
        return key


def _select_with_buttons(valid: tuple, prompt: str,
                         double: str = None) -> str | None:
    """Speak a menu, then take the answer from the buttons.

    The prompt is spoken with block=True so the answer window does not start
    counting down while the options are still being read out.

    Stale presses are dropped BEFORE the prompt rather than after it. Draining
    afterwards would also throw away a press made while the menu was being
    spoken, forcing anyone who already knows the menu to press twice; draining
    first still removes the press that entered this mode, which is the one that
    would otherwise answer the question by itself.
    """
    _drain_button_messages()
    _speak(prompt, block=True)

    if _morse_serial_singleton is not None:
        return _button_choice(valid, double=double, drain=False)

    # No Pico attached at all — laptop simulation, per CLAUDE.md. This is never
    # reached on the device, where the buttons are the only selector; on a
    # headless Pi with no TTY _keyboard_input() returns the default and the
    # caller cancels cleanly.
    logger.info("No Pico W connected — button menu falling back to the keyboard.")
    typed = _keyboard_input("Choice: ", default=None)
    if not typed:
        return None
    typed = typed.strip()
    if double and typed == double * 2:
        return double * 2
    return typed if typed in valid else None


def _translation_speak(buttons, text, **kwargs):
    buttons.check_exit()
    try:
        return _speak(text, stop_check=buttons.exited.is_set, **kwargs)
    finally:
        # TTS raises SpeechCancelled when stop_check fires. Convert that to
        # the session's exit request instead of reporting a runtime failure.
        buttons.check_exit()


def _translation_prepare(buttons):
    if buttons.serial is not None:
        # Let firmware finish the preceding menu press's decoded letter.
        time.sleep(_BUTTON_LETTER_SETTLE_S)
    buttons.clear()


def _translation_choice(buttons, prompt, valid=("1", "2", "3")):
    _translation_prepare(buttons)
    _translation_speak(buttons, prompt, block=True)
    if buttons.serial is None:
        while True:
            choice = _keyboard_input("Choice (333=main menu): ", default=None)
            if choice is None:
                return None
            choice = choice.strip()
            if choice == "333":
                buttons.exited.set()
                buttons.check_exit()
            if choice in valid:
                return choice
            _translation_speak(buttons, "Please choose one of the announced options.", block=True)
    while True:
        choice = buttons.wait_for_raw_button(timeout=_BUTTON_CHOICE_TIMEOUT_S)
        if choice is None:
            # Stay in Translate while waiting; only the exit gesture leaves it.
            _translation_speak(buttons, "Choose an option, or press button 3 three times to exit.", block=True)
        elif str(choice) in valid:
            return str(choice)


def _translation_process(buttons, operation):
    from modules.processing_feedback import run_with_feedback, ProcessingCancelled
    try:
        result = run_with_feedback(operation,
                                   lambda text: _translation_speak(buttons, text),
                                   buttons.exited.is_set)
        buttons.check_exit()
        return result
    except ProcessingCancelled:
        buttons.check_exit()
    except TimeoutError:
        _translation_speak(buttons, "Processing timed out. Please try again.", block=True)


def _translation_listen(buttons, lang, prompt=None):
    _translation_prepare(buttons)
    _translation_speak(buttons, prompt or "Speak your text now.", block=True)
    if buttons.serial is not None:
        _translation_speak(buttons,
            "Press button 3 once, then wait 5 seconds when done. "
            "Triple-press button 3 to exit.", block=True)
    else:
        _translation_speak(buttons, "Press Enter when done.", block=True)
    # Button 3's single action is delayed, so it cannot submit a recording
    # before the user has finished the three-click exit gesture.
    try:
        return _modules["voice"].listen(
            lang, stop_check=buttons.recording_stopped if buttons.serial is not None else None,
            manual_stop=True, cancel_check=buttons.exited.is_set,
            process_fn=lambda operation: _translation_process(buttons, operation))
    except Exception as error:
        buttons.check_exit()
        logger.warning("Translation voice capture failed (%s).", type(error).__name__)
        return None
    finally:
        buttons.check_exit()


def mode_translate():
    """Keep Mode 4 open until its three-click exit gesture is requested."""
    from modules.translation_controls import TranslationButtons, TranslationExited
    logger.info("Mode 4: Translate")
    if not _has("translator"):
        _speak("Translation module is not available.")
        return

    with TranslationButtons(_morse_serial_singleton) as buttons:
        try:
            while True:
                print("\n[Mode 4 — Translate]  1=Single translation  2=Live translation  333=Main menu")
                choice = _translation_choice(buttons,
                    "Translation mode. Button 1 single, button 2 live. "
                    "Triple-press button 3 to exit.",
                    valid=("1", "2"))
                input_method = {"1": "voice", "2": "live"}.get(choice)
                if input_method is None:
                    # A terminal EOF cannot be retried usefully.
                    return
                while True:
                    _translate_once(input_method, buttons)
                    buttons.check_exit()
                    repeat = _translation_choice(buttons,
                        "Would you like another translation? "
                        "Button 1 yes, button 2 switch mode.",
                        valid=("1", "2"))
                    if repeat != "1":
                        break
        except TranslationExited:
            _flush_speech()
            _speak("Leaving translation. Returning to the main menu.", block=True)


def _translate_once(input_method, buttons):
    """Run one translation attempt without leaving the Mode 4 session."""
    # Use the session's single serial consumer for every stage, including
    # privacy choices and Morse entry; no competing button watchers run here.
    def speak(text, **kwargs):
        return _translation_speak(buttons, text, **kwargs)

    def choose(prompt):
        return _translation_choice(buttons, prompt)

    serial = buttons if buttons.serial is not None else None

    # ── REAL-TIME LIVE CONVERSATION OPTION ──────────────────────────────
    if input_method == "live":
        if not _has("live_translator"):
            speak("Real-time live translation module is not available.")
            return

        print("\n[Live Translation] Select Language Pair:")
        print("  Button 1 → English <-> Gujarati")
        print("  Button 2 → English <-> Hindi")
        print("  Button 3 → Hindi <-> Gujarati")
        pair_choice = choose(
            "Live pair. Button 1 English Gujarati, "
            "2 English Hindi, 3 Hindi Gujarati."
        )
        if pair_choice not in ("1", "2", "3"):
            speak("No language pair selected. Live translation cancelled.")
            return

        pair, pair_name = {
            "1": ("en-gu", "English and Gujarati"),
            "2": ("en-hi", "English and Hindi"),
            "3": ("hi-gu", "Hindi and Gujarati"),
        }[pair_choice]

        speak(
            f"Connecting {pair_name}. Triple-press button 3 or press Enter to stop.",
            block=True
        )

        _translation_prepare(buttons)
        live_mod = _modules["live_translator"]
        try:
            interpreter = live_mod.LiveTranslator(lang_pair=pair)
            interpreter.run_live(
                stop_check=buttons.exited.is_set,
                status_fn=lambda message: speak(message, block=True),
            )
        except Exception as e:
            buttons.check_exit()
            logger.error("Live translation runtime error (%s).", type(e).__name__)
            if isinstance(e, getattr(live_mod, "LiveTranslationError", ())):
                speak(str(e), block=True)
            else:
                speak("Live translation could not start. Check the live audio setup and internet connection.", block=True)
        speak("Live conversation ended.")
        return

    languages = {
        "1": ("en", "English"),
        "2": ("hi", "Hindi"),
        "3": ("gu", "Gujarati"),
    }
    language_names = {code: name for code, name in languages.values()}
    speech_langs = {
        "en": "en-IN",
        "hi": "hi-IN",
        "gu": "gu-IN",
    }

    def _choose_translation_direction() -> tuple[str, str] | None:
        print("\n  Source language: 1=English, 2=Hindi, 3=Gujarati")
        source_choice = choose(
            "Choose the source language. Button 1 English, 2 Hindi, 3 Gujarati."
        )
        if source_choice not in languages:
            return None

        src, source_name = languages[source_choice]
        speak(f"Source language: {source_name}.", block=True)
        print("  Target language: 1=English, 2=Hindi, 3=Gujarati")
        target_choice = choose(
            "Target language. Button 1 English, 2 Hindi, 3 Gujarati."
        )
        if target_choice not in languages:
            return None

        dest, target_name = languages[target_choice]
        if src == dest:
            speak(
                "Source and target cannot be the same. Translation cancelled."
            )
            return None
        speak(f"Target language: {target_name}.", block=True)
        return src, dest

    # ── STEP 2: Get the source text ───────────────────────────────────────
    text = None
    direction_choice = None

    if input_method == "morse":
        # ── Morse code via Pico W buttons ──
        if serial is None and not _has("morse"):
            speak("Morse input is not available. Please choose voice input instead.")
            return

        # Remove the selection's delayed Morse letter before asking for text.
        # Draining after this prompt used to discard text entered during it.
        _translation_prepare(buttons)
        speak(
            "Morse input mode. "
            "Tap Button 1 for dot and Button 2 for dash. "
            "Pause 1.5 seconds to finish a letter. "
            "Double-press button 3, then wait five seconds to send your text. "
            "Press button 3 three times to leave translation.",
            block=True
        )

        # Use MorseSerial if Pico W is connected, else fall back to keyboard Morse
        if serial is not None:
            try:
                typed = serial.type_word(timeout=60)
                text = typed.strip() if typed else None
            except Exception as e:
                buttons.check_exit()
                logger.warning(f"Morse serial read failed: {e}")
                text = None
        else:
            # Keyboard Morse fallback
            print("\nMorse Code keyboard entry:")
            print("  Letters: separate with space  (e.g. .... .)")
            print("  Words:   separate with  /     (e.g. .... . / .-- --- .-. .-.. -..)\n")
            raw_morse = _keyboard_input("Morse: ", default=None)
            if raw_morse is None:
                speak("No input received.")
                return
            if not raw_morse:
                speak("No Morse code entered.")
                return
            if not all(c in ".- / " for c in raw_morse):
                speak("That does not look like Morse code. Use dots, dashes, spaces and slashes only.")
                return
            text = _decode_morse_input(raw_morse)

        if not text or text.replace("?", "").strip() == "":
            speak("Could not decode the Morse input. Please try again.")
            return

        # Do not read the captured text over the public speaker before the
        # user has chosen a privacy route. The decoded content may be private.
        speak("Morse text decoded.")
        logger.info("Translate — Morse input decoded successfully.")

    elif input_method == "voice":
        # ── Voice / microphone ──
        if not _has("voice"):
            speak("Voice input is not available. Please choose Morse input instead.")
            return

        # Voice recognition needs the source language before recording starts.
        # The old order captured every translation voice input as English, so
        # Hindi/Gujarati speech could be recorded cleanly and still transcribe
        # as nonsense.
        direction_choice = _choose_translation_direction()
        if direction_choice is None:
            speak("No valid direction selected. Translation cancelled.")
            return

        src, _dest = direction_choice
        listen_lang = speech_langs.get(src, "en-IN")
        text = _translation_listen(buttons, listen_lang, prompt="Speak your text now.")
        if not text:
            _speak_voice_failure("I did not catch anything. Please try again.")
            return
        # The privacy choice happens below. Echoing the recognised sentence
        # here could expose confidential text through the main speaker.
        speak("Voice input captured.")

    # Reaching here means text is valid
    if not text:
        speak("No text to translate.")
        return

    # ── STEP 3: Choose translation direction ──────────────────────────────
    if direction_choice is None:
        direction_choice = _choose_translation_direction()

    if direction_choice is None:
        speak("No valid direction selected. Translation cancelled.")
        return

    src, dest = direction_choice
    if input_method == "morse" and src != "en":
        speak(
            "Morse input currently supports English source text only. "
            "Please select English as the source or use voice input."
        )
        return
    label = f"{language_names[src]} to {language_names[dest]}"

    # Processing is independent of the output chosen after the result exists.
    speak(f"Translating. {label}.")
    translator = _modules["translator"]
    try:
        result = _translation_process(buttons, lambda: translator.translate_ex(
            text, from_lang=src, to_lang=dest, privacy=current_policy().private))
    except Exception as error:
        buttons.check_exit()
        logger.error("Translation error (%s).", type(error).__name__)
        speak("Translation failed. Please try again.")
        return

    if result is None:
        return
    if not result.text:
        speak("Translation returned an empty result.")
        return

    if not result.translated:
        speak("Translation could not produce a result. "
              "You can choose where to hear your original text.", block=True)

    def choose_output():
        choice = _translation_choice(buttons,
            "Your result is ready. Button 1 earphones, button 2 speaker.",
            valid=("1", "2"))
        return {"1": "PRIVATE", "2": "NORMAL"}.get(choice)

    try:
        output = _deliver_result(
            result.text, translator.LANG_TO_TTS.get(result.lang, "eng"),
            serial=serial, choose_output=choose_output,
            stop_check=buttons.exited.is_set)
    finally:
        buttons.check_exit()
    if output == "PRIVATE":
        print("\n  [earphone result completed; text hidden]\n")
    elif output == "NORMAL":
        print(f"\n  {label}: {result.text}\n")
    logger.info("Translation [%s→%s] completed via %s; output=%s.",
                src, dest, result.source, output or "cancelled")

# A gesture never launches a mode on its own, and it is never confirmed with a
# second gesture either. Recognising one hand shape reliably is hard enough on
# a moving hand at an unknown distance; requiring two in a row multiplied the
# ways it could fail. Button 1 is the shutter instead: the user holds the pose,
# presses, and the pose under the shutter is the one that counts. A button
# press cannot be misread.
_GESTURE_ACTIONS = {
    "MODE_SCAN":     "O C R scan",
    "MODE_VOICE":    "voice question",
    "OBJECT_DETECT": "object detection",
    "GPS_CHECK":     "G P S",
}
_GESTURE_GUIDANCE = {
    "NO_HAND": "I cannot see a hand. Put your full hand in front of the camera.",
    "HAND_CROPPED": "Part of your hand is outside the picture. Move it toward the centre.",
    "MOVE_CLOSER": "Your hand is too far away. Move it closer to the camera.",
    "MOVE_LEFT": "Move your hand a little to your left.",
    "MOVE_RIGHT": "Move your hand a little to your right.",
    "READY": "I can see your hand, but the pose is not clear. Hold it still.",
}
_GESTURE_MAX_S = float(_settings.get("gesture_max_seconds", 180.0))


def _gesture_label(name: str) -> str:
    """Spoken name for a gesture the camera reported."""
    return _GESTURE_ACTIONS.get(name) or name.replace("_", " ").lower()


def mode_gesture():
    """Mode 5: Gesture control — hold the pose, press Button 1 to take it."""
    logger.info("Mode 5: Gesture")

    if not _has("gesture"):
        _speak("Gesture control is not available.")
        return

    buttons = _morse_serial_singleton is not None
    if not buttons and not _STDIN_IS_TTY:
        _speak("Gesture mode needs the Pico buttons or an attached keyboard.")
        return
    if buttons:
        _speak("Gesture mode. Palm O C R, 2 fingers voice, "
               "1 object, 3 G P S, fist exit. "
               "Button 1 select, 2 preview, 3 exit.", block=True)
        _drain_button_messages()
    else:
        _speak("Gesture mode. Palm O C R, 2 fingers voice, "
               "1 object, 3 G P S, fist exit. "
               "Enter select, 2 preview, 3 exit.", block=True)

    active_action = None
    camera_failed = False
    startup_failure = None

    def on_gesture(name):
        """Reports from the detector. Returning False releases the camera."""
        nonlocal active_action, camera_failed, startup_failure

        if name == "CAMERA_UNAVAILABLE":
            camera_failed = True
            return False
        if name in {"MEDIAPIPE_UNAVAILABLE", "HAND_MODEL_MISSING",
                    "BACKEND_UNAVAILABLE",
                    "FRAME_READ_FAILED"}:
            startup_failure = name
            return False

        # Button 2 — say what is in view without acting on it. A sighted user
        # can see whether their hand is framed; this is the equivalent.
        if name.startswith("PREVIEW:"):
            seen = name.split(":", 1)[1]
            if seen == "NONE":
                _speak("I cannot see a hand. Move it in front of the camera, "
                       "about one arm away.")
            elif seen in _GESTURE_ACTIONS:
                _speak(f"I can see {_GESTURE_ACTIONS[seen]}. "
                       "Press button 1 to start it.")
            else:
                _speak(f"I can see {_gesture_label(seen)}, "
                       "which is not one of the modes.")
            return True

        if name.startswith("PREVIEW_GUIDANCE:"):
            guidance = name.split(":", 1)[1]
            _speak(_GESTURE_GUIDANCE.get(
                guidance, "I cannot read the hand position yet."
            ))
            return True

        if name.startswith("NO_GESTURE"):
            guidance = name.split(":", 1)[1] if ":" in name else "READY"
            _speak(_GESTURE_GUIDANCE.get(
                guidance,
                "I could not read the hand shape. Hold it still and try again."
            ))
            return True

        if name == "STOP":
            active_action = "STOP"
            return False

        if name in _GESTURE_ACTIONS:
            active_action = name
            return False          # leave the loop so the camera is released

        _speak("That pose is not assigned. Use one, two, three, or four open "
               "fingers, or a closed fist.")
        return True

    running = True
    while running:
        # A fresh stop signal per pass, and a watcher that exits before any
        # sub-mode starts — otherwise it would still be consuming the button
        # presses that the OCR or voice mode is waiting for.
        stop_gesture = threading.Event()
        watcher_finished = threading.Event()
        deadline = time.time() + _GESTURE_MAX_S
        requests = []
        requests_lock = threading.Lock()

        def _post(request, requests=requests, requests_lock=requests_lock):
            with requests_lock:
                requests.append(request)

        def _capture_check(requests=requests, requests_lock=requests_lock):
            """Polled once per frame by the detector; None means keep watching."""
            with requests_lock:
                return requests.pop(0) if requests else None

        def _watch_for_input(stop_gesture=stop_gesture,
                             watcher_finished=watcher_finished,
                             deadline=deadline):
            """Button 1 shutter, Button 2 preview, Button 3 leave."""
            while not stop_gesture.is_set() and not watcher_finished.is_set():
                if time.time() > deadline:
                    logger.info("Gesture mode hit its time limit.")
                    stop_gesture.set()
                    return

                if buttons:
                    try:
                        pressed = _morse_serial_singleton.wait_for_raw_button(timeout=0.5)
                    except LiveAIRequested:
                        stop_gesture.set()
                        return
                    except Exception as e:
                        logger.debug(f"Button read error in gesture watcher: {e}")
                        continue
                    if pressed is None:
                        continue
                    if str(pressed) == "1":
                        _post("capture")
                    elif str(pressed) == "2":
                        _post("preview")
                    elif str(pressed) == "3":
                        stop_gesture.set()
                        return
                    continue

                if _STDIN_IS_TTY:
                    import select as _select
                    if _select.select([sys.stdin], [], [], 0.5)[0]:
                        typed = sys.stdin.readline().strip()
                        if typed == "3":
                            stop_gesture.set()
                            return
                        _post("preview" if typed == "2" else "capture")
                else:
                    time.sleep(0.5)

        watcher = threading.Thread(target=_watch_for_input, daemon=True)
        watcher.start()
        try:
            _modules["gesture"].detect_gesture(callback_fn=on_gesture,
                                               stop_event=stop_gesture,
                                               capture_check=_capture_check)
        except Exception as e:
            logger.error(f"Gesture detection failed: {e}")
            _speak("Gesture control stopped because of an error.")
            active_action = None
        finally:
            watcher_finished.set()
            watcher.join(timeout=1.5)

        if camera_failed:
            _speak("I cannot read the gesture camera. Check the USB camera or "
                   "Camera Module 3, then try again.")
            return

        if startup_failure:
            if startup_failure == "MEDIAPIPE_UNAVAILABLE":
                _speak("Gesture control needs MediaPipe, but it is not installed.")
            elif startup_failure == "HAND_MODEL_MISSING":
                _speak("The gesture hand model is not installed. Run the gesture "
                       "preparation script, then try again.")
            elif startup_failure == "BACKEND_UNAVAILABLE":
                _speak("No compatible MediaPipe hand model is available.")
            else:
                _speak("The gesture camera stopped returning images.")
            return

        if active_action == "STOP":
            _speak("Leaving gesture mode.")
            return

        if active_action in _GESTURE_ACTIONS:
            action = active_action
            active_action = None
            _speak(f"Starting {_GESTURE_ACTIONS[action]}.")
            run_mode({"MODE_SCAN": "1", "MODE_VOICE": "3",
                      "OBJECT_DETECT": "6", "GPS_CHECK": "7"}[action])
            _speak("Back in gesture mode.")
        else:
            running = False

def _object_detection_stop_requested(pressed) -> bool:
    """Only the dedicated cancel button may stop a running detector."""
    return pressed is not None and str(pressed) == "3"


def mode_object_detection():
    """Mode 6: Object detection"""
    logger.info("Mode 6: Object Detection")

    if not _has("objdetect"):
        _speak("Object detection is not available.")
        return

    # EXIT PATH (FIX): the old version told the user to "press Q", but Q is only
    # read inside the OpenCV display window — and object_detection_display is
    # false on the headless production device, so the loop never checked for it.
    # With no max_frames and no stop signal, entering this mode trapped the
    # device until Ctrl+C killed the whole application. There is now a real
    # stop signal: Button 3 on the Pico W, Enter on a keyboard,
    # or an automatic time limit.
    _speak("Preparing object detection.", block=True)
    try:
        prepare = getattr(_modules["objdetect"], "prepare_model", None)
        if prepare is not None:
            prepare()
    except Exception as e:
        logger.error(f"Object detection setup error: {e}")
        code = getattr(e, "code", "")
        if code == "MODEL_MISSING":
            _speak("The object detection model is not installed. Please run the "
                   "object detection preparation script while online.", block=True)
        else:
            _speak("The object detection model could not be loaded.", block=True)
        return

    if _morse_serial_singleton is not None:
        _speak("Object detection ready. Button 3 to stop.", block=True)
        # Mode selection and model-loading traffic must never stop a newly
        # started detector. Only events arriving after this drain count.
        _drain_button_messages()
    else:
        _speak("Object detection ready. Enter to stop.", block=True)

    import time

    last_speak_time = 0
    last_spoken_text = None
    stop_detection = threading.Event()
    max_seconds = float(_settings.get("object_detection_max_seconds", 120))
    started_at = time.time()

    def _watch_for_stop():
        """Background: Button 3/Enter stops; other buttons are ignored."""
        while not stop_detection.is_set():
            if time.time() - started_at > max_seconds:
                stop_detection.set()
                return
            if _morse_serial_singleton is not None:
                try:
                    pressed = _morse_serial_singleton.wait_for_raw_button(timeout=0.5)
                    if _object_detection_stop_requested(pressed):
                        stop_detection.set()
                        return
                    continue
                except LiveAIRequested:
                    stop_detection.set()
                    return
                except Exception as e:
                    logger.debug(f"Button read error while stopping detection: {e}")
            if _STDIN_IS_TTY:
                import select as _select
                if _select.select([sys.stdin], [], [], 0.5)[0]:
                    sys.stdin.readline()
                    stop_detection.set()
                    return
            else:
                time.sleep(0.5)

    stop_watcher = threading.Thread(target=_watch_for_stop, daemon=True)
    stop_watcher.start()

    def detection_callback(text, detections):
        nonlocal last_speak_time, last_spoken_text
        now = time.time()
        # The detector has already applied multi-frame stability and selected a
        # short spatial description. Announce a changed scene immediately and
        # repeat an unchanged scene only occasionally.
        if detections and (text != last_spoken_text or now - last_speak_time > 5.0):
            _speak(text)
            last_speak_time = now
            last_spoken_text = text

        # Hard time limit so the mode can never run away, even if every
        # interactive stop path is unavailable.
        if now - started_at > max_seconds:
            stop_detection.set()

        return not stop_detection.is_set()

    try:
        _modules["objdetect"].run_detection(
            callback=detection_callback, stop_event=stop_detection
        )
    except Exception as e:
        logger.error(f"Object detection error: {e}")
        code = getattr(e, "code", "")
        if (code in {"CAMERA_READ_FAILED", "CAMERA_UNAVAILABLE"}
                or "camera" in str(e).lower()):
            _speak("I cannot read the object detection camera. Check the camera "
                   "connection and try again.")
        else:
            _speak("Object detection stopped because of an error.")
    finally:
        stop_detection.set()
        stop_watcher.join(timeout=1)
        _speak("Object detection stopped.")

def mode_gps():
    """Location and explicitly enabled route summaries; no concurrent mic owners."""
    if not _has("gps"):
        _speak("GPS is unavailable.")
        return
    choice = _select_with_buttons(("1", "2"),
        "G P S. Button 1 location, button 2 route.")
    try:
        if choice == "1":
            location = _modules["gps"].get_location()
            prefix = "Simulation location. " if location.get("simulated") else "GPS location. "
            _deliver_result(prefix + location['address'])
        elif choice == "2":
            if not _settings.get("navigation_enabled", False):
                _speak("Walking navigation is not validated and is disabled.", block=True)
                return
            destination = _listen_until_stopped("en-IN", prompt="Speak the destination.")
            if not destination:
                _speak_voice_failure()
                return
            confirmation = _select_with_buttons(("1", "2"),
                f"Route to {destination}. Button 1 confirm, button 2 cancel.")
            if confirmation == "1":
                _deliver_result(_modules["gps"].get_directions(destination))
    except Exception:
        logger.warning("GPS request could not finish.")
        _speak("No current GPS location is available. Move to an open area and try again.", block=True)


def mode_confidential_demo():
    """Mode 8: Stand-alone demo/test of Confidential Mode"""
    logger.info("Mode 8: Confidential Mode Demo")

    if not _has("privacy"):
        _speak("Confidential mode is not available.")
        return

    _speak("This is a test of result audio output selection.")
    _modules["privacy"].speak_with_privacy_check(
        "This is the confidential mode audio test.", "eng", _morse_serial_singleton
    )


# Math word problems typed in Morse use ordinary spelled-out words instead
# of symbols the buttons have no way to produce, e.g.:
#   "SQRT 16 PLUS 3 TIMES X SQUARE MINUS 5 EQUALS 0"
#   "MATRIX 2 BY 2 ROW1 1 2 ROW2 3 4 FIND DETERMINANT"
# The verified local solver parses these words and gives TTS-safe results.
# Only word problems outside its strict grammar use the clearly-labelled AI
# fallback. See CHANGES.md for why symbol input was not added to Morse.
MATH_SOLVER_PROMPT = (
    "Solve this word problem as a careful math tutor. Restate exactly how you "
    "interpreted the quantities before calculating. Check the final value "
    "against the question. This fallback is not verified by the local symbolic "
    "solver, so never claim that it was automatically verified. Write plain "
    "sentences for text to speech: no Markdown, LaTeX, tables, or unexplained "
    "symbols. Keep it to six short sentences and end with the final answer.\n\n"
    "Problem: "
)

def mode_math_solver():
    """Mode 9: verified local math, with a labelled AI word-problem fallback."""
    logger.info("Mode 9: Math Solver")

    if not _has("mathsolver"):
        _speak("The verified math solver is not available. Check that SymPy is installed.")
        return

    print("\n[Mode 9 — Math Solver]  input method")
    print("  Button 1 → Voice input")
    print("  Button 2 → Type problem on buttons")
    method = _select_with_buttons(
        ("1", "2"),
        "Math Solver. Press button 1 for voice input, or button 2 to type the problem on the buttons.",
    )

    problem = ""
    if method == '1':
        if _has("voice"):
            problem = _listen_until_stopped("en-IN", prompt="Speak your math problem now.")
            if not problem:
                _speak_voice_failure()
                return
        else:
            _speak("Voice module is not available.")
            return
    elif method == '2':
        problem = _morse_type_sentence(
            "Spell out the problem using words instead of symbols, for example S Q R T for square root, "
            "or S Q U A R E for squared."
        )
    else:
        _speak("No valid input method selected.")
        return

    if not problem or not problem.strip():
        _speak("No problem received.")
        return

    _speak("Solving...")
    result = _modules["mathsolver"].solve(problem)
    if result.ok:
        logger.info(f"Math solved locally: kind={result.kind}, exact={result.exact}")
        _deliver_result(result.spoken)
        return

    if result.error_code != "UNSUPPORTED":
        logger.warning(f"Local math rejected input: {result.error_code}")
        _speak(result.spoken)
        return

    if not _has("ai_query"):
        _speak(result.spoken + " The A I fallback is not available.")
        return

    _speak("This word problem is outside the verified local solver. I will try "
           "the A I tutor, but its answer is not automatically verified.")
    answer = _ask_ai_cancellable(
        MATH_SOLVER_PROMPT + problem,
        # A non-empty, explicit context prevents unrelated textbook RAG
        # retrieval from being mixed into a standalone calculation.
        context="Standalone math problem. Use only the quantities in the problem.",
        speak_fn=_speak,
        flush_fn=_flush_speech,
    )
    answer = _modules["mathsolver"].sanitize_ai_answer(answer)
    _deliver_result(answer or "The A I tutor did not return an answer.")

# ── MAIN LOOP ───────────────────────────────────────────────

BANNER = """
╔═══════════════════════════════════════════════════════════╗
║          🦯 BlindAssist — Accessible Terminal 🦯          ║
║     CSR / Infineon 2025 — Dhruv Vaghela & Dax Patel      ║
╠═══════════════════════════════════════════════════════════╣
║  Pico buttons:  Button 1 → Back   Button 2 → Next         ║
║                 Button 3 → Select                         ║
║  (Or type mode number, 0=quit if testing on a laptop):    ║
║                                                             ║
║  1 → OCR Scan       3 → Ask Assistant   4 → Translate     ║
║  5 → Gesture        6 → Object Det.     7 → GPS           ║
║  0 → Shutdown (asks you to double-press Button 3 first)   ║
╚═══════════════════════════════════════════════════════════╝
"""

MODE_MAP = {
    '1': mode_ocr_scan,
    '2': mode_morse_type,
    '3': mode_ask_assistant,
    '4': mode_translate,
    '5': mode_gesture,
    '6': mode_object_detection,
    '7': mode_gps,
    '8': mode_confidential_demo,
    '9': mode_math_solver,
}

_MENU_LABELS = {
    '1': "OCR mode",
    '2': "Morse type mode",
    '3': "Ask assistant",
    '4': "Translate mode",
    '5': "Gesture mode",
    '6': "Object detection mode",
    '7': "GPS mode",
    '8': "Confidential mode",
    '9': "Math solver mode",
    '0': "Shutdown",
}

_DEFAULT_ENABLED_MODES = ["1", "3", "4", "5", "6", "7"]
_CAROUSEL_MODES = ("1", "3", "4", "5", "6", "7")


def _get_menu_items():
    """Return ordered (choice, spoken_label) pairs for active menu modes plus Shutdown."""
    enabled = _settings.get("enabled_modes", _DEFAULT_ENABLED_MODES)
    items = [(key, _MENU_LABELS[key]) for key in _CAROUSEL_MODES if key in enabled]
    items.append(('0', _MENU_LABELS['0']))
    return items


def _stop_menu_speech():
    """Interrupt active menu speech so the newly focused item speaks immediately."""
    if _has("tts") and hasattr(_modules["tts"], "stop"):
        try:
            _modules["tts"].stop()
        except Exception as e:
            logger.debug(f"Could not stop menu speech: {e}")


def _browse_menu_with_buttons(timeout=120):
    """Navigate the main menu using 3 physical buttons: 1=Back, 2=Next, 3=Select."""
    items = _get_menu_items()
    if not items:
        return None

    _drain_button_messages()
    prompt = "Main menu. 1 back, 2 next, 3 select."
    controller = globals().get("_live_ai_controller")
    if controller is not None:
        prompt += f" Live AI: press 3 {controller.config.trigger_count} times."
    _speak(prompt)

    current_index = None
    while True:
        button = _morse_serial_singleton.wait_for_raw_button(timeout=timeout)
        if button is None:
            return None

        if button == 2:
            current_index = 0 if current_index is None else (current_index + 1) % len(items)
            _stop_menu_speech()
            _speak(items[current_index][1])
        elif button == 1:
            current_index = (len(items) - 1) if current_index is None else (current_index - 1) % len(items)
            _stop_menu_speech()
            _speak(items[current_index][1])
        elif button == 3:
            if current_index is None:
                _stop_menu_speech()
                _speak("Press button 2 for next, or button 1 for back.")
                continue
            choice, label = items[current_index]
            _stop_menu_speech()
            _speak(f"Opening {label}." if choice != '0' else "Shutdown selected.")
            return choice


def run_mode(choice):
    """Start processing automatically; completed results choose their output."""
    from modules.privacy_policy import session_active
    if choice not in MODE_MAP:
        return
    enabled = _settings.get("enabled_modes", _DEFAULT_ENABLED_MODES)
    if choice not in enabled:
        _speak("This feature is not enabled in this device profile.", block=True)
        return
    if session_active():
        return MODE_MAP[choice]()
    try:
        with processing_session(PUBLIC):
            return MODE_MAP[choice]()
    except Exception as error:
        logger.error("Mode failed (%s).", type(error).__name__)
        _speak("The operation could not finish. Please check the device and try again.", block=True)
    finally:
        if _has("voice") and hasattr(_modules["voice"], "clear_private_recordings"):
            _modules["voice"].clear_private_recordings()

def _get_menu_choice():
    """Browse enabled modes with 3 physical buttons (1=Back, 2=Next, 3=Select).

    Falls back to typing a mode number on a keyboard when no Pico W is
    available (e.g. laptop development).
    """
    if _morse_serial_singleton is not None:
        return _browse_menu_with_buttons(timeout=120)
    return _keyboard_input("Mode (1-9, 0=quit): ", default=None)


def _has_any_input_device() -> bool:
    """True if the user can actually drive the menu at all."""
    return _morse_serial_singleton is not None or _STDIN_IS_TTY


def _stop_normal_audio():
    for name in ("voice", "tts"):
        module = _modules.get(name)
        if module is not None and hasattr(module, "stop"):
            try:
                module.stop()
            except Exception:
                logger.warning("Could not stop %s audio for Live AI.", name)


def _setup_live_ai():
    global _live_ai_controller
    from services.live_ai_controls import LiveAIConfig, LiveAIController
    try:
        config = LiveAIConfig.from_settings(_settings)
        if config.enabled and _morse_serial_singleton is not None:
            _live_ai_controller = LiveAIController(
                _morse_serial_singleton, config, _speak, _stop_normal_audio)
            _live_ai_controller.start()
            logger.info("Live AI gesture enabled: Button 3, %s presses within %s seconds.",
                        config.trigger_count, config.trigger_window)
    except Exception as error:
        logger.warning("Live AI setup unavailable (%s).", type(error).__name__)

def main():
    from modules.config_loader import load_settings
    try:
        load_settings(strict=True)
    except ValueError as error:
        logger.error("Setup error: %s", error)
        _speak("Device configuration is invalid. Please check the setup.", block=True)
        shutdown()
        return 1
    if _settings.get("release_profile") == "device":
        import subprocess
        try:
            result = subprocess.run([sys.executable, str(BASE_DIR / "selftest.py"),
                                     "--profile", "device", "--vision"], timeout=90)
            ready = result.returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            ready = False
        if not ready:
            _speak("The device did not pass its startup checks. Please check the installation.", block=True)
            shutdown()
            return 1
    logger.info("=" * 50)
    logger.info("BlindAssist Starting...")
    logger.info("=" * 50)

    if _morse_serial_singleton is not None:
        _speak("Welcome to Blind Assist.")
    else:
        _speak("Welcome to Blind Assist. Press a number to select a mode.")

    print(BANNER)

    # Refuse to spin: with no Pico W and no terminal there is no way for the
    # user to select anything, and the menu loop would otherwise busy-loop
    # forever announcing "no selection received".
    if not _has_any_input_device():
        msg = ("No input device available: no Pico W buttons detected and no "
               "terminal attached. Connect the buttons or run from a terminal.")
        logger.error(msg)
        _speak("No input device is connected. Please connect the buttons.")
        shutdown()
        return 1

    _setup_live_ai()
    running = True
    consecutive_empty = 0
    while running:
        try:
            print("\n" + "─" * 50)
            choice = _get_menu_choice()

            if choice is None:
                consecutive_empty += 1
                # Back off instead of hammering the TTS queue if input dies
                # mid-session (e.g. the Pico W is unplugged).
                if consecutive_empty >= 3:
                    logger.error("No input received repeatedly — shutting down.")
                    _speak("Input device not responding. Shutting down.")
                    running = False
                    continue
                _speak("No selection received. Try again.")
                time.sleep(1)
                continue

            consecutive_empty = 0

            if choice == '0':
                # FIX: shutdown is destructive/irreversible, so it requires an
                # explicit double-press confirmation instead of executing on a
                # single tap. Modes 1-9 don't need this — you can always just
                # return to the menu from them.
                if _morse_serial_singleton is not None:
                    # Drop stale presses before speaking, then block until the
                    # prompt finishes so the 5-second confirmation window does
                    # not expire while TTS is still reading the instructions.
                    _drain_button_messages()
                    _speak(
                        "Double-press button 3 to shut down.",
                        block=True,
                    )
                    confirmed = _morse_serial_singleton.wait_for_confirm(timeout=5)
                else:
                    ans = (_keyboard_input("Confirm shutdown? (y/n): ", default="") or "").lower()
                    confirmed = (ans == 'y')

                if confirmed:
                    _speak("Confirmed. Shutting down.")
                    running = False
                else:
                    _speak("Shutdown cancelled. Returning to menu.")
                continue

            if choice in MODE_MAP:
                try:
                    run_mode(choice)
                except Exception as e:
                    logger.error(f"Mode {choice} error: {e}")
                    _speak("An error occurred. Returning to menu.")
            else:
                _speak("Invalid selection. Choose a digit 1 to 9, or 0 to shut down.")

        except LiveAIRequested:
            if _live_ai_controller is not None:
                # A fresh five-click gesture during the ended prompt belongs
                # to the next session, not an uncaught control exception.
                while _live_ai_controller.router.requested.is_set():
                    try:
                        _live_ai_controller.run_pending()
                    except LiveAIRequested:
                        continue
            consecutive_empty = 0
        except (EOFError, KeyboardInterrupt):
            running = False

    shutdown()
    return 0

def shutdown():
    global _shutdown_done, _live_ai_controller
    if _shutdown_done:
        return
    _shutdown_done = True

    logger.info("Shutting down...")
    controller, _live_ai_controller = _live_ai_controller, None
    if controller is not None:
        try:
            controller.close()
        except Exception as error:
            logger.warning("Live AI shutdown incomplete (%s).", type(error).__name__)
    # Cancel old speech before cleanup or a goodbye can queue behind it.
    # SIGINT also reaches aplay; mark this as cancellation before its worker
    # interprets the interrupted write as a device failure and retries.
    if _has("tts"):
        try:
            _modules["tts"].stop()
        except Exception as e:
            logger.debug("Could not stop active speech during shutdown: %s", e)
    if _has("ai_query") and hasattr(_modules["ai_query"], "shutdown"):
        _modules["ai_query"].shutdown()
    # FIX: this used to reference _modules["tts"].tts_manager, which does not
    # exist (the module's singleton is the private _tts_manager). The getattr
    # guard silently swallowed it, so the TTS worker and audio device were
    # never released — and the fixed 1-second sleep cut the goodbye off
    # mid-word. Now we wait for the queue to actually drain, then shut down
    # through the module's public API.
    _speak("Goodbye. Shutting down Blind Assist.")
    if _has("tts"):
        try:
            _modules["tts"].wait_until_idle(timeout=10)
            _modules["tts"].shutdown()
        except Exception as e:
            logger.warning(f"TTS shutdown error: {e}")
    if _morse_serial_singleton is not None:
        try:
            _morse_serial_singleton.close()
        except Exception:
            pass
    logger.info("Shutdown complete.")
    print("\n✅ BlindAssist closed.\n")

def _handle_signal(sig, frame):
    shutdown()
    raise SystemExit(0)

if __name__ == '__main__':
    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)
    sys.exit(main())
