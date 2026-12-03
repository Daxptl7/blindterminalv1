"""Reserve the five-click Live AI gesture on the existing Pico message stream."""
import math
import logging
import os
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger("LiveAIControls")


class LiveAIRequested(BaseException):
    """Unwind a normal mode through its finally blocks, without reporting an error."""


class TimedButtonMessage(str):
    def __new__(cls, message, timestamp):
        item = super().__new__(cls, message)
        item.timestamp = timestamp
        return item


@dataclass(frozen=True)
class LiveAIConfig:
    enabled: bool = False
    trigger_count: int = 5
    trigger_window: float = 3.0
    idle_timeout: float = 120.0
    free_tier_confirmed: bool = False
    model: str = "gemini-3.8-live"
    output: str = "earphone"

    @classmethod
    def from_settings(cls, settings=None):
        if settings is None:
            from modules.config_loader import load_settings
            settings = load_settings()
        from dotenv import load_dotenv
        load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=False)

        def value(key, name, default):
            return settings[key] if key in settings else os.getenv(name, default)

        def boolean(key, name, default):
            if key in settings:
                if not isinstance(settings[key], bool):
                    raise ValueError("Live AI settings flags must be true or false")
                return settings[key]
            value = os.environ.get(name, str(default)).strip().lower()
            if value not in ("true", "false", "1", "0"):
                raise ValueError("Invalid Live AI boolean setting")
            return value in ("true", "1")

        config = cls(
            enabled=boolean("live_ai_enabled", "LIVE_AI_ENABLED", False),
            trigger_count=int(value("live_ai_trigger_count", "LIVE_AI_TRIGGER_COUNT", 5)),
            trigger_window=float(value("live_ai_trigger_window", "LIVE_AI_TRIGGER_WINDOW", 3)),
            idle_timeout=float(value("live_ai_idle_timeout", "LIVE_AI_IDLE_TIMEOUT", 120)),
            free_tier_confirmed=boolean("live_ai_free_tier_confirmed", "LIVE_AI_FREE_TIER_CONFIRMED", False),
            model=value("gemini_live_model", "GEMINI_LIVE_MODEL", "gemini-3.8-live").strip().removeprefix("models/"),
            output=value("live_ai_output", "LIVE_AI_OUTPUT", "earphone").strip().lower(),
        )
        if (not 5 <= config.trigger_count <= 10
                or not math.isfinite(config.trigger_window) or not 1 <= config.trigger_window <= 10
                or not math.isfinite(config.idle_timeout) or not 10 <= config.idle_timeout <= 900
                or config.output not in ("earphone", "speaker")):
            raise ValueError("Invalid Live AI gesture, timeout, or output setting")
        return config

    @classmethod
    def from_env(cls):
        """Compatibility entry point; settings.json is now the primary source."""
        return cls.from_settings()


class LiveButtonRouter:
    """Buffer ambiguous presses and their firmware-derived space/confirm events.

    Firmware already debounces physical press/release edges at 30ms. A second
    60ms host guard rejects duplicate RAW:3 packets. A hold emits BACKSPACE,
    which resolves the gesture as an ordinary button action immediately.
    """
    def __init__(self, config, emit, clock=time.monotonic):
        self.config, self.emit, self.clock = config, emit, clock
        self.requested = threading.Event()
        self.stop_requested = threading.Event()
        self._lock = threading.RLock()
        self._pending = []
        self._count = 0
        self._deadline = None
        self._last_press = -math.inf
        self._reserved = False
        self._tail_until = 0.0

    def _flush(self):
        for timestamp, message in self._pending:
            self.emit(TimedButtonMessage(message, timestamp))
        self._pending.clear()
        self._count = 0
        self._deadline = None

    def poll(self):
        with self._lock:
            deadline = self._deadline
            if deadline is not None and self._count == self.config.trigger_count:
                # RAW is a press edge. Await the final release classification;
                # a held fifth press emits BACKSPACE and must not activate AI.
                deadline = max(deadline, self._last_press + .95)
            if deadline is not None and self.clock() >= deadline:
                self._flush()

    def _activate(self):
        self._pending.clear()
        self._count = 0
        self._deadline = None
        self.stop_requested.clear()
        self._reserved = True
        self.requested.set()

    def accept(self, message):
        with self._lock:
            self.poll()
            now = self.clock()
            if not self.config.enabled:
                self.emit(message)
                return
            if message == "READY":
                self._pending.clear()
                self._count = 0
                self._deadline = None
                if self._reserved:
                    self.stop_requested.set()
                else:
                    self.emit(message)
                return
            if self._reserved:
                if message == "RAW:3" and now - self._last_press >= .06:
                    self._last_press = now
                    self.stop_requested.set()
                return
            if message in ("CONFIRM", "WORD_SPACE", "BACKSPACE") and now < self._tail_until:
                return
            if message in ("RAW:1", "RAW:2"):
                self._flush()
                self.emit(message)
                return
            if message == "RAW:3":
                if now - self._last_press < .06:
                    return
                self._last_press = now
                if self._count == self.config.trigger_count:
                    # A new edge proves the previous press was released. It
                    # also constitutes the single press to stop the session.
                    if now <= self._deadline:
                        self._activate()
                        self.stop_requested.set()
                        return
                    self._flush()
                if self._deadline is None:
                    self._deadline = now + self.config.trigger_window
                self._pending.append((now, message))
                self._count += 1
                return
            if message in ("CONFIRM", "WORD_SPACE") and self._count == self.config.trigger_count:
                # WORD_SPACE follows the released edge by the firmware's
                # 500ms double-click window; CONFIRM is emitted on release.
                released_at = now - .5 if message == "WORD_SPACE" else now
                if released_at <= self._deadline:
                    self._activate()
                else:
                    self._pending.append((now, message))
                    self._flush()
                return
            if self._deadline is not None:
                self._pending.append((now, message))
                if message == "BACKSPACE":
                    self._flush()
            else:
                self.emit(message)

    def raise_if_requested(self):
        if self.requested.is_set():
            raise LiveAIRequested()

    def finish(self):
        with self._lock:
            self._pending.clear()
            self._count = 0
            self._deadline = None
            self._reserved = False
            self._tail_until = self.clock() + .95
            self.requested.clear()
            self.stop_requested.clear()


class LiveAIController:
    """Coordinate mode cleanup, feedback and a background native-audio session.

    The monitor only checks events and gesture deadlines; it never reads serial.
    Normal mode handlers remain the consumers of the single bridge queue.
    """
    def __init__(self, serial, config, speak, stop_normal, service_factory=None):
        self.serial, self.config = serial, config
        self.speak, self.stop_normal = speak, stop_normal
        self.service_factory = service_factory
        self.router = LiveButtonRouter(config, serial.message_queue.put)
        self._closed = threading.Event()
        self._servicing = False
        self._normal_stop_lock = threading.Lock()
        self._normal_stopped = False
        self.service = None
        self._thread = None

    def start(self):
        if not self.config.enabled:
            return
        self.serial.set_message_router(self.router)
        self._thread = threading.Thread(target=self._monitor, name="live_ai_gesture", daemon=True)
        self._thread.start()

    def _monitor(self):
        stop_handled = False
        while not self._closed.wait(.02):
            self.router.poll()
            if self.router.requested.is_set():
                self._stop_normal_once()
            if not self.router.requested.is_set():
                stop_handled = False
            if self.router.stop_requested.is_set() and not stop_handled:
                stop_handled = True
                if self.service is not None:
                    self._stop_service(wait=False)
                # Also stop an activation/ready prompt before audio opens.
                self.stop_normal()

    def _stop_normal_once(self):
        with self._normal_stop_lock:
            if not self._normal_stopped:
                self.stop_normal()
                self._normal_stopped = True

    def check_requested(self):
        if not self._servicing:
            self.router.raise_if_requested()

    def process_cancellable(self, operation):
        from modules.processing_feedback import run_with_feedback, ProcessingCancelled
        try:
            return run_with_feedback(operation, stop_check=self.router.requested.is_set)
        except ProcessingCancelled:
            raise LiveAIRequested() from None

    def _feedback(self, text):
        try:
            self.speak(text, block=True)
        except Exception as error:
            logger.warning("Live AI feedback unavailable (%s).", type(error).__name__)

    def _stop_service(self, wait=True):
        service = self.service
        if service is not None:
            try:
                service.stop_session(wait=wait)
            except Exception as error:
                logger.warning("Live AI cleanup incomplete (%s).", type(error).__name__)

    def run_pending(self):
        if not self.router.requested.is_set() or self._servicing:
            return
        self._servicing = True
        activated = False
        try:
            self._stop_normal_once()
            if self.service_factory is None:
                from services.live_ai_service import LiveAIService
                self.service = LiveAIService(config=self.config)
            else:
                self.service = self.service_factory()
            # Validate free-tier configuration before activation speech or capture.
            self.service.validate()
            if not self.router.stop_requested.is_set():
                activated = True
                self._feedback("Live AI conversation activated.")
            if not self.router.stop_requested.is_set():
                self.service.start_session(status_fn=self._feedback)
            while self.service.is_active() and not self._closed.wait(.05):
                if self.router.stop_requested.is_set():
                    self._stop_service(wait=False)
            if self.service.last_error and not self._closed.is_set():
                self._feedback(self.service.last_error)
        except Exception as error:
            if not self._closed.is_set():
                message = (str(error) if getattr(error, "safe_for_audio", False) else
                           "Live AI could not start. Please check its configuration and audio devices.")
                self._feedback(message)
        finally:
            self._stop_service()
            self.service = None
            # Clear old mode traffic without touching the Pico or opening it again.
            while True:
                try:
                    self.serial.message_queue.get_nowait()
                except queue.Empty:
                    break
            self.router.finish()
            with self._normal_stop_lock:
                self._normal_stopped = False
            self._servicing = False
        if activated and not self._closed.is_set():
            self._feedback("Live AI conversation ended.")

    def close(self):
        self._closed.set()
        try:
            if self.service is not None:
                self.service.stop_session()
        finally:
            self.serial.set_message_router(None)
            self.router.finish()
            if self._thread is not None:
                self._thread.join(timeout=1)
