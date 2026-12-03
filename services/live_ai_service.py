"""Native Gemini Live conversation using BlindAssist's existing streaming audio.

No speech recognizer, TTS engine, transcript persistence, serial reader, billing
change, tool call, model fallback or reconnect is part of a live conversation.
"""
import asyncio
import logging
import os
import queue
import threading
import time

import numpy as np

from modules import live_translator as audio
from modules.live_audio import CaptureConverter
from modules.privacy_policy import current_policy, session_thread
from services.live_ai_controls import LiveAIConfig

logger = logging.getLogger("LiveAIService")
# Verified against Google Developer API pricing and Live capabilities on 2026-11-24.
# Availability of a free tier does not make a billing-enabled project free.
FREE_TIER_MODELS = frozenset({"gemini-3.8-live"})
_session_lease = threading.Lock()


class LiveAIError(audio.LiveTranslationError):
    safe_for_audio = True


def safe_error(error):
    if isinstance(error, LiveAIError):
        return error
    code = getattr(error, "code", None)
    received = getattr(error, "rcvd", None)
    code = getattr(received, "code", code)
    # Provider error text is inspected only for classification, never emitted.
    description = str(error).lower()
    if str(code) == "429" or "quota" in description or "resource_exhausted" in description:
        return LiveAIError("The Live AI free usage limit has been reached. Please try again later.")
    if str(code) in ("401", "403") or (str(code) == "1008" and any(
            word in description for word in ("api key", "permission", "unauthenticated"))):
        return LiveAIError("The Live AI access key was rejected. Please check the free-tier project key.")
    if str(code) == "404" or (str(code) == "1008" and "model" in description):
        return LiveAIError("The configured Live AI model is unavailable for this project.")
    if str(code) in ("400", "1007", "1008") or isinstance(error, (ValueError, TypeError)):
        return LiveAIError("Live AI rejected the connection settings. Please check the model, SDK and project access.")
    if isinstance(error, audio.LiveTranslationError):
        return LiveAIError(str(error).replace("translation", "AI conversation").replace("interpretation", "AI conversation"))
    return LiveAIError("The Live AI connection could not continue. Please check the internet connection and try again.")


class LiveAIService(audio.LiveTranslator):
    """One asynchronous native-audio session, hosted in a managed worker thread."""
    def __init__(self, config=None, settings=None):
        super().__init__("en-hi", settings=settings)
        self.config = config or LiveAIConfig.from_settings(self.settings)
        self.api_key = str(self.settings.get("gemini_live_api_key") or os.getenv("GEMINI_LIVE_API_KEY")
                           or self.settings.get("gemini_api_key") or os.getenv("GEMINI_API_KEY")
                           or os.getenv("GOOGLE_API_KEY") or "").strip()
        self.model = self.config.model
        # Earphones minimize acoustic echo without disabling user barge-in.
        selected = dict(self.settings)
        if self.config.output == "earphone":
            route = selected.get("earphone_device") or selected.get("bone_device")
            if route:
                selected["live_output_device"] = route
        self.input_device = audio.configured_device(selected, "input")
        self.output_device = audio.configured_device(selected, "output")
        self.settings["live_show_transcripts"] = False
        self.echo_guard = False
        self.audio_latency = "low"
        self.max_reconnects = 0
        self._active = threading.Event()
        self._exit_requested = threading.Event()
        self._state_lock = threading.Lock()
        self._worker = None
        self._last_activity = time.monotonic()

    def validate(self):
        if not self.config.enabled:
            raise LiveAIError("Live AI is disabled in the device configuration.")
        if not current_policy().allow_cloud:
            raise LiveAIError("Live AI is unavailable during local-only private processing.")
        if not self.config.free_tier_confirmed:
            raise LiveAIError("Live AI requires a confirmed billing-disabled Gemini project. Your current billing-enabled key has not been used.")
        if self.model not in FREE_TIER_MODELS:
            raise LiveAIError("Select the verified free-tier Live AI model, gemini-3.8-live.")
        if not self.api_key or self.api_key.startswith(("YOUR_", "REPLACE_")):
            raise LiveAIError("Configure a free-tier Gemini API key before starting Live AI.")
        if not audio.GENAI_AVAILABLE:
            raise LiveAIError("Install the current google-genai SDK to use Live AI.")
        if not audio.SD_AVAILABLE:
            raise LiveAIError("Install sounddevice and PortAudio to use Live AI.")
        if self.config.output == "earphone":
            route = self.settings.get("earphone_device") or self.settings.get("bone_device")
            if route in (None, "", "default", self.settings.get("speaker_device")):
                raise LiveAIError("Configure a separate earphone output for Live AI, or explicitly select speaker output.")

    def _get_system_prompt(self):
        return (
            "You are BlindAssist, an accessible AI voice assistant designed to help visually impaired users. "
            "Communicate naturally, clearly and respectfully. Keep responses concise unless the user "
            "requests detailed explanations. Support English, Hindi and Gujarati. Respond in the "
            "language spoken by the user. Avoid unnecessary technical terminology. Never claim that "
            "a physical action has been completed unless the application confirms its execution. "
            "Detect language changes naturally and keep context throughout this conversation. "
            "Avoid visual-only instructions. Let the user interrupt you and follow their latest "
            "request. Do not claim to see the user's surroundings."
        )

    def _build_config(self):
        types = audio.types
        return types.LiveConnectConfig(
            response_modalities=["AUDIO"], system_instruction=self._get_system_prompt(),
            realtime_input_config=types.RealtimeInputConfig(
                automatic_activity_detection=types.AutomaticActivityDetection(
                    disabled=False, prefix_padding_ms=300, silence_duration_ms=700),
                activity_handling=types.ActivityHandling.START_OF_ACTIVITY_INTERRUPTS),
            context_window_compression=types.ContextWindowCompressionConfig(
                sliding_window=types.SlidingWindow()),
        )

    def _announce(self, message):
        # The inherited transport calls this only after its WebSocket opens,
        # before opening microphone/playback streams. No TTS overlaps live audio.
        if message.startswith("Live translation ready"):
            if self._status_fn and not self._exit_requested.is_set():
                self._status_fn("Live AI is ready. You can speak now. Press button 3 once to end.")
            if self._exit_requested.is_set():
                raise LiveAIError("Live AI conversation ended.")

    def _start_playback(self):
        if self._exit_requested.is_set():
            raise LiveAIError("Live AI conversation ended.")
        super()._start_playback()
        if self._exit_requested.is_set():
            self._stop_playback()
            raise LiveAIError("Live AI conversation ended.")

    async def _send_audio_loop(self, session):
        converter = CaptureConverter(self.input_format, self.mic_gain)
        while self.running and not self._session_dead:
            try:
                data, _ = self.audio_in_queue.get_nowait()
            except queue.Empty:
                await asyncio.sleep(.01)
                continue
            try:
                pcm = converter.convert(data)
                samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
                if samples.size and np.sqrt(np.mean(samples * samples)) >= float(self.settings.get("live_speech_rms", 150)):
                    self._last_activity = time.monotonic()
                await asyncio.wait_for(session.send_realtime_input(audio=audio.types.Blob(
                    data=pcm, mime_type="audio/pcm;rate=16000")), timeout=self.send_timeout)
                self.stats["input_chunks"] += 1
            finally:
                self.audio_in_queue.task_done()

    def _put_playback(self, item):
        self._last_activity = time.monotonic()
        super()._put_playback(item)

    def handle_interruption(self):
        """Drop queued audio and abort/restart the device's hardware buffer."""
        self._interrupt_playback()

    def _interrupt_playback(self):
        super()._interrupt_playback()
        stream = self._output_stream
        if stream is not None:
            try:
                stream.abort()
            except Exception:
                pass

    async def _monitor(self):
        while self.running:
            if self._failure:
                raise self._failure
            if time.monotonic() - self._last_capture > 4:
                raise LiveAIError("The Live AI microphone stopped sending audio. Please check its connection.")
            if time.monotonic() - self._last_activity >= self.config.idle_timeout:
                self.running = False
                return
            await asyncio.sleep(.05)

    async def _conversation(self):
        if self._exit_requested.is_set():
            return
        client = audio.genai.Client(api_key=self.api_key, http_options={"api_version": "v1beta"})
        try:
            await self._connected_session(client)
        except Exception as error:
            raise safe_error(error) from None
        finally:
            try:
                await asyncio.wait_for(client.aio.aclose(), timeout=2)
            except Exception:
                pass
            try:
                client.close()
            except Exception:
                pass

    def start_session(self, status_fn=None):
        self.validate()
        with self._state_lock:
            if self.is_active() or not _session_lease.acquire(blocking=False):
                raise LiveAIError("A Live AI conversation is already running or still stopping.")
            self._exit_requested.clear()
            self._active.set()
            self.last_error = None
            self._last_activity = time.monotonic()
            self._worker = session_thread(target=lambda: self._worker_main(status_fn),
                                         name="live_ai_session", daemon=True)
            try:
                self._worker.start()
            except BaseException:
                self._active.clear()
                _session_lease.release()
                raise
        return True

    def _worker_main(self, status_fn):
        try:
            if self._exit_requested.is_set():
                return
            super().run_live(stop_check=self._exit_requested.is_set, status_fn=status_fn)
        except Exception as error:
            if not self._exit_requested.is_set():
                self.last_error = str(safe_error(error))
                logger.warning("Live AI session ended (%s).", type(error).__name__)
        finally:
            try:
                self.cleanup()
            finally:
                self._active.clear()
                _session_lease.release()

    def stop_session(self, wait=True):
        self._exit_requested.set()
        self.stop()
        worker = self._worker
        if wait and worker is not None and worker is not threading.current_thread():
            worker.join(timeout=8)
            if worker.is_alive():
                raise LiveAIError("Live AI audio is still stopping. Please wait before starting another mode.")

    def is_active(self):
        return self._active.is_set()

    def cleanup(self):
        self.stop()

    async def stream_microphone(self, session):
        return await self._send_audio_loop(session)

    async def receive_audio(self, session):
        return await self._receive_audio_loop(session)

    def play_audio(self):
        return self._start_playback()

    def diagnostics(self):
        try:
            self.validate()
            error = None
        except LiveAIError as failure:
            error = str(failure)
        return {"enabled": self.config.enabled, "model": self.model,
                "model_has_documented_free_tier": self.model in FREE_TIER_MODELS,
                "free_tier_confirmed": self.config.free_tier_confirmed,
                "api_key_configured": bool(self.api_key), "input_device": self.input_device,
                "output_device": self.output_device, "ready_for_audio_check": error is None,
                "error": error}

    async def check_access(self):
        """Explicit model/project WebSocket probe; never opens a microphone."""
        self.validate()
        client = audio.genai.Client(api_key=self.api_key, http_options={"api_version": "v1beta"})
        try:
            connection = client.aio.live.connect(model=self.model, config=self._build_config())
            session = await asyncio.wait_for(connection.__aenter__(), timeout=self.connect_timeout)
            try:
                return session is not None
            finally:
                await asyncio.wait_for(connection.__aexit__(None, None, None), timeout=2)
        except Exception as error:
            raise safe_error(error) from None
        finally:
            try:
                await asyncio.wait_for(client.aio.aclose(), timeout=2)
            except Exception:
                pass
            try:
                client.close()
            except Exception:
                pass
