"""Native-audio contracts and complete fake-device/WebSocket lifecycle checks."""
import asyncio
import queue
import threading
import time
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest import mock

import numpy as np

from modules import live_translator as audio
from modules.live_audio import AudioFormat, CaptureConverter
from modules.privacy_policy import PRIVATE, processing_session
from services.live_ai_controls import LiveAIConfig
from services.live_ai_service import LiveAIError, LiveAIService, safe_error


class LiveAITests(unittest.TestCase):
    def setUp(self):
        self.env = mock.patch.dict("os.environ", {"GEMINI_LIVE_API_KEY": "", "GEMINI_API_KEY": "", "GOOGLE_API_KEY": ""})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.config = LiveAIConfig(enabled=True, free_tier_confirmed=True)
        self.settings = {"gemini_api_key": "PRIVATE_KEY_SENTINEL", "mic_device": "plughw:2,0",
                         "speaker_device": "plughw:3,0", "earphone_device": "plughw:2,0"}
        self.service = LiveAIService(self.config, self.settings)

    def test_native_audio_config_supports_multilingual_barge_in_without_tools(self):
        config = self.service._build_config()
        self.assertEqual(config.response_modalities, ["AUDIO"])
        self.assertFalse(config.realtime_input_config.automatic_activity_detection.disabled)
        self.assertEqual(config.realtime_input_config.activity_handling.value, "START_OF_ACTIVITY_INTERRUPTS")
        for language in ("English", "Hindi", "Gujarati"):
            self.assertIn(language, config.system_instruction)
        self.assertIsNone(config.tools)
        self.assertIsNone(config.input_audio_transcription)
        self.assertIsNone(config.output_audio_transcription)
        self.assertIsNotNone(config.context_window_compression)
        self.assertFalse(self.service.echo_guard)
        self.assertEqual(self.service.max_reconnects, 0)

    def test_billing_unknown_or_enabled_never_creates_a_client_or_opens_audio(self):
        self.service.config = replace(self.config, free_tier_confirmed=False)
        with mock.patch.object(audio.genai, "Client") as client, \
                mock.patch.object(audio, "sd") as devices:
            with self.assertRaisesRegex(LiveAIError, "billing-disabled"):
                self.service.start_session()
            with self.assertRaises(LiveAIError):
                asyncio.run(self.service.check_access())
        client.assert_not_called()
        devices.RawInputStream.assert_not_called()
        devices.RawOutputStream.assert_not_called()

    def test_arbitrary_model_cannot_bypass_free_only_selection(self):
        self.service.config = replace(self.config, model="paid-model")
        self.service.model = "paid-model"
        with self.assertRaisesRegex(LiveAIError, "verified free-tier"):
            self.service.start_session()

    def test_private_processing_cannot_open_cloud_conversation(self):
        with processing_session(PRIVATE), self.assertRaisesRegex(LiveAIError, "local-only"):
            self.service.start_session()

    def test_missing_microphone_runtime_is_actionable(self):
        with mock.patch.object(audio, "SD_AVAILABLE", False), \
                self.assertRaisesRegex(LiveAIError, "sounddevice"):
            self.service.start_session()

    def test_existing_device_routes_and_explicit_zero_are_preserved(self):
        with mock.patch("modules.live_audio.sys.platform", "linux"):
            service = LiveAIService(self.config, self.settings)
            self.assertEqual(service.input_device, "plughw:2,0")
            self.assertEqual(service.output_device, "plughw:2,0")
            settings = dict(self.settings, live_input_device=0, live_output_device=9)
            service = LiveAIService(replace(self.config, output="speaker"), settings)
            self.assertEqual(service.input_device, 0)
            self.assertEqual(service.output_device, 9)

    def test_a_separate_live_key_does_not_overwrite_the_normal_api_key(self):
        with mock.patch.dict("os.environ", {"GEMINI_LIVE_API_KEY": "SEPARATE_FREE_KEY"}):
            service = LiveAIService(self.config, self.settings)
        self.assertEqual(service.api_key, "SEPARATE_FREE_KEY")
        self.assertEqual(service.settings["gemini_api_key"], "PRIVATE_KEY_SENTINEL")

    def test_existing_json_key_is_reused_without_an_env_file(self):
        self.assertEqual(self.service.api_key, "PRIVATE_KEY_SENTINEL")
        with mock.patch.dict("os.environ", {"GEMINI_API_KEY": "OLD_ENV_KEY"}):
            service = LiveAIService(self.config, self.settings)
        self.assertEqual(service.api_key, "PRIVATE_KEY_SENTINEL")

    def test_dedicated_json_key_and_config_preserve_other_modules_key(self):
        settings = dict(self.settings, gemini_live_api_key="FREE_JSON_KEY", live_ai_enabled=True,
                        live_ai_free_tier_confirmed=False, live_ai_trigger_count=6)
        with mock.patch.dict("os.environ", {"GEMINI_LIVE_API_KEY": "ENV_KEY"}), \
                mock.patch("dotenv.load_dotenv"):
            service = LiveAIService(settings=settings)
        self.assertEqual(service.api_key, "FREE_JSON_KEY")
        self.assertEqual(service.config.trigger_count, 6)
        self.assertTrue(service.config.enabled)
        self.assertFalse(service.config.free_tier_confirmed)
        self.assertEqual(settings["gemini_api_key"], "PRIVATE_KEY_SENTINEL")

    def test_provider_errors_are_safe_and_specific(self):
        for code, expected in ((401, "key"), (403, "key"), (404, "model"), (429, "limit"), (1008, "settings"), (503, "internet")):
            with self.subTest(code=code):
                error = RuntimeError("PRIVATE_KEY_SENTINEL provider payload")
                error.code = code
                message = str(safe_error(error))
                self.assertIn(expected, message)
                self.assertNotIn("PRIVATE_KEY_SENTINEL", message)

    def test_diagnostics_do_not_expose_keys(self):
        data = self.service.diagnostics()
        self.assertTrue(data["api_key_configured"])
        self.assertNotIn("PRIVATE_KEY_SENTINEL", str(data))

    def test_16khz_capture_is_pcm16_mono(self):
        converter = CaptureConverter(AudioFormat(0, "USB", 16000, 2))
        data = np.column_stack((np.full(1600, 1200), np.full(1600, 800))).astype("<i2").tobytes()
        pcm = converter.convert(data)
        self.assertEqual(len(pcm), 3200)
        self.assertTrue(np.all(np.frombuffer(pcm, dtype="<i2") == 1000))

    def test_48khz_capture_converts_continuously_to_16khz(self):
        converter = CaptureConverter(AudioFormat(0, "USB", 48000, 1))
        source = np.full(9600, 1000, dtype="<i2").tobytes()
        pcm = converter.convert(source[:9600]) + converter.convert(source[9600:])
        self.assertEqual(len(pcm), 6400)
        self.assertTrue(np.all(np.frombuffer(pcm, dtype="<i2") == 1000))

    def test_streaming_uses_native_audio_and_accepts_input_during_model_speech(self):
        service = self.service
        service.input_format = AudioFormat(0, "USB", 16000, 1)
        service.running = True
        service._model_speaking.set()
        pcm = np.full(1600, 1000, dtype="<i2").tobytes()
        service._queue_microphone_audio(pcm)

        async def send(**kwargs):
            blob = kwargs["audio"]
            self.assertEqual(blob.mime_type, "audio/pcm;rate=16000")
            self.assertEqual(blob.data, pcm)
            service.running = False

        session = SimpleNamespace(send_realtime_input=mock.AsyncMock(side_effect=send))
        asyncio.run(service.stream_microphone(session))
        session.send_realtime_input.assert_awaited_once()

    def test_barge_in_discards_queue_and_aborts_hardware_buffer(self):
        self.service.playback_queue.put(b"old speech")
        stream = mock.Mock()
        self.service._output_stream = stream
        self.service.handle_interruption()
        self.assertTrue(self.service.playback_queue.empty())
        self.assertTrue(self.service._restart_playback.is_set())
        stream.abort.assert_called_once()

    def test_receiver_ignores_stale_audio_in_an_interrupted_event(self):
        service = self.service
        service.running = True
        stale = SimpleNamespace(inline_data=SimpleNamespace(data=b"\x00\x10" * 20, mime_type="audio/pcm;rate=24000"))

        async def receive():
            yield SimpleNamespace(server_content=SimpleNamespace(interrupted=True,
                                  model_turn=SimpleNamespace(parts=[stale])))
            service.running = False

        with mock.patch.object(service, "_interrupt_playback") as interrupt:
            asyncio.run(service.receive_audio(SimpleNamespace(receive=receive)))
        interrupt.assert_called_once()
        self.assertTrue(service.playback_queue.empty())

    def test_idle_timeout_ends_session(self):
        self.service.running = True
        self.service._last_capture = time.monotonic()
        self.service._last_activity = time.monotonic() - 121
        asyncio.run(self.service._monitor())
        self.assertFalse(self.service.running)

    def test_single_session_lease_also_rejects_a_second_service_instance(self):
        started = threading.Event()

        def conversation(owner, **kwargs):
            started.set()
            owner._exit_requested.wait(2)

        with mock.patch.object(audio.LiveTranslator, "run_live", conversation), \
                mock.patch.object(audio, "SD_AVAILABLE", True):
            self.service.start_session()
            try:
                self.assertTrue(started.wait(1))
                with self.assertRaisesRegex(LiveAIError, "already"):
                    self.service.start_session()
                other = LiveAIService(self.config, self.settings)
                with self.assertRaisesRegex(LiveAIError, "already"):
                    other.start_session()
            finally:
                self.service.stop_session()
        self.assertFalse(self.service.is_active())

    def test_network_failure_releases_lease_for_a_later_session(self):
        with mock.patch.object(audio.LiveTranslator, "run_live", side_effect=ConnectionError("PRIVATE_KEY_SENTINEL")), \
                mock.patch.object(audio, "SD_AVAILABLE", True):
            self.service.start_session()
            self.service._worker.join(1)
        self.assertFalse(self.service.is_active())
        self.assertIn("internet", self.service.last_error)
        self.assertNotIn("PRIVATE_KEY_SENTINEL", self.service.last_error)
        with mock.patch.object(audio.LiveTranslator, "run_live", return_value=True), \
                mock.patch.object(audio, "SD_AVAILABLE", True):
            self.service.start_session()
            self.service._worker.join(1)
        self.assertFalse(self.service.is_active())

    def test_connection_only_probe_opens_no_audio_and_uses_selected_model(self):
        connection = SimpleNamespace(__aenter__=mock.AsyncMock(return_value=object()), __aexit__=mock.AsyncMock())
        client = mock.Mock()
        client.aio.aclose = mock.AsyncMock()
        client.aio.live.connect.return_value = connection
        with mock.patch.object(audio.genai, "Client", return_value=client), \
                mock.patch.object(audio, "SD_AVAILABLE", True), \
                mock.patch.object(audio, "sd") as devices:
            self.assertTrue(asyncio.run(self.service.check_access()))
        self.assertEqual(client.aio.live.connect.call_args.kwargs["model"], "gemini-3.8-live")
        devices.RawInputStream.assert_not_called()
        devices.RawOutputStream.assert_not_called()
        connection.__aexit__.assert_awaited_once()
        client.aio.aclose.assert_awaited_once()
        client.close.assert_called_once()


class FullLifecycleTests(unittest.TestCase):
    setUp = LiveAITests.setUp

    def test_fake_devices_and_websocket_close_after_button_stop(self):
        service = self.service
        service.input_format = AudioFormat(0, "USB microphone", 16000, 1)
        service.output_format = AudioFormat(1, "USB earphones", 24000, 1)
        input_open = threading.Event()
        audio_sent = threading.Event()
        received_audio = threading.Event()
        closed = threading.Event()
        streams = []

        class Stream:
            latency = .01
            def __init__(self, **kwargs):
                self.callback = kwargs.get("callback")
                self.closed = False
                streams.append(self)
            def start(self):
                if self.callback:
                    self.callback(b"\x00\x10" * 1600, 1600, None, None)
                    input_open.set()
            def abort(self):
                pass
            def close(self):
                self.closed = True
            def write(self, pcm):
                received_audio.set()
                return False

        class Session:
            async def send_realtime_input(self, **kwargs):
                audio_sent.set()
            async def receive(self):
                await asyncio.sleep(.01)
                part = SimpleNamespace(inline_data=SimpleNamespace(data=b"\x00\x10" * 2400, mime_type="audio/pcm;rate=24000"))
                yield SimpleNamespace(server_content=SimpleNamespace(interrupted=False,
                    model_turn=SimpleNamespace(parts=[part]), turn_complete=True))
                await asyncio.sleep(30)

        class Connection:
            async def __aenter__(self):
                return Session()
            async def __aexit__(self, *args):
                closed.set()

        client = mock.Mock()
        client.aio.live.connect.return_value = Connection()
        client.aio.aclose = mock.AsyncMock()
        status = mock.Mock()
        with mock.patch.object(audio, "SD_AVAILABLE", True), \
                mock.patch.object(audio, "sd", SimpleNamespace(RawInputStream=Stream, RawOutputStream=Stream)), \
                mock.patch.object(audio.genai, "Client", return_value=client), \
                mock.patch.object(service, "_check_audio_devices", return_value=True):
            service.start_session(status_fn=status)
            try:
                self.assertTrue(input_open.wait(2))
                self.assertTrue(audio_sent.wait(2))
                self.assertTrue(received_audio.wait(2))
            finally:
                service.stop_session()
        self.assertFalse(service.is_active())
        self.assertTrue(closed.is_set())
        self.assertEqual(len(streams), 2)
        self.assertTrue(all(stream.closed for stream in streams))
        self.assertTrue(service.playback_queue.empty())
        self.assertTrue(service.audio_in_queue.empty())
        self.assertEqual(client.aio.live.connect.call_count, 1)
        client.aio.aclose.assert_awaited_once()
        self.assertIn("ready", status.call_args.args[0])


if __name__ == "__main__":
    unittest.main()
