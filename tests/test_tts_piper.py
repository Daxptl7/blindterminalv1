"""Exercise offline neural speech, cancellation and routes without Pi hardware."""
import io
import subprocess
import sys
import tempfile
import threading
import unittest
import wave
from pathlib import Path
from queue import Queue
from types import SimpleNamespace
from unittest import mock

from modules import tts
from modules.privacy_policy import PRIVATE, processing_session


REAL_POPEN = subprocess.Popen
SYNTHESIZER = """
import sys, wave
text = sys.stdin.buffer.read()
with wave.open(sys.argv[1], 'wb') as output:
    output.setparams((1, 2, 22050, 0, 'NONE', 'not compressed'))
    output.writeframes(b'\\x00\\x10' * 2205)
"""


class PiperSpeechTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.model = self.root / "models/piper/en_US-lessac-medium.onnx"
        self.model.parent.mkdir(parents=True)
        self.model.write_bytes(b"model placeholder; fake child does not load it")
        self.model.with_suffix(".onnx.json").write_text("{}")
        self.manager = tts.TTSManager.__new__(tts.TTSManager)
        self.manager.settings = {"tts_engine": "gtts"}
        self.manager.running = True
        self.manager._generation = 0
        self.manager._current_rate = 180
        self.manager._gtts_failed_at = 0.0
        self.manager._proc_lock = threading.Lock()
        self.manager._proc = None
        self.manager._speaking = threading.Event()
        self.manager.queue = Queue()
        self.manager._engine_available = False
        output = io.BytesIO()
        with wave.open(output, "wb") as audio:
            audio.setparams((1, 2, 22050, 0, "NONE", "not compressed"))
            audio.writeframes(b"\x00\x10" * 2205)
        self.wav = output.getvalue()
        self.commands = []
        self.outputs = []
        self.children = []
        self.base = mock.patch.object(tts, "BASE_DIR", self.root)
        self.base.start()
        self.addCleanup(self.base.stop)

    def start_child(self, command, **kwargs):
        self.commands.append(command)
        output = Path(command[command.index("-f") + 1])
        self.outputs.append(output)
        child = REAL_POPEN([sys.executable, "-c", SYNTHESIZER, str(output)], **kwargs)
        self.children.append(child)
        return child

    def assert_cleaned_up(self):
        self.assertIsNone(self.manager._proc)
        for output in self.outputs:
            self.assertFalse(output.parent.exists())
        for child in self.children:
            self.assertIsNotNone(child.poll())

    def test_downloaded_default_model_synthesizes_wav_without_playing_audio(self):
        self.manager.settings["tts_engine"] = "pyttsx3"
        with mock.patch.object(tts.subprocess, "Popen", side_effect=self.start_child), \
                mock.patch.object(tts, "_espeak_to_wav") as espeak:
            self.assertEqual(self.manager._synthesize("PRIVATE_SENTINEL", "eng"),
                             (self.wav, "wav"))
        espeak.assert_not_called()
        command = self.commands[0]
        self.assertEqual(command[:3], [sys.executable, "-m", "piper"])
        self.assertEqual(command[command.index("-m", 3) + 1], str(self.model))
        self.assertNotIn("PRIVATE_SENTINEL", command)
        self.assertNotIn("--cuda", command)
        self.assert_cleaned_up()

    def test_online_success_does_not_start_piper(self):
        def google_voice(**kwargs):
            return SimpleNamespace(write_to_fp=lambda output: output.write(b"online"))
        with mock.patch.dict("sys.modules", {"gtts": SimpleNamespace(gTTS=google_voice)}), \
                mock.patch.object(tts.subprocess, "Popen") as child:
            self.assertEqual(self.manager._synthesize("Online test", "en"),
                             (b"online", "mp3"))
        child.assert_not_called()

    def test_cloud_failure_uses_piper_and_selected_speaker(self):
        cloud = mock.Mock(side_effect=ConnectionError("offline"))
        with mock.patch.dict("sys.modules", {"gtts": SimpleNamespace(gTTS=cloud)}), \
                mock.patch.object(tts, "IS_MACOS", False), \
                mock.patch.object(tts, "EARPHONE_DEVICE", "plughw:2,0"), \
                mock.patch.object(tts.subprocess, "Popen", side_effect=self.start_child), \
                mock.patch.object(tts, "_espeak_to_wav") as espeak, \
                mock.patch.object(self.manager, "_play_routed", return_value=True) as routed:
            self.manager._deliver("Speaker test", "en", "plughw:3,0")
        cloud.assert_called_once()
        espeak.assert_not_called()
        routed.assert_called_once_with(self.wav, "wav", "plughw:3,0")
        self.assert_cleaned_up()

    def test_private_piper_speech_never_calls_cloud_or_public_output(self):
        cloud = mock.Mock()
        with processing_session(PRIVATE), \
                mock.patch.dict("sys.modules", {"gtts": SimpleNamespace(gTTS=cloud)}), \
                mock.patch.object(tts, "require_private_output", return_value="plughw:2,0"), \
                mock.patch.object(tts.subprocess, "Popen", side_effect=self.start_child), \
                mock.patch.object(self.manager, "_play_routed", return_value=True) as routed, \
                mock.patch.object(self.manager, "_play_system") as public:
            self.assertTrue(self.manager._deliver("PRIVATE_SENTINEL", "en", "plughw:2,0"))
        cloud.assert_not_called()
        public.assert_not_called()
        routed.assert_called_once_with(self.wav, "wav", "plughw:2,0")
        self.assert_cleaned_up()

    def test_private_piper_playback_failure_cannot_fall_back_to_speaker(self):
        with processing_session(PRIVATE), \
                mock.patch.object(tts, "require_private_output", return_value="plughw:2,0"), \
                mock.patch.object(tts.subprocess, "Popen", side_effect=self.start_child), \
                mock.patch.object(self.manager, "_play_routed", return_value=False), \
                mock.patch.object(self.manager, "_play_system") as public, \
                mock.patch.object(self.manager, "_play_pyttsx3_direct") as direct:
            with self.assertRaises(tts.AudioRoutingError):
                self.manager._deliver("PRIVATE_SENTINEL", "en", "plughw:2,0")
        public.assert_not_called()
        direct.assert_not_called()
        self.assert_cleaned_up()

    def test_other_languages_use_their_existing_voice(self):
        for language in ("hi", "hin", "gu", "guj"):
            with self.subTest(language=language), \
                    mock.patch.object(tts.subprocess, "Popen") as child, \
                    mock.patch.object(tts, "_espeak_to_wav", return_value=self.wav) as espeak:
                self.assertEqual(self.manager._synthesize_offline_wav("Text", language), self.wav)
            child.assert_not_called()
            espeak.assert_called_once_with("Text", 180, language)

    def test_missing_model_config_or_disabled_piper_keeps_fallback(self):
        for setting in ({"piper_enabled": False},
                        {"piper_model_path": "missing.onnx"},
                        {"piper_model_path": None}):
            with self.subTest(setting=setting), \
                    mock.patch.object(self.manager, "settings", setting), \
                    mock.patch.object(tts.subprocess, "Popen") as child, \
                    mock.patch.object(tts, "_espeak_to_wav", return_value=self.wav):
                self.assertEqual(self.manager._synthesize_offline_wav("Test"), self.wav)
            child.assert_not_called()
        self.model.with_suffix(".onnx.json").unlink()
        with mock.patch.object(tts.subprocess, "Popen") as child:
            self.assertEqual(self.manager._synthesize_piper_wav("Test"), b"")
        child.assert_not_called()

    def test_corrupt_model_failure_is_reaped_and_retries_are_backed_off(self):
        child = mock.Mock(returncode=1)
        child.poll.return_value = 1
        child.communicate.return_value = (None, b"PRIVATE_SENTINEL in error")
        with mock.patch.object(tts.subprocess, "Popen", return_value=child) as start, \
                mock.patch.object(tts, "_espeak_to_wav", return_value=self.wav), \
                self.assertLogs(tts.logger, level="WARNING") as captured:
            self.assertEqual(self.manager._synthesize_offline_wav("PRIVATE_SENTINEL"), self.wav)
            self.assertEqual(self.manager._synthesize_offline_wav("Again"), self.wav)
        start.assert_called_once()
        child.kill.assert_not_called()
        self.assertNotIn("PRIVATE_SENTINEL", " ".join(captured.output))
        self.assertIsNone(self.manager._proc)

    def test_invalid_generated_audio_uses_fallback_and_removes_temporary_file(self):
        def invalid_output(command, **kwargs):
            output = Path(command[command.index("-f") + 1])
            output.write_bytes(b"not a wave file")
            self.outputs.append(output)
            return mock.Mock(returncode=0, communicate=mock.Mock(return_value=(None, b"")),
                             poll=mock.Mock(return_value=0))
        with mock.patch.object(tts.subprocess, "Popen", side_effect=invalid_output), \
                mock.patch.object(tts, "_espeak_to_wav", return_value=self.wav):
            self.assertEqual(self.manager._synthesize_offline_wav("Test"), self.wav)
        self.assert_cleaned_up()

    def test_timeout_kills_and_reaps_child_before_falling_back(self):
        child = mock.Mock(returncode=None)
        child.poll.return_value = None
        child.communicate.side_effect = [subprocess.TimeoutExpired("piper", 60), (None, b"")]
        with mock.patch.object(tts.subprocess, "Popen", return_value=child), \
                mock.patch.object(tts, "_espeak_to_wav", return_value=self.wav):
            self.assertEqual(self.manager._synthesize_offline_wav("Test"), self.wav)
        child.kill.assert_called_once()
        self.assertEqual(child.communicate.call_count, 2)
        self.assertIsNone(self.manager._proc)

    def test_stop_cancels_real_child_without_resuming_fallback_speech(self):
        started = threading.Event()
        errors = []

        def blocking_child(command, **kwargs):
            child = REAL_POPEN([sys.executable, "-c", "import time; time.sleep(30)"], **kwargs)
            self.children.append(child)
            started.set()
            return child

        def synthesize():
            try:
                self.manager._synthesize_offline_wav("Cancelled test")
            except Exception as error:
                errors.append(error)

        with mock.patch.object(tts, "PYGAME_AVAILABLE", False), \
                mock.patch.object(tts.subprocess, "Popen", side_effect=blocking_child), \
                mock.patch.object(tts, "_espeak_to_wav") as espeak:
            worker = threading.Thread(target=synthesize, daemon=True)
            worker.start()
            try:
                self.assertTrue(started.wait(2), "Piper process did not start")
                self.manager.stop()
                worker.join(timeout=2)
                self.assertFalse(worker.is_alive(), "Piper did not stop")
            finally:
                for child in self.children:
                    if child.poll() is None:
                        child.kill()
                worker.join(timeout=2)
        self.assertEqual(len(errors), 1)
        self.assertIsInstance(errors[0], tts.SpeechCancelled)
        espeak.assert_not_called()
        self.assert_cleaned_up()


if __name__ == "__main__":
    unittest.main()
