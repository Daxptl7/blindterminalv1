"""Live activation leaves existing mode resources before starting conversation."""
import queue
import threading
import time
import unittest
from unittest import mock

import main
from modules.morse_serial import MorseSerial
from modules.translation_controls import TranslationButtons
from services.live_ai_controls import LiveAIConfig, LiveAIController, LiveAIRequested


class ExistingModeIntegrationTests(unittest.TestCase):
    def bridge(self):
        bridge = MorseSerial.__new__(MorseSerial)
        bridge.message_queue = queue.Queue()
        bridge.running = True
        bridge._message_router = None
        return bridge

    def feed_gesture(self, router):
        for _ in range(5):
            router.accept("RAW:3")
            time.sleep(.07)
        router.accept("WORD_SPACE")

    def test_activation_cancels_ocr_and_releases_camera_before_handling_live(self):
        bridge = self.bridge()
        scanning = threading.Event()
        errors = []
        reader = mock.Mock()

        def scan(**kwargs):
            scanning.set()
            deadline = time.monotonic() + 3
            while not kwargs["stop_check"]():
                if time.monotonic() > deadline:
                    raise RuntimeError("OCR was not cancelled")
                time.sleep(.01)
            return "OCR scan cancelled."

        reader.scan_and_read.side_effect = scan
        modules = {"ocr": reader, "tts": mock.Mock(), "voice": mock.Mock(), "privacy": mock.Mock()}
        controller = LiveAIController(bridge, LiveAIConfig(enabled=True), mock.Mock(), mock.Mock())

        def run():
            try:
                main.run_mode("1")
            except BaseException as error:
                errors.append(error)

        with mock.patch.object(main, "_morse_serial_singleton", bridge), \
                mock.patch.object(main, "_live_ai_controller", controller), \
                mock.patch.object(main, "_modules", modules), \
                mock.patch.object(main, "_settings", {"enabled_modes": ["1"]}):
            controller.start()
            worker = threading.Thread(target=run, daemon=True)
            worker.start()
            try:
                self.assertTrue(scanning.wait(2))
                self.feed_gesture(controller.router)
                worker.join(timeout=2)
                self.assertFalse(worker.is_alive())
            finally:
                controller.close()
                worker.join(timeout=2)
        self.assertEqual(len(errors), 1)
        self.assertIsInstance(errors[0], LiveAIRequested)
        reader.release_camera.assert_called_once()
        modules["voice"].clear_private_recordings.assert_called_once()

    def test_translation_reader_propagates_activation_without_a_second_consumer(self):
        bridge = self.bridge()
        controller = LiveAIController(bridge, LiveAIConfig(enabled=True), mock.Mock(), mock.Mock())
        controller.start()
        try:
            with TranslationButtons(bridge) as buttons:
                self.feed_gesture(controller.router)
                deadline = time.monotonic() + 1
                while not buttons.exited.is_set() and time.monotonic() < deadline:
                    time.sleep(.01)
                with self.assertRaises(LiveAIRequested):
                    buttons.get_message(timeout=.1)
            self.assertFalse(buttons._thread.is_alive())
        finally:
            controller.close()

    def test_blocking_transcription_cancellation_discards_late_result(self):
        bridge = self.bridge()
        controller = LiveAIController(bridge, LiveAIConfig(enabled=True), mock.Mock(), mock.Mock())
        started = threading.Event()
        release = threading.Event()
        errors = []

        def transcribe():
            started.set()
            release.wait(2)
            return "A late result that must not start a response"

        def run():
            try:
                controller.process_cancellable(transcribe)
            except BaseException as error:
                errors.append(error)

        worker = threading.Thread(target=run, daemon=True)
        worker.start()
        try:
            self.assertTrue(started.wait(1))
            controller.router.requested.set()
            worker.join(timeout=1)
            self.assertFalse(worker.is_alive())
            self.assertEqual(len(errors), 1)
            self.assertIsInstance(errors[0], LiveAIRequested)
        finally:
            release.set()
            worker.join(timeout=1)

    def test_speech_is_not_enqueued_after_activation_request(self):
        controller = mock.Mock()
        controller.check_requested.side_effect = LiveAIRequested()
        speech = mock.Mock()
        with mock.patch.object(main, "_live_ai_controller", controller), \
                mock.patch.object(main, "_modules", {"tts": speech}):
            with self.assertRaises(LiveAIRequested):
                main._speak("Old mode prompt")
        speech.speak.assert_not_called()


if __name__ == "__main__":
    unittest.main()
