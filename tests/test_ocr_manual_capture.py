"""Button 1 capture during OCR guidance, without a camera or provider calls."""
import ast
import itertools
from pathlib import Path
import queue
import tempfile
import threading
import time
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from modules import ocr, ocr_guidance, tts
from modules.privacy_policy import PRIVATE, PUBLIC, processing_session
from services.live_ai_controls import LiveAIRequested


def main_functions(names, **values):
    tree = ast.parse((Path(__file__).resolve().parents[1] / "main.py").read_text())
    nodes = [node for node in tree.body
             if isinstance(node, ast.FunctionDef) and node.name in names]
    scope = dict(threading=threading, time=time, logger=mock.Mock(),
                 LiveAIRequested=LiveAIRequested, **values)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "main.py", "exec"), scope)
    return scope


class ManualGuidanceTests(unittest.TestCase):
    def setUp(self):
        self.requested = threading.Event()
        self.stopped = threading.Event()
        self.frame = np.zeros((40, 60, 3), dtype=np.uint8)
        self.camera = mock.Mock()
        self.camera.capture.return_value = self.frame
        self.camera.preview_frame.return_value = self.frame
        self.camera.start_preview.return_value = True
        self.speak = mock.Mock(side_effect=self.say)
        self.on_message = None
        self.interrupted = []
        self.analyzer = mock.patch.object(ocr_guidance, "FrameAnalyzer").start().return_value
        self.analyzer.assess.return_value = ocr_guidance.Assessment("search", "Move left.")
        self.gate = mock.patch.object(ocr_guidance, "GuidanceGate").start().return_value
        self.gate.update.return_value = (False, False)
        self.gate.repeats = 1
        mock.patch.object(ocr_guidance.time, "sleep").start()
        mock.patch.object(ocr_guidance.time, "monotonic", side_effect=itertools.count()).start()
        self.addCleanup(mock.patch.stopall)

    def say(self, message, stop_check=None):
        if self.on_message:
            self.on_message(message)
        if stop_check and stop_check():
            self.interrupted.append(message)

    def capture(self):
        return ocr_guidance.guided_capture(
            self.camera, self.speak, self.stopped.is_set, {},
            capture_check=self.requested.is_set,
        )

    def assert_manual_photo(self, result):
        frame, status = result
        self.assertIs(frame, self.frame)
        self.assertEqual(status, "")
        self.camera.capture.assert_called_once_with(
            stop_check=self.stopped.is_set, single_frame=True
        )
        self.camera.stop_preview.assert_called()

    def test_press_before_preview_captures_without_quality_analysis(self):
        self.requested.set()
        self.assert_manual_photo(self.capture())
        self.camera.start_preview.assert_not_called()
        self.analyzer.assess.assert_not_called()

    def test_press_during_opening_speech_interrupts_and_captures(self):
        self.on_message = lambda message: self.requested.set()
        self.assert_manual_photo(self.capture())
        self.assertIn("Press button 1", self.interrupted[0])
        self.analyzer.assess.assert_not_called()

    def test_press_during_correction_captures_without_post_capture_rejection(self):
        self.gate.update.return_value = (False, True)

        def press(message):
            if message == "Move left.":
                self.requested.set()

        self.on_message = press
        self.assert_manual_photo(self.capture())
        self.assertEqual(self.interrupted, ["Move left."])
        self.analyzer.assess.assert_called_once()

    def test_press_works_while_waiting_for_preview_frames(self):
        def preview():
            self.requested.set()
            return None

        self.camera.preview_frame.side_effect = preview
        self.assert_manual_photo(self.capture())

    def test_manual_request_can_use_still_capture_if_preview_start_fails(self):
        def preview():
            self.requested.set()
            return False

        self.camera.start_preview.side_effect = preview
        self.assert_manual_photo(self.capture())

    def test_cancel_takes_priority_over_manual_request(self):
        self.requested.set()
        self.stopped.set()
        self.assertEqual(self.capture(), (None, "OCR scan cancelled."))
        self.camera.capture.assert_not_called()

    def test_cancel_during_manual_capture_discards_frame(self):
        self.requested.set()

        def capture(**kwargs):
            self.stopped.set()
            return self.frame

        self.camera.capture.side_effect = capture
        self.assertEqual(self.capture(), (None, "OCR scan cancelled."))

    def test_failed_manual_capture_returns_error_without_recapture(self):
        self.requested.set()
        self.camera.capture.return_value = None
        frame, status = self.capture()
        self.assertIsNone(frame)
        self.assertTrue(status.startswith("Image capture failed."))
        self.camera.capture.assert_called_once()

    def test_without_press_automatic_capture_still_checks_readability(self):
        self.gate.update.return_value = (True, False)
        self.analyzer.assess.return_value = ocr_guidance.Assessment("ready", "Ready", True)
        frame, status = self.capture()
        self.assertIs(frame, self.frame)
        self.assertEqual(status, "")
        self.camera.capture.assert_called_once_with(stop_check=self.stopped.is_set)
        self.assertEqual(self.analyzer.assess.call_count, 2)

    def test_automatic_timeout_does_not_take_a_photo(self):
        frame, status = self.capture()
        self.assertIsNone(frame)
        self.assertTrue(status.startswith("OCR positioning timed out."))
        self.camera.capture.assert_not_called()


class CapturePipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name) / "data"
        config = mock.patch.dict(ocr._config, {
            "ocr_engine": "auto", "ocr_gemini_first": True,
            "ocr_guidance_enabled": True, "ocr_save_images_enabled": True,
            "ocr_image_directory": str(self.directory),
            "ocr_guidance_rotation": 0, "ocr_guidance_mirror": False,
            "ocr_surya_fallback": False,
        })
        config.start()
        self.addCleanup(config.stop)
        self.camera = mock.Mock()
        self.frame = np.full((60, 80, 3), 220, dtype=np.uint8)
        self.camera.capture.return_value = self.frame
        mock.patch.object(ocr, "_camera", self.camera).start()
        mock.patch.object(ocr, "_gemini_key", return_value="test-key").start()
        self.cloud = mock.patch.object(ocr._gemini_engine, "extract_text",
                                      side_effect=self.online).start()
        self.local = mock.patch.object(ocr._tesseract_engine, "extract_text",
                                      return_value="Private local reading.").start()
        self.addCleanup(mock.patch.stopall)

    def online(self, image, **kwargs):
        files = list(self.directory.glob("ocr_*.jpg"))
        self.assertEqual(len(files), 1)
        with Image.open(files[0]) as saved:
            self.assertEqual(saved.size, image.size)
        return "Online reading from the manual photo."

    def scan(self, policy=PUBLIC):
        with processing_session(policy):
            return ocr.scan_and_read(speak_fn=mock.Mock(), capture_check=lambda: True)

    def test_manual_capture_is_saved_then_sent_to_online_ocr(self):
        self.assertEqual(self.scan(), "Online reading from the manual photo.")
        self.camera.capture.assert_called_once()
        self.assertTrue(self.camera.capture.call_args.kwargs["single_frame"])
        self.cloud.assert_called_once()
        self.local.assert_not_called()

    def test_private_manual_capture_stays_local_and_unsaved(self):
        self.assertEqual(self.scan(PRIVATE), "Private local reading.")
        self.cloud.assert_not_called()
        self.local.assert_called_once()
        self.assertFalse(self.directory.exists())

    def test_capture_failure_does_not_save_or_upload(self):
        self.camera.capture.return_value = None
        self.assertTrue(self.scan().startswith("Image capture failed."))
        self.cloud.assert_not_called()
        self.local.assert_not_called()
        self.assertFalse(self.directory.exists())


class ButtonRoutingTests(unittest.TestCase):
    def test_same_watcher_handles_capture_and_three_press_cancel(self):
        messages = queue.Queue()
        serial = mock.Mock()

        def read(timeout):
            try:
                return messages.get(timeout=timeout)
            except queue.Empty:
                return None

        serial.get_message.side_effect = read
        capture = threading.Event()
        scope = main_functions({"_button3_stop_signal"}, _morse_serial_singleton=serial,
                               _STOP_PRESSES=3, _STOP_PRESS_WINDOW_S=4)
        stopped, close = scope["_button3_stop_signal"](capture_event=capture)
        try:
            messages.put("RAW:1")
            self.assertTrue(capture.wait(1))
            self.assertFalse(stopped())
            for _ in range(3):
                messages.put("RAW:3")
            deadline = time.monotonic() + 1
            while not stopped() and time.monotonic() < deadline:
                time.sleep(.01)
            self.assertTrue(stopped())
        finally:
            close()
        serial.wait_for_raw_button.assert_not_called()

    def test_mode_passes_capture_signal_and_interrupts_only_guidance_speech(self):
        signals = []
        close = mock.Mock()

        def watcher(*, capture_event):
            signals.append(capture_event)
            return lambda: False, close

        def speak(message, **options):
            if options.get("stop_check") and options["stop_check"]():
                raise tts.SpeechCancelled("Manual photo requested")

        def scan(**options):
            self.assertFalse(options["capture_check"]())
            signals[0].set()
            options["speak_fn"]("Move left", stop_check=options["capture_check"])
            # After guidance the same callback speaks OCR feedback normally.
            options["speak_fn"]("Reading online")
            return "OCR scan cancelled."

        camera = mock.Mock()
        camera.scan_and_read.side_effect = scan
        scope = main_functions({"mode_ocr_scan"}, _modules={"ocr": camera, "tts": tts},
                               _has=lambda name: name in ("ocr", "tts"), _speak=mock.Mock(side_effect=speak),
                               _button3_stop_signal=watcher, _STOP_PRESSES=3,
                               _drain_button_messages=mock.Mock())
        scope["mode_ocr_scan"]()
        scope["logger"].exception.assert_not_called()
        close.assert_called_once()
        camera.release_camera.assert_called_once()


class SingleStillTests(unittest.TestCase):
    def test_manual_pi_capture_uses_one_still_while_automatic_keeps_burst(self):
        frame = np.full((40, 60, 3), 220, dtype=np.uint8)
        with mock.patch.object(ocr._camera, "_cam_type", "rpicam"), \
                mock.patch.dict(ocr._config, {"ocr_capture_frames": 3}), \
                mock.patch.object(ocr, "_rpicam_capture", return_value=frame) as capture:
            self.assertIs(ocr._camera.capture(single_frame=True), frame)
            self.assertEqual(capture.call_count, 1)
            capture.reset_mock()
            self.assertIs(ocr._camera.capture(), frame)
            self.assertEqual(capture.call_count, 3)


class ShutterSoundTests(unittest.TestCase):
    def test_manual_and_auto_guidance_capture_play_shutter_sound(self):
        frame = np.zeros((40, 60, 3), dtype=np.uint8)
        camera = mock.Mock()
        camera.start_preview.return_value = True
        camera.preview_frame.return_value = frame
        camera.capture.return_value = frame
        speak = mock.Mock()

        analyzer = mock.Mock()
        analyzer.assess.return_value = ocr_guidance.Assessment("ready", "Ready.")
        gate = mock.Mock()
        gate.update.return_value = (True, False)
        gate.repeats = 1

        with mock.patch.object(ocr_guidance, "_play_shutter_sound") as shutter, \
                mock.patch.object(ocr_guidance.time, "sleep"), \
                mock.patch.object(ocr_guidance.time, "monotonic", side_effect=itertools.count()), \
                mock.patch.object(ocr_guidance, "FrameAnalyzer", return_value=analyzer), \
                mock.patch.object(ocr_guidance, "GuidanceGate", return_value=gate):
            # Manual Button 1 capture
            got_frame, status = ocr_guidance.guided_capture(
                camera, speak, lambda: False, {}, capture_check=lambda: True
            )
            self.assertIs(got_frame, frame)
            self.assertEqual(status, "")
            shutter.assert_called_once()

            shutter.reset_mock()
            # Automatic guidance capture
            got_frame, status = ocr_guidance.guided_capture(
                camera, speak, lambda: False, {}
            )
            self.assertIs(got_frame, frame)
            self.assertEqual(status, "")
            shutter.assert_called_once()

    def test_shutter_sound_routes_strictly_to_connected_earphones(self):
        proc = mock.Mock(returncode=0)
        with mock.patch.object(tts, "resolve_output_device", return_value="plughw:3,0"), \
                mock.patch.object(tts, "connected_earphone_device", return_value="plughw:3,0"), \
                mock.patch.object(tts.shutil, "which", return_value="/usr/bin/aplay"), \
                mock.patch.object(tts.subprocess, "run", return_value=proc) as run_cmd:
            self.assertTrue(tts.play_shutter_sound())
        cmd = run_cmd.call_args.args[0]
        self.assertEqual(cmd[:4], ["/usr/bin/aplay", "-q", "-D", "plughw:3,0"])
        self.assertTrue(cmd[4].endswith("audio/shutter.wav"))


if __name__ == "__main__":
    unittest.main()
