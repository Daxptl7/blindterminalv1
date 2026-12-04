"""OCR skip confirmation and follow-up flow without serial or audio hardware."""
import ast
from collections import deque
from pathlib import Path
import threading
import time
import unittest
from unittest import mock

from modules import confidential_mode as privacy, tts
from modules.privacy_policy import current_policy


class OCRPlaybackSkipTests(unittest.TestCase):
    def setUp(self):
        names = {"_speak_ocr_document", "mode_ocr_scan", "_select_with_buttons",
                 "_button_choice", "_drain_button_messages"}
        tree = ast.parse((Path(__file__).resolve().parents[1] / "main.py").read_text())
        nodes = [node for node in tree.body
                 if isinstance(node, ast.FunctionDef) and node.name in names]
        self.queue = deque()
        self.serial = mock.Mock()
        self.serial.get_message.side_effect = self.read_button
        self.serial.wait_for_raw_button.side_effect = self.read_button
        self.text = "\n\n".join(f"Document section {index}. " * 12 for index in range(4))
        self.chunks = privacy.split_text_for_speech(self.text)
        self.attempts = []
        self.completed = []
        self.events = []
        self.interrupt_at = {1}
        self.skip_choices = deque(["1"])
        self.explanation_choice = "1"
        self.mode = "PRIVATE"
        self.playback_error = None
        self.ocr = mock.Mock()
        self.ocr.scan_and_read.return_value = self.text
        self.ai = mock.Mock()
        self.ai.index_text_in_rag.side_effect = self.index_document
        self.ask = mock.Mock(return_value="An explanation of the full document.")
        self.deliver = mock.Mock()
        modules = {"ocr": self.ocr, "privacy": privacy, "ai_query": self.ai}
        self.scope = dict(
            time=time, threading=threading, logger=mock.Mock(), current_policy=current_policy,
            _morse_serial_singleton=self.serial, _modules=modules,
            _has=lambda name: name in modules, _speak=self.speak,
            _button3_stop_signal=lambda **kwargs: (None, mock.Mock()),
            _BUTTON_CHOICE_TIMEOUT_S=15, _BUTTON_DOUBLE_WINDOW_S=2,
            _keyboard_input=mock.Mock(return_value=None), _flush_speech=mock.Mock(),
            _ask_ai_cancellable=self.ask, _deliver_result=self.deliver,
        )
        exec(compile(ast.Module(body=nodes, type_ignores=[]), "main.py", "exec"), self.scope)
        self.choose = mock.patch.object(privacy, "ask_confidentiality",
                                       side_effect=self.choose_output).start()
        mock.patch.object(tts, "require_private_output", return_value="earphone").start()
        mock.patch.object(privacy, "reset_to_normal").start()
        self.addCleanup(mock.patch.stopall)

    def read_button(self, **kwargs):
        return self.queue.popleft() if self.queue else None

    def choose_output(self, *args):
        # A stray/old press from the output selection must not skip reading.
        self.queue.extend([3, 1])
        return self.mode

    def index_document(self, text):
        self.events.append("index")
        self.assertEqual(text, self.text)
        return True

    def speak(self, text, **options):
        if "device" not in options:
            if text.startswith("Skip the remaining"):
                self.events.append("confirm")
                choice = self.skip_choices.popleft()
                if choice is not None:
                    # Answer during the spoken prompt, before its wait begins.
                    self.queue.append(int(choice))
            elif text.startswith("Would you like an explanation?"):
                self.events.append("question")
                self.queue.append(int(self.explanation_choice))
            return
        self.attempts.append((text, options["device"]))
        if self.playback_error:
            raise self.playback_error
        check = options.get("stop_check")
        if check and check():
            raise tts.SpeechCancelled("Interrupted before playback")
        if len(self.attempts) in self.interrupt_at:
            self.queue.append(3)
        if check and check():
            raise tts.SpeechCancelled("Interrupted during playback")
        self.completed.append(text)

    def test_confirmed_skip_stops_remaining_chunks_and_asks_about_explanation(self):
        self.scope["mode_ocr_scan"]()
        self.assertEqual(self.completed, [])
        self.assertEqual(self.attempts, [(self.chunks[0], "earphone")])
        self.assertEqual(self.events, ["confirm", "question", "index"])
        self.assertEqual(self.ask.call_args.kwargs["context"], self.text)
        self.deliver.assert_called_once_with(self.ask.return_value)
        self.choose.assert_called_once()
        self.ocr.release_camera.assert_called_once()

    def test_declining_skip_repeats_current_chunk_on_same_private_output(self):
        self.skip_choices = deque(["2"])
        self.scope["mode_ocr_scan"]()
        self.assertEqual(self.completed, self.chunks)
        self.assertEqual([text for text, _ in self.attempts],
                         [self.chunks[0], *self.chunks])
        self.assertTrue(all(device == "earphone" for _, device in self.attempts))
        self.choose.assert_called_once()

    def test_confirmation_timeout_resumes_reading(self):
        self.skip_choices = deque([None])
        self.scope["mode_ocr_scan"]()
        self.assertEqual(self.completed, self.chunks)
        self.assertEqual(self.events.count("confirm"), 1)

    def test_resume_can_be_interrupted_and_confirmed_again(self):
        self.interrupt_at = {1, 3}
        self.skip_choices = deque(["2", "1"])
        self.scope["mode_ocr_scan"]()
        self.assertEqual(self.completed, [self.chunks[0]])
        self.assertEqual(self.events, ["confirm", "confirm", "question", "index"])
        self.assertEqual(self.ask.call_args.kwargs["context"], self.text)

    def test_uninterrupted_speaker_playback_does_not_offer_skip_confirmation(self):
        self.mode = "NORMAL"
        self.interrupt_at = set()
        self.scope["mode_ocr_scan"]()
        self.assertEqual(self.completed, self.chunks)
        self.assertEqual(self.events, ["question", "index"])
        self.assertTrue(all(device == tts.SPEAKER_DEVICE for _, device in self.attempts))

    def test_other_buttons_during_reading_do_not_request_skip(self):
        self.interrupt_at = set()
        original_read = self.serial.wait_for_raw_button.side_effect
        buttons = deque([1, 2])

        def read(**options):
            if options["timeout"] == 0.01 and buttons:
                return buttons.popleft()
            return original_read(**options)

        self.serial.wait_for_raw_button.side_effect = read
        self.scope["mode_ocr_scan"]()
        self.assertEqual(self.completed, self.chunks)
        self.assertNotIn("confirm", self.events)

    def test_skip_confirmation_does_not_answer_the_explanation_question(self):
        self.explanation_choice = "2"
        self.scope["mode_ocr_scan"]()
        self.assertEqual(self.events, ["confirm", "question", "index"])
        self.ask.assert_not_called()
        self.deliver.assert_not_called()

    def test_cancelled_output_selection_never_reads_or_asks_followup(self):
        self.mode = None
        self.scope["mode_ocr_scan"]()
        self.assertEqual(self.attempts, [])
        self.assertEqual(self.events, [])
        self.ask.assert_not_called()

    def test_audio_failure_is_not_treated_as_a_skip(self):
        self.playback_error = tts.AudioRoutingError("Output unavailable")
        self.scope["mode_ocr_scan"]()
        self.assertEqual(self.events, [])
        self.ask.assert_not_called()

    def test_no_buttons_retains_normal_playback(self):
        self.scope["_morse_serial_singleton"] = None
        self.interrupt_at = set()
        self.assertEqual(self.scope["_speak_ocr_document"](self.text), "PRIVATE")
        self.assertEqual(self.completed, self.chunks)
        self.assertNotIn("confirm", self.events)


if __name__ == "__main__":
    unittest.main()
