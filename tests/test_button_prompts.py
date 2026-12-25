import ast
import threading
from pathlib import Path
import unittest
from unittest import mock
from modules import confidential_mode as privacy


class PrivacyButtonTests(unittest.TestCase):
    def setUp(self):
        self.serial = mock.Mock()
        self.serial.get_message.return_value = None
        self.speak = mock.patch.object(privacy.tts, 'speak').start()
        self.routed = mock.patch.object(privacy.tts, 'speak_on_device').start()
        mock.patch.object(privacy.tts, 'require_private_output', return_value='earphone').start()
        self.addCleanup(mock.patch.stopall)

    def test_buttons_choose_private_or_speaker(self):
        for button, expected in ((1, 'PRIVATE'), (2, 'NORMAL')):
            self.serial.wait_for_raw_button.return_value = button
            self.assertEqual(privacy.ask_confidentiality(self.serial), expected)
        self.assertTrue(all('say ' not in call.args[0] for call in self.speak.call_args_list))

    def test_choice_prompt_is_on_speaker_before_route_is_selected(self):
        self.serial.wait_for_raw_button.return_value = 2
        with mock.patch.object(privacy, 'enable_speaker') as speaker:
            self.assertEqual(privacy.ask_confidentiality(self.serial), 'NORMAL')
        speaker.assert_called_once_with()

    def test_each_result_uses_its_selected_route_without_switching_the_flow(self):
        self.serial.wait_for_raw_button.side_effect = [1, 2]
        with mock.patch.object(privacy, 'enable_earphone') as earphone, \
                mock.patch.object(privacy, 'enable_speaker') as speaker:
            self.assertEqual(
                privacy.speak_with_privacy_check('private text', 'eng', self.serial),
                'PRIVATE',
            )
            self.assertEqual(
                privacy.speak_with_privacy_check('public text', 'eng', self.serial),
                'NORMAL',
            )
        earphone.assert_not_called()
        self.assertGreaterEqual(speaker.call_count, 2)
        self.assertEqual(self.routed.call_args_list[0].args[:2], ('private text', 'earphone'))
        self.assertEqual(self.routed.call_args_list[1].args[:2], ('public text', privacy.tts.SPEAKER_DEVICE))

    def test_press_during_prompt_is_preserved(self):
        queue = []
        self.serial.get_message.side_effect = lambda **kwargs: queue.pop(0) if queue else None
        self.serial.wait_for_raw_button.side_effect = lambda **kwargs: queue.pop(0) if queue else None
        self.speak.side_effect = lambda *args, **kwargs: queue.append(1)
        self.assertEqual(privacy.ask_confidentiality(self.serial), 'PRIVATE')

    def test_unrelated_button_does_not_end_selection(self):
        self.serial.wait_for_raw_button.side_effect = [3, 1]
        self.assertEqual(privacy.ask_confidentiality(self.serial), 'PRIVATE')

    def test_timeout_cancels_without_document_playback(self):
        self.serial.wait_for_raw_button.return_value = None
        self.assertIsNone(privacy.speak_document_with_privacy_check('SECRET', 'eng', self.serial))
        self.assertFalse(any('SECRET' in call.args[0] for call in self.speak.call_args_list))

    def test_missing_buttons_cancels(self):
        self.assertIsNone(privacy.speak_with_privacy_check('SECRET', 'eng'))
        self.assertFalse(any('SECRET' in call.args[0] for call in self.speak.call_args_list))

    def test_no_voice_import_or_listen_path(self):
        source = Path('modules/confidential_mode.py').read_text()
        self.assertNotIn('_voice.listen', source)
        self.assertNotIn('import voice', source)


class ExplanationButtonTests(unittest.TestCase):
    def scope(self):
        names = {'mode_ocr_scan', '_speak_ocr_document', '_select_with_buttons', '_button_choice', '_drain_button_messages',
                 '_ask_ai_cancellable', '_process_cancellable'}
        nodes = [n for n in ast.parse(Path('main.py').read_text()).body
                 if isinstance(n, ast.FunctionDef) and n.name in names]
        import time
        serial = mock.Mock()
        serial.get_message.return_value = None
        ocr = mock.Mock()
        ocr.scan_and_read.return_value = 'Document content'
        ai = mock.Mock()
        ai.ask_ai.return_value = 'Explanation'
        from modules.privacy_policy import current_policy
        scope = dict(current_policy=current_policy, time=time, threading=threading, logger=mock.Mock(), _modules={'ocr':ocr, 'ai_query':ai},
                     _has=lambda name: name in ('ocr', 'ai_query'), _speak=mock.Mock(),
                     _flush_speech=mock.Mock(), _deliver_result=mock.Mock(), _morse_serial_singleton=serial,
                     _button3_stop_signal=lambda **kwargs: (None, mock.Mock()),
                     _BUTTON_CHOICE_TIMEOUT_S=15, _BUTTON_DOUBLE_WINDOW_S=2,
                     _keyboard_input=mock.Mock(return_value=None))
        exec(compile(ast.Module(body=nodes, type_ignores=[]), 'main.py', 'exec'), scope)
        return scope, serial, ai

    def test_yes_after_document_calls_explanation_once(self):
        scope, serial, ai = self.scope()
        serial.wait_for_raw_button.side_effect = [3, 1]
        with mock.patch.object(privacy, 'speak_document_with_privacy_check', return_value='NORMAL'):
            scope['mode_ocr_scan']()
        ai.ask_ai.assert_called_once()
        prompt = next(call for call in scope['_speak'].call_args_list if 'Would you like' in call.args[0])
        self.assertTrue(prompt.kwargs['block'])
        self.assertGreater(serial.wait_for_raw_button.call_args_list[0].kwargs['timeout'], 14)

    def test_no_and_timeout_do_not_call_ai(self):
        for button in (2, None):
            scope, serial, ai = self.scope()
            serial.wait_for_raw_button.return_value = button
            with mock.patch.object(privacy, 'speak_document_with_privacy_check', return_value='NORMAL'):
                scope['mode_ocr_scan']()
            ai.ask_ai.assert_not_called()

    def test_prompt_does_not_discard_early_press(self):
        scope, serial, _ = self.scope()
        queue = []
        serial.get_message.side_effect = lambda **kwargs: queue.pop(0) if queue else None
        serial.wait_for_raw_button.side_effect = lambda **kwargs: queue.pop(0) if queue else None
        scope['_speak'].side_effect = lambda *args, **kwargs: queue.append(1)
        self.assertEqual(scope['_select_with_buttons'](('1','2'), 'Choose'), '1')

    def test_cancelled_privacy_does_not_prompt_explanation(self):
        scope, _, ai = self.scope()
        with mock.patch.object(privacy, 'speak_document_with_privacy_check', return_value=None):
            scope['mode_ocr_scan']()
        ai.ask_ai.assert_not_called()
        self.assertFalse(any('Would you like' in c.args[0] for c in scope['_speak'].call_args_list))


class ShutdownConfirmTests(unittest.TestCase):
    def test_shutdown_prompt_blocks_and_exits_when_confirmed(self):
        import main

        serial_stub = mock.Mock()
        serial_stub.get_message.return_value = None
        serial_stub.wait_for_confirm.return_value = True
        spoken = []
        main._shutdown_done = False
        try:
            with mock.patch.object(main, "_morse_serial_singleton", serial_stub), \
                    mock.patch.object(main, "_live_ai_controller", None), \
                    mock.patch.object(main, "_get_menu_choice", return_value="0"), \
                    mock.patch.object(main, "_speak", side_effect=lambda text, **kw: spoken.append((text, kw))), \
                    mock.patch.object(main, "_setup_live_ai"), \
                    mock.patch.object(main, "shutdown") as shutdown_mock, \
                    mock.patch.dict(main._settings, {"release_profile": "dev"}):
                rc = main.main()
            self.assertEqual(rc, 0)
            shutdown_mock.assert_called_once()
            prompt_calls = [c for c in spoken if "Double-press button 3" in c[0]]
            self.assertEqual(len(prompt_calls), 1)
            self.assertTrue(prompt_calls[0][1].get("block"))
        finally:
            main._shutdown_done = False

    def test_shutdown_cancels_when_not_confirmed_then_exits_on_confirm(self):
        import main

        serial_stub = mock.Mock()
        serial_stub.get_message.return_value = None
        serial_stub.wait_for_confirm.side_effect = [False, True]
        spoken = []
        main._shutdown_done = False
        try:
            with mock.patch.object(main, "_morse_serial_singleton", serial_stub), \
                    mock.patch.object(main, "_live_ai_controller", None), \
                    mock.patch.object(main, "_get_menu_choice", side_effect=["0", "0"]), \
                    mock.patch.object(main, "_speak", side_effect=lambda text, **kw: spoken.append((text, kw))), \
                    mock.patch.object(main, "_setup_live_ai"), \
                    mock.patch.object(main, "shutdown") as shutdown_mock, \
                    mock.patch.dict(main._settings, {"release_profile": "dev"}):
                rc = main.main()
            self.assertEqual(rc, 0)
            shutdown_mock.assert_called_once()
            self.assertTrue(any("Shutdown cancelled" in text for text, _ in spoken))
            self.assertTrue(any("Confirmed. Shutting down." in text for text, _ in spoken))
        finally:
            main._shutdown_done = False


class MenuNavigationTests(unittest.TestCase):
    def test_next_announces_ocr_mode_and_button3_selects_it(self):
        import main

        serial_stub = mock.Mock()
        serial_stub.get_message.return_value = None
        serial_stub.wait_for_raw_button.side_effect = [2, 3]
        tts_stub = mock.Mock()
        spoken = []
        with mock.patch.object(main, "_morse_serial_singleton", serial_stub), \
                mock.patch.object(main, "_live_ai_controller", None), \
                mock.patch.dict(main._modules, {"tts": tts_stub}), \
                mock.patch.object(main, "_speak", side_effect=lambda text, **kw: spoken.append(text)), \
                mock.patch.dict(main._settings, {"enabled_modes": ["1", "2", "3"]}):
            choice = main._get_menu_choice()

        self.assertEqual(choice, "1")
        self.assertIn("OCR mode", spoken)
        self.assertIn("Opening OCR mode.", spoken)
        self.assertGreaterEqual(tts_stub.stop.call_count, 2)

    def test_next_and_back_cycle_enabled_modes_and_wrap_around(self):
        import main

        serial_stub = mock.Mock()
        serial_stub.get_message.return_value = None
        # Next -> OCR mode (0), Next -> Ask assistant (1), Next -> Shutdown (2),
        # Back -> Ask assistant (1), Back -> OCR mode (0), Back -> Shutdown (2),
        # Next -> OCR mode (0), Select -> '1'
        serial_stub.wait_for_raw_button.side_effect = [2, 2, 2, 1, 1, 1, 2, 3]
        spoken = []
        with mock.patch.object(main, "_morse_serial_singleton", serial_stub), \
                mock.patch.object(main, "_live_ai_controller", None), \
                mock.patch.object(main, "_speak", side_effect=lambda text, **kw: spoken.append(text)), \
                mock.patch.dict(main._settings, {"enabled_modes": ["1", "3"]}):
            choice = main._get_menu_choice()

        self.assertEqual(choice, "1")
        mode_announcements = [s for s in spoken if s in ("OCR mode", "Ask assistant", "Shutdown")]
        self.assertEqual(
            mode_announcements,
            ["OCR mode", "Ask assistant", "Shutdown", "Ask assistant", "OCR mode", "Shutdown", "OCR mode"],
        )

    def test_select_before_browsing_prompts_user_and_timeout_returns_none(self):
        import main

        serial_stub = mock.Mock()
        serial_stub.get_message.return_value = None
        serial_stub.wait_for_raw_button.side_effect = [3, None]
        spoken = []
        with mock.patch.object(main, "_morse_serial_singleton", serial_stub), \
                mock.patch.object(main, "_live_ai_controller", None), \
                mock.patch.object(main, "_speak", side_effect=lambda text, **kw: spoken.append(text)):
            choice = main._get_menu_choice()

        self.assertIsNone(choice)
        self.assertTrue(any("Press button 2 for next" in s for s in spoken))


class AskAssistantTests(unittest.TestCase):
    def test_voice_choice_auto_solves_math_before_ai(self):
        import main
        from types import SimpleNamespace

        math_mod = mock.Mock()
        math_mod.solve.return_value = SimpleNamespace(
            ok=True, spoken="42", kind="arithmetic", exact=True, error_code=None
        )
        ai_query = mock.Mock()
        with mock.patch.dict(main._modules, {"voice": mock.Mock(), "ai_query": ai_query, "mathsolver": math_mod}), \
                mock.patch.object(main, "_select_with_buttons", side_effect=["1", "2"]), \
                mock.patch.object(main, "_listen_until_stopped", return_value="what is 25 plus 17"), \
                mock.patch.object(main, "_speak_voice_answer", return_value=False) as speak_answer, \
                mock.patch.object(main, "_speak"):
            main.mode_ask_assistant()

        math_mod.solve.assert_called_once_with("what is 25 plus 17")
        ai_query.ask_ai.assert_not_called()
        speak_answer.assert_called_once_with("42")

    def test_morse_choice_routes_to_morse_input(self):
        import main

        math_mod = mock.Mock()
        math_mod.solve.return_value = mock.Mock(ok=False, error_code="UNSUPPORTED")
        with mock.patch.dict(main._modules, {"ai_query": mock.Mock(), "mathsolver": math_mod}), \
                mock.patch.object(main, "_select_with_buttons", return_value="2"), \
                mock.patch.object(main, "_morse_type_sentence", return_value="HELLO"), \
                mock.patch.object(main, "_ask_ai_cancellable", return_value="Hi there") as ask_ai, \
                mock.patch.object(main, "_deliver_result") as deliver, \
                mock.patch.object(main, "_speak"):
            main.mode_ask_assistant()

        ask_ai.assert_called_once()
        deliver.assert_called_once_with("Hi there")

    def test_voice_repeat_option_replays_answer_before_menu(self):
        import main
        from types import SimpleNamespace

        math_mod = mock.Mock()
        math_mod.solve.return_value = SimpleNamespace(
            ok=True, spoken="42", kind="arithmetic", exact=True, error_code=None
        )
        with mock.patch.dict(main._modules, {"voice": mock.Mock(), "ai_query": mock.Mock(), "mathsolver": math_mod}), \
                mock.patch.object(main, "_select_with_buttons", side_effect=["1", "3", "2"]), \
                mock.patch.object(main, "_listen_until_stopped", return_value="what is 25 plus 17"), \
                mock.patch.object(main, "_speak_voice_answer", return_value=False) as speak_answer, \
                mock.patch.object(main, "_speak"):
            main.mode_ask_assistant()

        self.assertEqual(speak_answer.call_count, 2)
        self.assertEqual(speak_answer.call_args_list, [mock.call("42"), mock.call("42")])
