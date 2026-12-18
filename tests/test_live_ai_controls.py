"""Physical gesture arbitration, including actual unchanged Pico firmware events."""
import queue
import threading
import time
import unittest
from dataclasses import replace
from unittest import mock

from pico_firmware.main import ButtonController
from modules.morse_serial import MorseSerial
from services.live_ai_controls import (
    LiveAIConfig, LiveAIController, LiveAIRequested, LiveButtonRouter, TimedButtonMessage,
)


class SettingsTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch("dotenv.load_dotenv")
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_json_settings_work_without_environment_configuration(self):
        settings = {"live_ai_enabled": True, "live_ai_trigger_count": 6,
                    "live_ai_trigger_window": 4, "live_ai_idle_timeout": 90,
                    "live_ai_free_tier_confirmed": False, "live_ai_output": "speaker",
                    "gemini_live_model": "models/gemini-3.8-live"}
        with mock.patch.dict("os.environ", {}, clear=True):
            config = LiveAIConfig.from_settings(settings)
        self.assertTrue(config.enabled)
        self.assertEqual((config.trigger_count, config.trigger_window, config.idle_timeout), (6, 4, 90))
        self.assertEqual(config.output, "speaker")
        self.assertEqual(config.model, "gemini-3.8-live")
        self.assertFalse(config.free_tier_confirmed)

    def test_json_flags_take_precedence_over_environment(self):
        with mock.patch.dict("os.environ", {"LIVE_AI_ENABLED": "true", "LIVE_AI_FREE_TIER_CONFIRMED": "true"}):
            config = LiveAIConfig.from_settings({"live_ai_enabled": False, "live_ai_free_tier_confirmed": False})
        self.assertFalse(config.enabled)
        self.assertFalse(config.free_tier_confirmed)

    def test_environment_remains_a_fallback_for_missing_json_settings(self):
        with mock.patch.dict("os.environ", {"LIVE_AI_ENABLED": "true", "LIVE_AI_TRIGGER_WINDOW": "4"}):
            config = LiveAIConfig.from_settings({})
        self.assertTrue(config.enabled)
        self.assertEqual(config.trigger_window, 4)

    def test_default_entry_point_loads_existing_settings_file(self):
        with mock.patch("modules.config_loader.load_settings", return_value={"live_ai_enabled": True}) as loader:
            self.assertTrue(LiveAIConfig.from_settings().enabled)
        loader.assert_called_once_with()

    def test_attestation_must_be_a_json_boolean(self):
        with self.assertRaises(ValueError):
            LiveAIConfig.from_settings({"live_ai_free_tier_confirmed": "true"})


class GestureTests(unittest.TestCase):
    def setUp(self):
        self.clock = [0.0]
        self.output = []
        self.config = LiveAIConfig(enabled=True)
        self.router = LiveButtonRouter(self.config, self.output.append, lambda: self.clock[0])

    def send(self, message, when):
        self.clock[0] = when
        self.router.accept(message)

    def gesture(self):
        started = self.clock[0] + .1
        for index in range(5):
            self.send("RAW:3", started + index * .15)
        self.send("WORD_SPACE", started + 1.2)

    def test_first_four_do_not_confirm_space_or_stop_any_mode(self):
        for index in range(4):
            self.send("RAW:3", index * .15)
            if index % 2:
                self.send("CONFIRM", index * .15 + .05)
        self.assertEqual(self.output, [])
        self.assertFalse(self.router.requested.is_set())

    def test_five_press_edges_wait_for_the_final_release(self):
        for index in range(5):
            self.send("RAW:3", index * .15)
        self.assertFalse(self.router.requested.is_set())
        self.send("WORD_SPACE", 1.2)
        self.assertTrue(self.router.requested.is_set())
        self.assertEqual(self.output, [])

    def test_a_held_fifth_press_does_not_activate(self):
        for index in range(5):
            self.send("RAW:3", index * .15)
        self.send("BACKSPACE", 1.0)
        self.assertFalse(self.router.requested.is_set())
        self.assertEqual(self.output, ["RAW:3"] * 5 + ["BACKSPACE"])

    def test_final_release_must_be_inside_the_trigger_window(self):
        for index, when in enumerate((0, .7, 1.4, 2.1, 2.9)):
            self.send("RAW:3", when)
        self.send("WORD_SPACE", 3.6)  # fifth release was at 3.1, too late
        self.assertFalse(self.router.requested.is_set())
        self.assertEqual(self.output, ["RAW:3"] * 5 + ["WORD_SPACE"])

    def test_release_classification_can_arrive_after_the_trigger_window(self):
        for when in (0, .6, 1.2, 1.8, 2.65):
            self.send("RAW:3", when)
        self.send("WORD_SPACE", 3.4)  # fifth release at 2.9, within window
        self.assertTrue(self.router.requested.is_set())
        self.assertEqual(self.output, [])

    def test_original_actions_replay_in_order_when_window_expires(self):
        messages = ["RAW:3", "RAW:3", "CONFIRM", "RAW:3", "WORD_SPACE"]
        for index, message in enumerate(messages):
            self.send(message, index * .2)
        self.clock[0] = 3.01
        self.router.poll()
        self.assertEqual(self.output, messages)
        self.assertEqual(self.output[0].timestamp, 0)
        self.assertEqual(self.output[2].timestamp, .4)

    def test_another_button_resets_counter_and_preserves_its_action(self):
        self.send("RAW:3", 0)
        self.send("WORD_SPACE", .6)
        self.send("RAW:1", .8)
        self.assertEqual(self.output, ["RAW:3", "WORD_SPACE", "RAW:1"])
        for index in range(4):
            self.send("RAW:3", 1 + index * .15)
        self.assertFalse(self.router.requested.is_set())

    def test_timeout_does_not_accumulate_presses_across_windows(self):
        for index in range(4):
            self.send("RAW:3", index * .3)
        self.send("RAW:3", 3.2)
        self.send("WORD_SPACE", 3.8)
        self.assertFalse(self.router.requested.is_set())
        self.assertEqual(self.output, ["RAW:3"] * 4)

    def test_host_duplicate_packets_are_not_distinct_presses(self):
        for index in range(5):
            self.send("RAW:3", index * .005)
        self.send("WORD_SPACE", .6)
        self.clock[0] = 3.1
        self.router.poll()
        self.assertEqual(self.output, ["RAW:3", "WORD_SPACE"])
        self.assertFalse(self.router.requested.is_set())

    def test_one_press_ends_an_active_or_connecting_session(self):
        self.gesture()
        self.send("RAW:3", 1.5)
        self.assertTrue(self.router.stop_requested.is_set())
        self.send("CONFIRM", 1.6)
        self.send("RAW:1", 1.7)
        self.assertEqual(self.output, [])

    def test_sixth_press_ends_session_even_before_release_classification(self):
        for index in range(6):
            self.send("RAW:3", index * .15)
        self.assertTrue(self.router.requested.is_set())
        self.assertTrue(self.router.stop_requested.is_set())

    def test_disable_preserves_events_without_delay(self):
        router = LiveButtonRouter(replace(self.config, enabled=False), self.output.append)
        for message in ("RAW:3", "WORD_SPACE", "BACKSPACE", "CONFIRM"):
            router.accept(message)
        self.assertEqual(self.output, ["RAW:3", "WORD_SPACE", "BACKSPACE", "CONFIRM"])

    def test_pico_reset_cancels_partial_gesture_and_active_session(self):
        self.send("RAW:3", 0)
        self.send("READY", .1)
        self.assertEqual(self.output, ["READY"])
        self.clock[0] = 4
        self.router.poll()
        self.assertEqual(self.output, ["READY"])
        self.gesture()
        self.send("READY", self.clock[0] + .1)
        self.assertTrue(self.router.stop_requested.is_set())

    def test_stop_click_cannot_turn_into_a_main_menu_confirmation(self):
        self.gesture()
        self.router.finish()
        self.send("CONFIRM", 1.3)
        self.send("WORD_SPACE", 1.7)
        self.send("RAW:1", 1.8)
        self.assertEqual(self.output, ["RAW:1"])


class FirmwareIntegrationTests(unittest.TestCase):
    def simulate(self, presses=5, held_last=False, spacing=.06):
        self.now = 0
        output = []
        router = LiveButtonRouter(LiveAIConfig(enabled=True), output.append,
                                  lambda: self.now / 1000)
        firmware = ButtonController(router.accept, lambda a, b: a-b)
        values = [0, 0, 0]

        def advance(duration):
            for _ in range(duration // 5):
                self.now += 5
                firmware.update(values, self.now)
                router.poll()

        for index in range(presses):
            values[2] = 1
            advance(600 if held_last and index == presses-1 else 60)
            values[2] = 0
            advance(int(spacing * 1000))
        advance(600)
        return router, output, advance

    def test_actual_firmware_short_clicks_activate_only_after_fifth_release(self):
        router, output, _ = self.simulate()
        self.assertTrue(router.requested.is_set())
        self.assertFalse(router.stop_requested.is_set())
        self.assertEqual(output, [])

    def test_actual_firmware_hold_never_activates(self):
        router, output, advance = self.simulate(held_last=True)
        advance(3000)
        self.assertFalse(router.requested.is_set())
        self.assertIn("BACKSPACE", output)

    def test_original_double_click_is_replayed(self):
        router, output, advance = self.simulate(presses=2)
        self.assertEqual(output, [])
        advance(3000)
        self.assertEqual(output, ["RAW:3", "RAW:3", "CONFIRM"])


class BridgeAndControllerTests(unittest.TestCase):
    def bridge(self):
        bridge = MorseSerial.__new__(MorseSerial)
        bridge.message_queue = queue.Queue()
        bridge.running = True
        bridge._message_router = None
        return bridge

    def test_pending_activation_unwinds_the_existing_consumer(self):
        bridge = self.bridge()
        router = LiveButtonRouter(LiveAIConfig(enabled=True), bridge.message_queue.put)
        router.requested.set()
        bridge.set_message_router(router)
        with self.assertRaises(LiveAIRequested):
            bridge.get_message(timeout=20)

    def test_delayed_shutdown_confirmation_keeps_original_press_deadline(self):
        bridge = self.bridge()
        bridge._message_router = LiveButtonRouter(LiveAIConfig(enabled=True), bridge.message_queue.put)
        with mock.patch("modules.morse_serial.time.monotonic", side_effect=[10, 10, 10, 16]), \
                mock.patch.object(bridge, "get_message", return_value=TimedButtonMessage("CONFIRM", 14.5)):
            self.assertTrue(bridge.wait_for_confirm(timeout=5))

    def test_two_raw_button3_presses_confirm_shutdown_even_without_confirm_token(self):
        bridge = self.bridge()
        for msg in ("RAW:3", "WORD_SPACE", "RAW:3"):
            bridge.message_queue.put(msg)
        self.assertTrue(bridge.wait_for_confirm(timeout=1))

    def test_single_raw_button3_press_does_not_confirm_shutdown(self):
        bridge = self.bridge()
        for msg in ("RAW:3", "WORD_SPACE"):
            bridge.message_queue.put(msg)
        self.assertFalse(bridge.wait_for_confirm(timeout=0.2))

    def test_controller_releases_normal_audio_before_starting_and_ending_live(self):
        bridge = self.bridge()
        events = []
        service = mock.Mock()
        service.last_error = None
        service.is_active.return_value = False
        service.start_session.side_effect = lambda **kwargs: events.append("start")
        service.stop_session.side_effect = lambda **kwargs: events.append("close")
        controller = LiveAIController(bridge, LiveAIConfig(enabled=True),
            lambda message, **kwargs: events.append(message), lambda: events.append("stop normal"),
            service_factory=lambda: service)
        controller.router.requested.set()
        controller.run_pending()
        self.assertLess(events.index("stop normal"), events.index("start"))
        self.assertLess(events.index("close"), events.index("Live AI conversation ended."))
        self.assertFalse(controller.router.requested.is_set())

    def test_preflight_failure_never_opens_a_session(self):
        from services.live_ai_service import LiveAIError
        bridge = self.bridge()
        service = mock.Mock()
        service.validate.side_effect = LiveAIError("A billing-disabled project is required.")
        speak = mock.Mock()
        controller = LiveAIController(bridge, LiveAIConfig(enabled=True), speak, mock.Mock(),
                                      service_factory=lambda: service)
        controller.router.requested.set()
        controller.run_pending()
        service.start_session.assert_not_called()
        self.assertFalse(controller.router.requested.is_set())
        self.assertIn("billing-disabled", speak.call_args.args[0])

    def test_controller_does_not_open_or_read_a_second_serial_port(self):
        bridge = self.bridge()
        with mock.patch("modules.morse_serial.serial.Serial") as port, \
                mock.patch.object(bridge, "get_message") as reader:
            controller = LiveAIController(bridge, LiveAIConfig(enabled=True), mock.Mock(), mock.Mock())
            controller.start()
            controller.close()
        port.assert_not_called()
        reader.assert_not_called()

    def test_cleanup_failure_does_not_leave_the_main_loop_reserved(self):
        bridge = self.bridge()
        service = mock.Mock(last_error=None)
        service.is_active.return_value = False
        service.stop_session.side_effect = RuntimeError("device driver failed")
        controller = LiveAIController(bridge, LiveAIConfig(enabled=True), mock.Mock(), mock.Mock(),
                                      service_factory=lambda: service)
        controller.router.requested.set()
        controller.run_pending()
        self.assertFalse(controller.router.requested.is_set())
        self.assertFalse(controller._servicing)
        self.assertIsNone(controller.service)


if __name__ == "__main__":
    unittest.main()
