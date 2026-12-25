"""Exercise exclusive audio-device ownership without real audio hardware."""
import importlib.util
import threading
import unittest
from pathlib import Path
from unittest import mock

from modules import tts


class TTSDeviceLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.pg = mock.Mock()
        self.opened = False
        self.pg.mixer.get_init.side_effect = lambda: (
            (24000, -16, 1) if self.opened else None)
        self.pg.mixer.init.side_effect = lambda **kwargs: self.set_open(True)
        self.pg.mixer.quit.side_effect = lambda: self.set_open(False)
        self.pg.mixer.music.get_busy.return_value = False
        self.pg.mixer.get_busy.return_value = False
        self.manager = tts.TTSManager.__new__(tts.TTSManager)
        self.manager.running = True
        self.manager._proc_lock = threading.Lock()
        self.manager._proc = None

    def set_open(self, value):
        self.opened = value

    def test_import_does_not_reserve_default_output(self):
        spec = importlib.util.spec_from_file_location(
            "tts_import_check", Path(tts.__file__))
        module = importlib.util.module_from_spec(spec)
        with mock.patch.dict("sys.modules", {"pygame": self.pg}), \
                mock.patch("modules.config_loader.load_settings", return_value={}), \
                mock.patch("subprocess.run", return_value=mock.Mock(stdout="")):
            spec.loader.exec_module(module)
        self.assertTrue(module.PYGAME_AVAILABLE)
        self.pg.mixer.init.assert_not_called()

    def test_pygame_releases_output_after_mp3_and_wav(self):
        for fmt in ("mp3", "wav"):
            with self.subTest(fmt=fmt), \
                    mock.patch.object(tts, "PYGAME_AVAILABLE", True), \
                    mock.patch.object(tts, "pygame", self.pg, create=True):
                self.assertTrue(self.manager._play_pygame(b"audio", fmt))
                self.assertFalse(self.opened)
        self.assertEqual(self.pg.mixer.init.call_count, 2)
        self.assertEqual(self.pg.mixer.quit.call_count, 2)
        self.pg.mixer.music.load.assert_called_once()
        self.pg.mixer.Sound.assert_called_once()

    def test_pygame_releases_output_when_playback_fails(self):
        self.pg.mixer.music.load.side_effect = RuntimeError("bad audio")
        with mock.patch.object(tts, "PYGAME_AVAILABLE", True), \
                mock.patch.object(tts, "pygame", self.pg, create=True):
            self.assertFalse(self.manager._play_pygame(b"bad", "mp3"))
        self.assertFalse(self.opened)
        self.pg.mixer.quit.assert_called_once()

    def test_pygame_init_failure_allows_next_backend(self):
        self.pg.mixer.init.side_effect = RuntimeError("no default output")
        with mock.patch.object(tts, "PYGAME_AVAILABLE", True), \
                mock.patch.object(tts, "pygame", self.pg, create=True):
            self.assertFalse(self.manager._play_pygame(b"audio", "wav"))
        self.assertFalse(self.opened)

    def test_routed_player_releases_existing_mixer_before_opening_card(self):
        self.opened = True

        def open_player(command, **kwargs):
            # Model an exclusive ALSA card: opening aplay while SDL owns it
            # would return the Device or resource busy error seen on the Pi.
            self.assertFalse(self.opened, "SDL still owns the output card")
            self.assertEqual(command[command.index("-D") + 1], "plughw:3,0")
            proc = mock.Mock(returncode=0)
            proc.communicate.return_value = ("", "")
            return proc

        with mock.patch.object(tts, "PYGAME_AVAILABLE", True), \
                mock.patch.object(tts, "pygame", self.pg, create=True), \
                mock.patch.object(tts.shutil, "which", side_effect=lambda name: (
                    "/usr/bin/aplay" if name == "aplay" else None)), \
                mock.patch.object(tts.subprocess, "Popen", side_effect=open_player) as player:
            self.assertTrue(self.manager._play_routed(b"wav", "wav", "plughw:3,0"))
        self.pg.mixer.quit.assert_called_once()
        player.assert_called_once()

    def test_routed_playback_works_without_pygame(self):
        proc = mock.Mock(returncode=0)
        proc.communicate.return_value = ("", "")
        with mock.patch.object(tts, "PYGAME_AVAILABLE", False), \
                mock.patch.object(tts.shutil, "which", side_effect=lambda name: (
                    "/usr/bin/aplay" if name == "aplay" else None)), \
                mock.patch.object(tts.subprocess, "Popen", return_value=proc):
            self.assertTrue(self.manager._play_routed(b"wav", "wav", "plughw:3,0"))

    def test_default_player_does_not_retry_failed_configured_card(self):
        proc = mock.Mock(returncode=0)
        with mock.patch.object(tts, "IS_MACOS", False), \
                mock.patch.object(tts, "PYGAME_AVAILABLE", False), \
                mock.patch.object(tts, "_current_device", "plughw:3,0"), \
                mock.patch.object(tts.shutil, "which", side_effect=lambda name: (
                    "/usr/bin/aplay" if name == "aplay" else None)), \
                mock.patch.object(tts.subprocess, "Popen", return_value=proc) as player:
            self.assertTrue(self.manager._play_system(b"wav", "wav"))
        command = player.call_args.args[0]
        self.assertEqual(command[:2], ["/usr/bin/aplay", "-q"])
        self.assertNotIn("-D", command)
        self.assertNotIn("plughw:3,0", command)

    def test_missing_speaker_uses_default_instead_of_first_hdmi_card(self):
        with mock.patch.object(tts, "IS_MACOS", False), \
                mock.patch.object(tts, "_AVAILABLE_OUTPUTS", ["plughw:0,0", "plughw:1,0"]):
            self.assertEqual(tts._validate_device("plughw:3,0", "Speaker", 0), "default")

    def test_missing_earphone_remains_disabled(self):
        with mock.patch.object(tts, "IS_MACOS", False), \
                mock.patch.object(tts, "_AVAILABLE_OUTPUTS", ["plughw:0,0"]):
            self.assertIsNone(tts._validate_device("plughw:2,0", "Earphone", 0,
                                                  avoid="plughw:0,0"))

    def test_connected_earphone_overrides_speaker_and_blocks_speaker_fallback(self):
        with mock.patch.object(tts, "IS_MACOS", False), \
                mock.patch.object(tts, "SPEAKER_DEVICE", "plughw:3,0"), \
                mock.patch.object(tts, "EARPHONE_DEVICE", "plughw:2,0"), \
                mock.patch.object(tts, "_alsa_playback_devices", return_value=["plughw:2,0", "plughw:3,0"]):
            self.assertEqual(tts.connected_earphone_device(), "plughw:2,0")
            self.assertEqual(tts.resolve_output_device(None), "plughw:2,0")
            self.assertEqual(tts.resolve_output_device("plughw:3,0"), "plughw:2,0")

            self.manager._speaking = threading.Event()
            self.manager._generation = 0
            with mock.patch.object(self.manager, "_synthesize", return_value=(b"wav", "wav")), \
                    mock.patch.object(self.manager, "_play_routed", return_value=True) as routed, \
                    mock.patch.object(self.manager, "_play_pygame") as pg_play, \
                    mock.patch.object(self.manager, "_play_system") as sys_play:
                self.assertTrue(self.manager._deliver("Menu prompt", "en", "plughw:3,0"))
            routed.assert_called_once_with(b"wav", "wav", "plughw:2,0")
            pg_play.assert_not_called()
            sys_play.assert_not_called()

            with mock.patch.object(self.manager, "_synthesize", return_value=(b"wav", "wav")), \
                    mock.patch.object(self.manager, "_play_routed", return_value=False), \
                    mock.patch.object(self.manager, "_play_pygame") as pg_play, \
                    mock.patch.object(self.manager, "_play_system") as sys_play, \
                    mock.patch.object(self.manager, "_play_pyttsx3_direct") as direct:
                with self.assertRaises(tts.AudioRoutingError):
                    self.manager._deliver("Menu prompt", "en", "plughw:3,0")
            pg_play.assert_not_called()
            sys_play.assert_not_called()
            direct.assert_not_called()

    def test_earcons_route_strictly_to_connected_earphones(self):
        proc = mock.Mock(returncode=0)
        with mock.patch.object(tts, "resolve_output_device", return_value="plughw:3,0"), \
                mock.patch.object(tts, "connected_earphone_device", return_value="plughw:3,0"), \
                mock.patch.object(tts.shutil, "which", return_value="/usr/bin/aplay"), \
                mock.patch.object(tts.subprocess, "run", return_value=proc) as run_cmd:
            for kind in ("ready", "thinking", "error"):
                self.assertTrue(tts.play_earcon(kind))
        self.assertEqual(run_cmd.call_count, 3)
        self.assertTrue(all(c.args[0][:4] == ["/usr/bin/aplay", "-q", "-D", "plughw:3,0"]
                            for c in run_cmd.call_args_list))
        self.assertFalse(tts.play_earcon("unknown"))


if __name__ == "__main__":
    unittest.main()
