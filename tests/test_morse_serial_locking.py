"""Exclusive Pico ownership across startup, standby handoff and reconnect."""
import errno
import os
import unittest
from unittest import mock

import serial
from modules import morse_serial


class SerialOpenTests(unittest.TestCase):
    def test_posix_opens_with_the_standby_listeners_exclusive_lock(self):
        with mock.patch.object(morse_serial.os, "name", "posix"), \
                mock.patch.object(morse_serial.serial, "Serial") as open_port:
            self.assertIs(morse_serial._open_pico_serial("/dev/ttyACM0", 115200),
                          open_port.return_value)
        open_port.assert_called_once_with("/dev/ttyACM0", 115200, timeout=1, exclusive=True)

    def test_non_posix_does_not_request_an_unsupported_lock(self):
        with mock.patch.object(morse_serial.os, "name", "nt"), \
                mock.patch.object(morse_serial.serial, "Serial") as open_port:
            morse_serial._open_pico_serial("COM3", 115200)
        open_port.assert_called_once_with("COM3", 115200, timeout=1)

    def test_busy_port_error_explains_the_standby_launch_conflict(self):
        error = serial.SerialException(errno.EAGAIN, "Could not exclusively lock port")
        with mock.patch.object(morse_serial.serial, "Serial", side_effect=error):
            with self.assertRaisesRegex(serial.SerialException, "already in use.*standby listener") as caught:
                morse_serial._open_pico_serial("/dev/ttyACM0", 115200)
        self.assertEqual(caught.exception.errno, errno.EAGAIN)

    def test_other_serial_failures_retain_their_original_reason(self):
        for code in (errno.EACCES, errno.ENOENT, errno.EIO):
            error = serial.SerialException(code, "Original device error")
            with self.subTest(code=code), \
                    mock.patch.object(morse_serial.serial, "Serial", side_effect=error):
                with self.assertRaises(serial.SerialException) as caught:
                    morse_serial._open_pico_serial("/dev/ttyACM0", 115200)
                self.assertIs(caught.exception, error)

    def test_constructor_uses_locked_open_before_starting_reader(self):
        with mock.patch.object(morse_serial, "find_pico_port", return_value="/dev/ttyACM0"), \
                mock.patch.object(morse_serial, "_open_pico_serial") as open_port, \
                mock.patch.object(morse_serial.threading, "Thread") as thread:
            bridge = morse_serial.MorseSerial()
        open_port.assert_called_once_with("/dev/ttyACM0", 115200)
        self.assertIs(bridge.ser, open_port.return_value)
        thread.return_value.start.assert_called_once()

    def test_constructor_does_not_start_another_reader_when_port_is_busy(self):
        with mock.patch.object(morse_serial, "find_pico_port", return_value="/dev/ttyACM0"), \
                mock.patch.object(morse_serial, "_open_pico_serial", side_effect=serial.SerialException("Busy")), \
                mock.patch.object(morse_serial.threading, "Thread") as thread:
            with self.assertRaises(serial.SerialException):
                morse_serial.MorseSerial()
        thread.assert_not_called()

    def test_reconnect_closes_old_handle_and_locks_redetected_port(self):
        bridge = morse_serial.MorseSerial.__new__(morse_serial.MorseSerial)
        old = bridge.ser = mock.Mock(is_open=True)
        bridge.baudrate = 115200
        with mock.patch.object(morse_serial, "find_pico_port", return_value="/dev/ttyACM1"), \
                mock.patch.object(morse_serial, "_open_pico_serial") as open_port:
            self.assertTrue(bridge._reconnect())
        old.close.assert_called_once()
        open_port.assert_called_once_with("/dev/ttyACM1", 115200)
        self.assertIs(bridge.ser, open_port.return_value)

    def test_busy_reconnect_keeps_no_unlocked_handle(self):
        bridge = morse_serial.MorseSerial.__new__(morse_serial.MorseSerial)
        old = bridge.ser = mock.Mock(is_open=True)
        bridge.baudrate = 115200
        with mock.patch.object(morse_serial, "find_pico_port", return_value="/dev/ttyACM0"), \
                mock.patch.object(morse_serial, "_open_pico_serial", side_effect=serial.SerialException("Busy")):
            self.assertFalse(bridge._reconnect())
        old.close.assert_called_once()
        self.assertIsNone(bridge.ser)


@unittest.skipUnless(os.name == "posix", "Requires a POSIX pseudo-terminal")
class RealSerialLockTests(unittest.TestCase):
    def setUp(self):
        import pty
        self.master, self.slave = pty.openpty()
        self.addCleanup(os.close, self.master)
        self.addCleanup(os.close, self.slave)
        self.port = os.ttyname(self.slave)

    def test_standby_blocks_competing_app_then_releases_port_for_handoff(self):
        with serial.Serial(self.port, 115200, timeout=.1, exclusive=True) as standby:
            with self.assertRaisesRegex(serial.SerialException, "already in use"):
                morse_serial._open_pico_serial(self.port, 115200)
            self.assertTrue(standby.is_open)
        with morse_serial._open_pico_serial(self.port, 115200) as product:
            os.write(self.master, b"RAW:1\n")
            self.assertEqual(product.readline(), b"RAW:1\n")

    def test_app_blocks_standby_reopening_until_the_product_closes(self):
        with morse_serial._open_pico_serial(self.port, 115200):
            with self.assertRaises(serial.SerialException):
                serial.Serial(self.port, 115200, timeout=.1, exclusive=True)
        with serial.Serial(self.port, 115200, timeout=.1, exclusive=True) as standby:
            self.assertTrue(standby.is_open)


if __name__ == "__main__":
    unittest.main()
