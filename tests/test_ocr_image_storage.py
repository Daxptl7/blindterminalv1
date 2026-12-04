"""Keep accepted OCR photographs without depending on a mounted Pi USB drive."""
from datetime import datetime, timezone
import errno
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from modules import ocr
from modules.privacy_policy import PRIVATE, PUBLIC, ProcessingPolicy, processing_session


class OCRImageStorageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name) / "data"
        self.frame = np.full((40, 80, 3), (30, 90, 200), dtype=np.uint8)
        self.image = Image.new("RGB", (160, 90), (200, 90, 30))
        config = mock.patch.dict(ocr._config, {
            "ocr_save_images_enabled": True,
            "ocr_image_directory": str(self.directory),
            "ocr_engine": "tesseract",
            "ocr_surya_fallback": False,
            "ocr_guidance_enabled": False,
            "ocr_guidance_rotation": 0,
            "ocr_guidance_mirror": False,
        })
        config.start()
        self.addCleanup(config.stop)
        self.open = mock.patch.object(ocr._camera, "open", return_value=True).start()
        self.capture = mock.patch.object(ocr._camera, "capture", return_value=self.frame).start()
        self.local = mock.patch.object(ocr._tesseract_engine, "extract_text",
                                       return_value="Recognized document text.").start()
        self.addCleanup(mock.patch.stopall)
        session = processing_session(PUBLIC)
        session.__enter__()
        self.addCleanup(session.__exit__, None, None, None)

    def files(self):
        return sorted(self.directory.glob("ocr_*.jpg"))

    def test_default_destination_matches_requested_usb_folder(self):
        with mock.patch("modules.config_loader.load_settings", return_value={}):
            config = ocr._load_config()
        self.assertEqual(config["ocr_image_directory"], "/mnt/aet_usb/data")
        self.assertTrue(config["ocr_save_images_enabled"])

    def test_saves_decodable_jpeg_at_full_resolution(self):
        path = ocr._save_ocr_image(self.image)
        self.assertEqual(path.parent, self.directory)
        with Image.open(path) as stored:
            self.assertEqual(stored.format, "JPEG")
            self.assertEqual(stored.size, self.image.size)
            stored.load()
        self.assertRegex(path.name, r"^ocr_\d{8}T\d{6}_\d{6}Z_.+\.jpg$")

    def test_scans_with_identical_timestamp_cannot_overwrite_each_other(self):
        with mock.patch.object(ocr, "datetime") as clock:
            clock.now.return_value = datetime(2026, 12, 4, 10, 0, tzinfo=timezone.utc)
            first = ocr._save_ocr_image(self.image)
            original = first.read_bytes()
            second = ocr._save_ocr_image(Image.new("RGB", (160, 90), "black"))
        self.assertNotEqual(first, second)
        self.assertEqual(first.read_bytes(), original)
        self.assertEqual(len(self.files()), 2)

    def test_private_processing_does_not_create_files_or_directory(self):
        with processing_session(PRIVATE):
            self.assertIsNone(ocr._save_ocr_image(self.image))
            self.assertEqual(ocr.scan_and_read(), "Recognized document text.")
        self.assertFalse(self.directory.exists())

    def test_offline_processing_can_still_save_images(self):
        with processing_session(ProcessingPolicy(allow_cloud=False)):
            ocr.scan_and_read()
        self.assertEqual(len(self.files()), 1)

    def test_saving_can_be_disabled(self):
        ocr._config["ocr_save_images_enabled"] = False
        self.assertEqual(ocr.scan_and_read(), "Recognized document text.")
        self.assertFalse(self.directory.exists())

    def test_failed_jpeg_write_removes_partial_file(self):
        with mock.patch.object(Image.Image, "save",
                               side_effect=OSError(errno.ENOSPC, "Storage full")):
            with self.assertRaises(OSError):
                ocr._save_ocr_image(self.image)
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_missing_usb_parent_is_not_recreated(self):
        destination = Path(self.temp.name) / "missing-usb" / "data"
        ocr._config["ocr_image_directory"] = str(destination)
        with self.assertRaises(FileNotFoundError):
            ocr._save_ocr_image(self.image)
        self.assertFalse(destination.parent.exists())

    def test_permission_failure_warns_once_and_still_reads(self):
        speak = mock.Mock()
        with mock.patch.object(ocr, "_save_ocr_image", side_effect=PermissionError("Read-only")):
            self.assertEqual(ocr.scan_and_read(speak_fn=speak), "Recognized document text.")
        warnings = [call.args[0] for call in speak.call_args_list
                    if "could not save" in call.args[0]]
        self.assertEqual(len(warnings), 1)
        self.local.assert_called_once()

    def test_image_is_saved_before_recognition_and_survives_no_text(self):
        def recognize(image, **kwargs):
            self.assertEqual(len(self.files()), 1)
            return "No text detected in the image."

        self.local.side_effect = recognize
        self.assertEqual(ocr.scan_and_read(), "No text detected in the image.")
        self.assertEqual(len(self.files()), 1)

    def test_online_failure_and_local_fallback_share_one_saved_image(self):
        ocr._config.update({"ocr_engine": "auto", "ocr_gemini_first": True})
        with mock.patch.object(ocr, "_gemini_key", return_value="test-key"), \
                mock.patch.object(ocr._gemini_engine, "extract_text",
                                  side_effect=ocr.OCRServiceError("service", 503)):
            self.assertEqual(ocr.scan_and_read(), "Recognized document text.")
        self.assertEqual(len(self.files()), 1)

    def test_stored_image_has_same_orientation_and_rgb_order_as_ocr_input(self):
        ocr._config["ocr_guidance_rotation"] = 90
        ocr.scan_and_read()
        recognized = self.local.call_args.args[0]
        with Image.open(self.files()[0]) as stored:
            self.assertEqual(stored.size, (40, 80))
            self.assertEqual(stored.size, recognized.size)
            for actual, expected in zip(stored.getpixel((0, 0)), (200, 90, 30)):
                self.assertLessEqual(abs(actual - expected), 3)

    def test_guided_scan_saves_the_accepted_frame(self):
        ocr._config["ocr_guidance_enabled"] = True
        accepted = np.full((96, 64, 3), 180, dtype=np.uint8)
        with mock.patch("modules.ocr_guidance.guided_capture", return_value=(accepted, "")):
            ocr.scan_and_read(speak_fn=mock.Mock())
        self.capture.assert_not_called()
        with Image.open(self.files()[0]) as stored:
            self.assertEqual(stored.size, (64, 96))

    def test_cancelled_or_failed_capture_does_not_save_a_photo(self):
        self.assertEqual(ocr.scan_and_read(stop_check=lambda: True), "OCR scan cancelled.")
        self.capture.return_value = None
        self.assertIn("capture failed", ocr.scan_and_read())
        self.assertFalse(self.directory.exists())


if __name__ == "__main__":
    unittest.main()
