"""The local error log: what it keeps, what it removes and how large it grows."""
import io
import logging
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from eyetrack_sdk import error_log


class ErrorLogTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name) / "EyeTrack"
        hooks = sys.excepthook, threading.excepthook
        self.addCleanup(self.restore_hooks, *hooks)
        sys.excepthook = threading.excepthook = lambda *_: None
        self.handler = error_log.start_error_log(self.folder)
        self.addCleanup(self.handler.close)
        self.addCleanup(logging.getLogger("eyetrack_sdk").removeHandler, self.handler)
        self.logger = logging.getLogger("eyetrack_sdk.some_module")

    @staticmethod
    def restore_hooks(uncaught, uncaught_in_thread):
        sys.excepthook, threading.excepthook = uncaught, uncaught_in_thread

    def text(self):
        path = self.folder / error_log.FILE_NAME
        return path.read_text(encoding="utf-8") if path.exists() else ""

    def test_a_quiet_run_writes_no_file(self):
        self.logger.info("Nothing is wrong")
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_a_handled_error_keeps_its_cause_and_line(self):
        try:
            1 / 0  # noqa: B018 - It is here to fail.
        except ZeroDivisionError:
            self.logger.warning("Preview stopped", exc_info=True)
        text = self.text()
        self.assertIn("WARNING eyetrack_sdk.some_module: Preview stopped", text)
        self.assertIn("ZeroDivisionError", text)
        self.assertIn("test_error_log.py, line", text)

    def test_names_folders_and_camera_ids_are_removed(self):
        messages = (
            r"[Errno 13] Permission denied: 'C:\\Users\\Sam Lee\\AppData\\EyeTrack\\wearers\\sam-lee.json'",
            r'File "C:\Users\Sam Lee\project\app.py", line 3',
            r'''[Errno 13] Permission denied: "C:\\Users\\Sam O'Lee\\sam-lee.json"''',
            r"Could not read C:\Users\Sam Lee\wearers\sam-lee.json today",
            r"Could not read \\nas\Users\Sam Lee\sam-lee.json today",
            "[Errno 2] No such file: '/home/sam-lee/wearers/sam-lee.json'",
            r"\\?\usb#vid_32e4&pid_9230&mi_00#7&1a2b3c&0&0000#{guid} is missing",
            r"USB\VID_32E4&PID_9230&MI_00\7&1A2B3C&0&0000 is missing",
        )
        for message in messages:
            with self.subTest(message=message):
                cleaned = error_log.without_private_text(message)
                for private in ("sam", "users", "home", "vid_", "1a2b3c"):
                    self.assertNotIn(private, cleaned.casefold())
        self.assertEqual(error_log.without_private_text(messages[1]), "File app.py, line 3")
        self.assertEqual(error_log.without_private_text("Right eye camera could not open: Camera is busy."),
                         "Right eye camera could not open: Camera is busy.")

    def test_one_place_failing_every_tick_is_written_once_a_minute(self):
        with patch("logging.time.time_ns", return_value=0) as clock:
            for tick in range(200):
                clock.return_value = tick * 16_000_000
                self.logger.warning("The same place, tick %d", tick)
            self.logger.warning("Another place")
            self.assertEqual(self.text().count("The same place"), 1)
            self.assertEqual(self.text().count("Another place"), 1)

    def test_uncaught_exceptions_are_kept_in_every_thread(self):
        def fail():
            raise RuntimeError("Worker failed")

        worker = threading.Thread(target=fail, name="eyetrack-test")
        worker.start()
        worker.join()
        try:
            raise ValueError("Click failed")
        except ValueError:
            sys.excepthook(*sys.exc_info())
        text = self.text()
        self.assertIn("thread eyetrack-test", text)
        self.assertIn("RuntimeError: Worker failed", text)
        self.assertIn("ValueError: Click failed", text)

    def test_the_log_stays_small(self):
        with patch.object(error_log, "REPEAT_AFTER_S", 0):
            for _ in range(40):
                self.logger.warning("x" * 30_000)
        files = list(self.folder.iterdir())
        self.assertEqual({path.name for path in files}, {error_log.FILE_NAME, error_log.OLD_FILE_NAME})
        self.assertLessEqual(sum(path.stat().st_size for path in files), 2 * error_log.MAX_BYTES)
        self.assertIn("x" * 30_000, self.text())

    def test_a_full_log_from_an_earlier_run_makes_room_for_the_new_error(self):
        path = self.folder / error_log.FILE_NAME
        path.write_text("old" * (error_log.MAX_BYTES // 3), encoding="utf-8")
        self.logger.warning("New error")
        self.assertIn("New error", self.text())
        self.assertNotIn("old", self.text())
        self.assertIn("old", (self.folder / error_log.OLD_FILE_NAME).read_text(encoding="utf-8"))

    def test_a_message_that_cannot_be_written_never_reaches_the_app(self):
        with patch("sys.stderr", io.StringIO()):
            self.logger.warning("Not a number: %d", "text")
            self.logger.warning("Lone surrogate: \ud800")
        self.logger.warning("The next error")
        self.assertIn("The next error", self.text())

    def test_a_log_file_that_cannot_be_opened_never_stops_the_app(self):
        (self.folder / error_log.FILE_NAME).mkdir()
        with patch("sys.stderr", io.StringIO()):
            self.logger.warning("Nowhere to write this")

    def test_the_log_does_not_load_network_modules(self):
        loaded = subprocess.run(
            [sys.executable, "-c", "import sys, eyetrack_sdk.error_log; print('socket' in sys.modules)"],
            env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}, capture_output=True, text=True, check=True)
        self.assertEqual(loaded.stdout.strip(), "False")

    def test_an_unwritable_folder_never_stops_the_app(self):
        blocked = self.folder / "file"
        blocked.write_text("")
        self.assertIsNone(error_log.start_error_log(blocked / "EyeTrack"))


if __name__ == "__main__":
    unittest.main()
