import importlib.util
import os
import subprocess
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

from eyetrack_sdk import vision


class VisionWorkersTests(unittest.TestCase):
    def setUp(self):
        self.cv2 = Mock()
        self.cv2.getNumThreads.return_value = 20
        patches = (patch.dict(sys.modules, cv2=self.cv2), patch.dict(os.environ),
                   patch.object(vision, "_worker_limit", None))
        for stub in patches:
            stub.start()
            self.addCleanup(stub.stop)

    def test_sdk_leaves_the_host_worker_pool_alone(self):
        self.assertIs(vision.opencv(), self.cv2)
        self.cv2.setNumThreads.assert_not_called()

    def test_concurrent_first_use_applies_the_limit_once(self):
        for available, limit in ((20, 4), (2, 2)):
            with self.subTest(available=available), patch.object(os, "process_cpu_count", return_value=available,
                                                                create=True):
                vision.configure_workers()
                with ThreadPoolExecutor(max_workers=3) as pool:
                    calls = [pool.submit(vision.opencv) for _ in range(3)]
                    for call in calls:
                        self.assertIs(call.result(), self.cv2)
                self.cv2.setNumThreads.assert_called_once_with(limit)
                self.cv2.reset_mock()

    def test_smaller_existing_pool_is_not_enlarged(self):
        self.cv2.getNumThreads.return_value = 1
        vision.configure_workers()
        vision.opencv()
        self.cv2.setNumThreads.assert_not_called()


@unittest.skipUnless(importlib.util.find_spec("PySide6"), "PySide6 is not installed")
class DesktopWorkerTests(unittest.TestCase):
    def test_only_the_desktop_entry_point_configures_blas_before_numpy(self):
        source = """
import os
import sys
from eyetrack_sdk.shell import app

assert os.environ["OPENBLAS_NUM_THREADS"] == "8"
assert "numpy" not in sys.modules and "cv2" not in sys.modules
try:
    app.main(["--help"])
except SystemExit as exit:
    assert exit.code == 0
assert os.environ["OPENBLAS_NUM_THREADS"] == "1"
assert "numpy" not in sys.modules and "cv2" not in sys.modules
"""
        env = dict(os.environ, OPENBLAS_NUM_THREADS="8", QT_QPA_PLATFORM="offscreen",
                   PYTHONPATH=str(Path(__file__).resolve().parents[2] / "bindings/python"))
        subprocess.run([sys.executable, "-B", "-c", source], env=env, check=True,
                       stdout=subprocess.DEVNULL, timeout=30)
