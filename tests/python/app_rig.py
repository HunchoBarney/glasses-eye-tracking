"""The tray app on simulated glasses, without a screen. SimWorld draws the eyes: no camera is opened.

The app's tests are skipped when PySide6 is not installed."""
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PySide6.QtWidgets import QApplication
except ImportError:
    QApplication = None

from clocks import AppClock

from eyetrack_sdk.camera_plan import CameraPlan, write_profile
from eyetrack_sdk.camera_settings import CameraSettings
from eyetrack_sdk.hotkeys import GlobalHotkeys
from eyetrack_sdk.sim import SCENE_DEVICE, H, SimWorld, W
from eyetrack_sdk.wearers import AppSettings, WearerStore

needs_qt = unittest.skipIf(QApplication is None, "PySide6 is not installed")


def qt_app():
    return QApplication.instance() or QApplication([])


class FakeLogin:
    available = False

    def command(self):
        return None

    def set(self, enabled, command=None):
        raise OSError("not in tests")


class FakePointer:
    def __init__(self):
        self.position, self.moves = (0, 0), []

    def get(self):
        return self.position

    def set(self, point):
        self.moves.append(point)
        return True


@needs_qt
class AppTest(unittest.TestCase):
    """A test that starts the tray app. Time passes only in wait_for and wait."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.data = Path(folder.name)
        self.app = qt_app()
        self.clock = AppClock(self.app)
        self.clock.install(self)
        self.world = SimWorld()

    def start_app(self, **options):
        from eyetrack_sdk.shell.app import TrayApp
        self.pointer = FakePointer()
        shell = TrayApp(self.app, **{"data_dir": self.data, "simulate": self.world, "pointer": self.pointer,
                                     "hotkeys": GlobalHotkeys(user32=None), "login": FakeLogin(), "tray": False,
                                     **options})
        self.addCleanup(shell.quit)
        return shell

    def wait_for(self, condition, seconds, explain=lambda: "it did not happen"):
        if not self.clock.run_until(condition, seconds):
            self.fail(f"After {seconds} s: {explain()}")

    def wait(self, seconds):
        self.clock.run_until(lambda: False, seconds)

    def look_steadily(self):
        """Look at the middle of the screen and lose no pupil."""
        self.world.gaze_override = (.5, .5)
        self.world.detection = {"left": 1., "right": 1.}


class SavedWearerTest(AppTest):
    """Starts with a wearer whose cameras and screen fit are saved."""

    def setUp(self):
        super().setUp()
        cameras = {camera.device_id: camera for camera in self.world.cameras()}
        side = {name: device for device, name in self.world.devices.items()}
        write_profile(self.data / "cameras.json",
                      CameraPlan((cameras[side["right"]], cameras[side["left"]]), cameras[SCENE_DEVICE]))
        settings = CameraSettings(self.data / "cameras.json", self.world.cameras,
                                  read_connection=self.world.connection)
        profile, connections, _ = settings.begin_session()
        settings.confirm(profile, connections)
        self.wearer = WearerStore(self.data / "wearers").create("Priya Raman")
        AppSettings(self.data / "settings.json").set(wearer=self.wearer.id)
        shell = self.start_app(start=False)
        fingerprint = shell.controller.fit.screens.fingerprint(
            SimpleNamespace(profile=profile, eye_mode=settings.eye_mode, detector="v9"), "all")
        shell.quit()
        targets = [(x, y) for y in (0.1, 0.5, 0.9) for x in (0.1, 0.5, 0.9)]
        self.wearer.store.save(fingerprint, {
            "mode": "quick", "feature_mode": "pupil_center", "world_mode": False, "width": 1920, "height": 1080,
            "calibration_id": 4242, "metrics": None,
            "training": [[*pupil_at(target), *pupil_at(target), *target] for target in targets]})

    def everyday_start(self):
        """Start with no window and no click, and wait for the first dot."""
        shell = self.start_app()
        self.wait_for(lambda: shell.first_dot_ns is not None, 10, lambda: "no dot")
        self.assertIsNone(shell.setup_window, "an everyday start opens no window")
        return shell


def pupil_at(gaze):
    """Where SimWorld draws the pupil when the wearer looks there."""
    return ((160 - 120 * (gaze[0] - 0.5)) / (W - 1), (120 + 70 * (gaze[1] - 0.5)) / (H - 1))


class NewWearerTest(AppTest):
    """Starts with no wearer, so setup opens by itself. The cameras' sides are not known yet."""

    def setUp(self):
        super().setUp()
        self.world = SimWorld(left_device=1)
        self.look_steadily()
        self.world.autopilot = lambda *_: None
        self.epoch = 1  # Changes when the glasses are plugged in again.
        self.world.connection = lambda config: str(self.epoch) + config.device_instance_id[-4:]
        self.shell = self.start_app()
        self.window = self.shell.setup_window
        self.flow = self.window.flow
