"""The tray app on a simulated rig, headless (Qt offscreen). Skipped when
PySide6 is not installed. No camera is opened: SimWorld draws the eyes."""
import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QImage, QPainter
    from PySide6.QtWidgets import QApplication
except ImportError:
    QApplication = None

from eyetrack_sdk.calibration_store import CalibrationStore
from eyetrack_sdk.camera_settings import CameraSettings
from eyetrack_sdk.hotkeys import GlobalHotkeys
from eyetrack_sdk.onboarding import CameraPlan, write_profile
from eyetrack_sdk.wearers import AppSettings, WearerStore

APP = None


def setUpModule():
    global APP
    if QApplication is None:
        raise unittest.SkipTest("PySide6 is not installed")
    APP = QApplication.instance() or QApplication([])


def pump(condition, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        APP.processEvents()
        if condition():
            return True
        time.sleep(0.005)
    return False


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


def _observed(gaze):
    from eyetrack_sdk.sim import H, W
    return ((160 - 120 * (gaze[0] - 0.5)) / (W - 1), (120 + 70 * (gaze[1] - 0.5)) / (H - 1))


@unittest.skipIf(QApplication is None, "PySide6 is not installed")
class OverlayTests(unittest.TestCase):
    def test_controller_states_map_to_the_dot_look(self):
        from eyetrack_sdk.shell.overlay import OPACITIES, SIZES, DotOverlay
        overlay = DotOverlay(size="large", opacity="low")
        self.addCleanup(overlay.close)
        screen = APP.primaryScreen().geometry()
        point = (screen.center().x(), screen.center().y())
        for state in ("tracking", "one_eye", "uncertain", "blink", "lost", "error"):
            overlay.present(point, state=state, halo_px=40.0, opacity=0.55, edge=1.0)
            look = next(window.look for window in overlay.windows.values() if window.isVisible())
            self.assertEqual((look["state"], look["halo"], look["edge"]), (state, 40.0, 1.0))
            self.assertAlmostEqual(look["opacity"], 0.55 * OPACITIES["low"])
            self.assertEqual(look["scale"], SIZES["large"])
            self.assertTrue(overlay.visible)
        overlay.present(point, state="motion", opacity=1.0)
        self.assertEqual(next(iter(overlay.windows.values())).look["opacity"], 1.0)
        for hidden in ({"opacity": 0.0}, {"point": None}):
            overlay.present(hidden.get("point", point), opacity=hidden.get("opacity", 1.0))
            self.assertFalse(overlay.visible)
        overlay.hidden_by_user = True
        overlay.present(point)
        self.assertFalse(overlay.visible)

    def test_each_state_paints_its_own_look(self):
        from eyetrack_sdk.shell.overlay import paint_dot

        def render(state, halo=40):
            image = QImage(120, 120, QImage.Format.Format_ARGB32_Premultiplied)
            image.fill(Qt.GlobalColor.transparent)
            painter = QPainter(image)
            paint_dot(painter, QPointF(60, 60), state, halo)
            painter.end()
            return image

        tracking, lost, error = render("tracking"), render("lost"), render("error")
        self.assertGreater(tracking.pixelColor(60, 22).alpha(), 0, "the halo shows the error estimate")
        self.assertEqual(error.pixelColor(60, 22).alpha(), 0, "an error has no halo")
        self.assertNotEqual(lost, tracking, "lost is dashed")
        self.assertNotEqual(error, lost)
        self.assertGreater(render("tracking", 50).pixelColor(60, 15).alpha(), 0)
        self.assertEqual(render("tracking", 16).pixelColor(60, 15).alpha(), 0, "the halo grows with the error")


@unittest.skipIf(QApplication is None, "PySide6 is not installed")
class TrayAppSimulationTests(unittest.TestCase):
    """A saved wearer and mapping, then everyday starts: no window, no click."""

    def setUp(self):
        from eyetrack_sdk.sim import SCENE_DEVICE, SimWorld
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.data = Path(folder.name)
        self.world = SimWorld()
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
        shell = self.shell(start=False)
        fingerprint = shell.controller._fingerprint(SimpleNamespace(profile=profile, eye_mode=settings.eye_mode),
                                                    False, None)
        shell.quit()
        targets = [(x, y) for y in (0.1, 0.5, 0.9) for x in (0.1, 0.5, 0.9)]
        self.wearer.store.save(fingerprint, {
            "mode": "quick", "feature_mode": "pupil_center", "world_mode": False, "width": 1920, "height": 1080,
            "calibration_id": 4242, "metrics": None,
            "training": [[*_observed(target), *_observed(target), *target] for target in targets]})

    def shell(self, **options):
        from eyetrack_sdk.shell.app import TrayApp
        self.pointer = FakePointer()
        shell = TrayApp(APP, data_dir=self.data, simulate=self.world, pointer=self.pointer,
                        hotkeys=GlobalHotkeys(user32=None), login=FakeLogin(), tray=False, **options)
        return shell

    def everyday(self):
        shell = self.shell()
        self.addCleanup(shell.quit)
        started = time.monotonic_ns()
        self.assertTrue(pump(lambda: "first_dot_ns" in shell.measure, 15), "no dot within 15 s")
        self.assertIsNone(shell.setup_window, "an everyday start opens no window")
        self.assertLess((shell.measure["first_dot_ns"] - started) / 1e9, 10)
        return shell

    def test_everyday_start_shows_the_dot_with_zero_clicks_and_says_tracking(self):
        shell = self.everyday()
        self.assertTrue(shell.controller.has_mapping)
        self.assertTrue(pump(lambda: shell.status()["title"] == "Tracking", 3), shell.status())
        self.assertTrue(shell.overlay.visible)

    def test_fix_offset_moves_the_dot_onto_the_pointer_and_survives_a_restart(self):
        shell = self.everyday()
        self.world.gaze_override = (0.5, 0.5)
        self.assertTrue(pump(lambda: shell.controller.gaze_pixel() is not None, 5))
        pump(lambda: False, 1.0)
        gaze = shell.controller.gaze_pixel()
        self.pointer.position = (gaze[0] + 40, gaze[1] - 20)
        offset = shell.fix_offset()
        self.assertIsNotNone(offset)
        self.assertNotEqual(offset, (0.0, 0.0))
        self.assertEqual(CalibrationStore(self.data / "wearers", wearer=self.wearer.id).offset(), tuple(offset))
        shell.quit()
        again = self.everyday()
        self.assertEqual(tuple(again.controller.gaze_offset), tuple(offset))

    def test_shortcuts_hide_the_dot_pause_and_jump_the_pointer(self):
        shell = self.everyday()
        self.world.gaze_override = (0.5, 0.5)
        self.assertTrue(pump(lambda: shell.controller.gaze_pixel() is not None, 5))
        shell.hotkey("jump_pointer")
        self.assertEqual(len(self.pointer.moves), 1)
        shell.hotkey("toggle_dot")
        self.assertFalse(shell.settings["show_dot"])
        pump(lambda: False, 0.3)
        self.assertFalse(shell.overlay.visible)
        shell.hotkey("toggle_dot")
        self.assertTrue(pump(lambda: shell.overlay.visible, 3))
        shell.hotkey("pause")
        self.assertTrue(pump(lambda: shell.controller.runtime is None, 5))
        shell._status = None
        self.assertEqual(shell.status()["title"], "Paused")
        shell.hotkey("pause")
        self.assertTrue(pump(lambda: shell.controller.has_mapping, 10))

    def test_first_run_without_a_wearer_opens_setup_and_never_offers_the_obsbot(self):
        (self.data / "settings.json").unlink()
        self.wearer.store.delete()
        shell = self.shell()
        self.addCleanup(shell.quit)
        self.assertIsNotNone(shell.setup_window)
        flow = shell.setup_window.flow
        self.assertEqual(flow.step, "connect")
        self.assertTrue(pump(lambda: flow.plan is not None, 3))
        self.assertTrue(flow.plan.found)
        self.assertTrue(all("OBSBOT" not in camera.name for camera in flow.plan.eyes + (flow.plan.world,)))
        self.assertEqual(shell.status()["title"], "Not set up")


if __name__ == "__main__":
    unittest.main()
