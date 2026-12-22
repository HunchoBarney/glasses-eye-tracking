"""The tray app on a simulated rig, headless (Qt offscreen). Skipped when
PySide6 is not installed. No camera is opened: SimWorld draws the eyes."""
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import NotRequired, get_args, get_origin, get_type_hints, is_typeddict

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
class ImportTests(unittest.TestCase):
    def test_source_text_only_the_engine_needs_is_not_kept_in_memory(self):
        kept = subprocess.run(
            [sys.executable, "-c", "import linecache, eyetrack_sdk.shell.app\n"
             "print(*(name for name, entry in linecache.cache.items() if len(entry) == 4), sep='\\n')"],
            env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}, capture_output=True, text=True, check=True)
        names = {Path(line).name for line in kept.stdout.splitlines()}
        self.assertIn("setup_window.py", names, "PySide6 still reads what is imported after it")
        self.assertFalse(names & {"tracking.py", "statistics.py"})


@unittest.skipIf(QApplication is None, "PySide6 is not installed")
class OverlayTests(unittest.TestCase):
    def test_launcher_prefers_both_release_builds_before_debug_postfix(self):
        from eyetrack_sdk.shell.cameras import LIBRARY_CANDIDATES
        self.assertEqual([(item.parent.name, item.name) for item in LIBRARY_CANDIDATES],
                         [("Release", "eyetrack_sdk.dll")] * 2 + [("Debug", "eyetrack_sdkd.dll")] * 2)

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
        fingerprint = shell.controller.screens.fingerprint(
            SimpleNamespace(profile=profile, eye_mode=settings.eye_mode), "all")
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
        self.assertTrue(pump(lambda: shell.first_dot_ns is not None, 15), "no dot within 15 s")
        self.assertIsNone(shell.setup_window, "an everyday start opens no window")
        self.assertLess((shell.first_dot_ns - started) / 1e9, 10)
        return shell

    def test_everyday_start_shows_the_dot_with_zero_clicks_and_says_tracking(self):
        shell = self.everyday()
        self.assertTrue(shell.controller.has_mapping)
        self.assertTrue(pump(lambda: shell.status().title == "Tracking", 3), shell.status())
        self.assertTrue(shell.overlay.visible)

    def assert_described(self, value, kind):
        """Every key is in the type, and every key the type requires is there."""
        fields = get_type_hints(kind, include_extras=True)
        optional = {name for name, hint in fields.items() if get_origin(hint) is NotRequired}
        self.assertLessEqual(value.keys(), fields.keys())
        self.assertLessEqual(fields.keys() - optional, value.keys())
        for name, hint in fields.items():
            nested = next((part for part in (hint, *get_args(hint)) if is_typeddict(part)), None)
            if nested and value.get(name) is not None:
                rows = value[name].values() if get_origin(hint) is dict else (value[name],)
                for row in rows:
                    self.assert_described(row, nested)

    def test_the_published_state_is_what_its_type_says(self):
        from eyetrack_sdk.app_state import AppState
        shell = self.everyday()
        shell.controller.tick()
        self.assertEqual(set(shell.controller.state["cameras"]), {"left_eye", "right_eye"})
        self.assert_described(shell.controller.state, AppState)
        self.world.detection = {"left": 1, "right": 1}
        self.assertTrue(pump(lambda: shell.controller.state["readiness"]["can_calibrate"], 5))
        shell.screen_fit.start("main")
        self.assertTrue(pump(lambda: shell.controller.state["calibration"]["collection"]["phase"] == "capture", 8))
        self.assert_described(shell.controller.state, AppState)
        self.world.plugged = False
        self.assertTrue(pump(lambda: shell.controller.connection_state == "error", 5))
        self.assert_described(shell.controller.state, AppState)

    def test_one_failed_drawing_changes_nothing_the_wearer_sees_for_long(self):
        from unittest.mock import patch
        shell = self.everyday()
        self.assertTrue(pump(lambda: shell.status().title == "Tracking", 3), shell.status())
        with patch("eyetrack_sdk.shell.overlay.DotWindow.place", side_effect=RuntimeError("one-off")) as place,                 self.assertLogs("eyetrack_sdk.app_controller", "ERROR"):
            self.assertTrue(pump(lambda: place.called, 2))
        self.assertTrue(shell.controller.has_mapping)
        self.assertTrue(pump(lambda: shell.overlay.visible and shell.status().title == "Tracking", 2),
                        shell.status())

    def test_head_movement_uses_only_opt_in_scene_and_holds_when_hidden(self):
        from dataclasses import replace
        from unittest.mock import Mock, patch
        import cv2
        import numpy as np
        from eyetrack_sdk import Orientation, PixelFormat
        from eyetrack_sdk.capture import CapturedFrame
        from eyetrack_sdk.samples import CameraRole, FrameMetadata
        from eyetrack_sdk.sim import now_ts

        self.world.detection = {"left": 1., "right": 1.}
        self.world.gaze_override = (.5, .5)
        self.world.scene = Mock()
        pixels = None
        sequence = 0

        def read(timeout_ms):
            nonlocal sequence
            time.sleep(.014)
            if pixels is None:
                return None
            sequence += 1
            metadata = FrameMetadata(3, sequence, 4, 1280, 720, PixelFormat.BGR24, Orientation.IDENTITY,
                                     CameraRole.WORLD, now_ts())
            return CapturedFrame(pixels, metadata, 3840, 0)

        def frame(content, shift=0):
            image = np.full((720, 1280), 150, np.uint8)
            image[180:540, 320+shift:960+shift] = 15
            image[190:525, 330+shift:950+shift] = cv2.resize(content, (620, 335))
            return cv2.cvtColor(cv2.flip(image, -1), cv2.COLOR_GRAY2BGR).tobytes()

        self.world.scene.read.side_effect = read
        shell = self.everyday()
        self.world.scene.read.assert_not_called()
        initial = self.wearer.store.load()
        shell.open_settings("cameras")
        controls = shell.settings_window.body
        with patch("eyetrack_sdk.head_motion.CameraCapture", side_effect=AssertionError("Real camera")) as camera:
            controls.motion.click()
            motion = shell.head_movement.current()
            self.assertIsNotNone(motion)
            self.assertTrue(pump(lambda: motion.tags is not None, 5))
            panel = shell.head_movement.alignment
            panel.resize(960, 540)
            image = QImage(960, 540, QImage.Format.Format_Grayscale8)
            panel.render(image)
            tagged = frame(np.frombuffer(image.bits(), np.uint8).reshape(540, 960))
            pixels = tagged

            def aligned():
                self.world.gaze_override = motion.target
                return shell.head_movement.alignment is None

            self.assertTrue(pump(aligned, 12), motion.problem)
            self.assertFalse(motion.registering)
            page = np.full((540, 960), 240, np.uint8)
            pixels = frame(page)
            self.assertTrue(pump(lambda: shell.status().title == "Head movement on", 3), motion.problem)
            for shift in range(-6, -61, -6):
                self.world.gaze_override = (.5 + shift/620, .5)
                pixels = frame(page, shift)
                previous = sequence
                self.assertTrue(pump(lambda: sequence >= previous+3, 1))
            self.assertTrue(pump(lambda: motion.fresh and
                                 abs(shell.controller.desktop_dot.shown.view.point[0] - .5) < .035, 3), motion.problem)
            self.world.gaze_override = (.65 - 60/620, .5)
            self.assertTrue(pump(lambda: motion.fresh and
                                 abs(shell.controller.desktop_dot.shown.view.point[0] - .65) < .035, 3), motion.problem)
            self.assertFalse(shell.can_point())
            self.assertIsNone(shell.pointer_actions.jump())
            self.assertIsNone(shell.pointer_actions.adjust())
            self.assertEqual(self.pointer.moves, [])
            pixels = bytes(len(pixels))
            self.assertTrue(pump(lambda: shell.status().title == "Gaze on hold", 3))
            self.assertTrue(shell.overlay.visible)
            self.assertFalse(shell.can_point())
            self.assertEqual(shell.controller.dot_status["state"], "lost")
            self.world.gaze_override = (.5, .5)
            shell.head_movement.realign()
            pixels = tagged
            self.assertTrue(pump(lambda: shell.head_movement.alignment is None and motion.fresh, 5), motion.problem)
            shell.head_movement.stop()
            self.assertTrue(pump(lambda: not motion.thread.is_alive() and shell.can_point(), 4))
            self.assertEqual(self.wearer.store.load(), initial)
            shell.head_movement.start()
            again = shell.head_movement.current()
            self.assertTrue(pump(lambda: again.tags is not None, 3))
            self.assertEqual(again.target, (.5, .5))
            shell.head_movement.alignment.close()
            self.assertIsNone(shell.head_movement.current())
            self.assertTrue(pump(lambda: not again.thread.is_alive(), 3))
            camera.assert_not_called()

    def test_fix_offset_moves_the_dot_onto_the_pointer_and_survives_a_restart(self):
        shell = self.everyday()
        self.world.gaze_override = (0.5, 0.5)
        self.assertTrue(pump(lambda: shell.controller.gaze_pixel() is not None, 5))
        pump(lambda: False, 1.0)
        gaze = shell.controller.gaze_pixel()
        self.pointer.position = (gaze[0] + 40, gaze[1] - 20)
        offset = shell.pointer_actions.adjust()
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
        self.assertEqual(shell.status().title, "Paused")
        shell.hotkey("pause")
        self.assertTrue(pump(lambda: shell.controller.has_mapping, 10))

    def test_simulation_never_constructs_the_desktop_pointer(self):
        from unittest.mock import patch
        from eyetrack_sdk.shell.app import TrayApp

        with patch("eyetrack_sdk.shell.app.PhysicalPointer", side_effect=AssertionError("real pointer")):
            shell = TrayApp(APP, data_dir=self.data, simulate=self.world, tray=False)
            self.addCleanup(shell.quit)
            self.assertTrue(pump(shell.can_point, 5))
            target = shell.pointer_actions.jump()
            self.assertIsNotNone(target)
            self.assertEqual(shell.pointer_actions.pointer.get(), target)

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
        self.assertEqual(shell.status().title, "Not set up")

    def test_corrupt_profile_opens_recovery_and_a_slow_scan_does_not_block_the_ui(self):
        from threading import Event
        from eyetrack_sdk.shell.app import TrayApp

        (self.data / "cameras.json").write_text("{")
        entered, release = Event(), Event()
        shell = TrayApp(APP, data_dir=self.data, start=False, tray=False)
        self.addCleanup(shell.quit)
        self.addCleanup(release.set)

        def discover():
            entered.set()
            self.assertTrue(release.wait(3))
            return self.world.cameras()

        shell.cameras.plugged_in = discover
        shell.startup()
        window = shell.setup_window
        self.assertTrue(entered.wait(2))
        self.assertTrue(window.isVisible())
        self.assertFalse(window.next.isEnabled())
        window.pages["connect"].name.setText("New wearer")
        self.assertIsNone(window.flow.plan)
        release.set()
        self.assertTrue(pump(window.next.isEnabled, 3))
        self.assertIsNone(shell.controller.runtime)

    def test_interrupted_setup_resumes_and_a_replug_mid_swap_requires_new_evidence(self):
        from eyetrack_sdk.onboarding import plan_cameras

        self.wearer.store.delete()
        WearerStore(self.data / "wearers").create(self.wearer.name)
        write_profile(self.data / "cameras.json", plan_cameras(self.world.cameras()))
        self.world.autopilot = lambda *_: None
        epoch = 1
        self.world.connection = lambda config: str(epoch) + config.device_instance_id[-4:]
        shell = self.shell()
        self.addCleanup(shell.quit)
        window = shell.setup_window
        self.assertTrue(pump(lambda: window.flow.match_phase == "waiting", 5))
        window.flow.match_left("right_eye", time.monotonic_ns())
        self.assertEqual(window.flow.match_phase, "swapping")
        epoch = 2
        self.assertTrue(pump(lambda: window.flow.match_phase == "waiting", 5))
        self.assertFalse(shell.setup.assignment_confirmed())
        self.assertIsNone(window.flow.pending_swap)
        window.flow.match_left("left_eye", time.monotonic_ns())
        self.assertTrue(shell.setup.assignment_confirmed())
        self.assertTrue(pump(lambda: window.flow.step == "fit", 4))

    def test_stage_pause_resume_escape_and_cancelled_refit_restores_the_checked_fit(self):
        from PySide6.QtTest import QTest

        shell = self.everyday()
        self.world.detection = {"left": 1, "right": 1}
        window = shell.open_setup("screen")
        self.assertTrue(pump(lambda: shell.controller.state["readiness"]["can_calibrate"], 5))
        window.next.click()
        self.assertTrue(shell.stage.active)
        self.assertFalse(window.isVisible())
        shell.controller.runtime.session.pause("Paused by the test.")
        self.assertTrue(pump(lambda: shell.stage.paused, 2))
        self.assertIn("Space", shell.stage.detail)
        QTest.keyClick(shell.stage.windows[0], Qt.Key.Key_Space)
        self.assertTrue(pump(lambda: not shell.stage.paused, 2))
        QTest.keyClick(shell.stage.windows[0], Qt.Key.Key_Escape)
        self.assertTrue(pump(window.isVisible, 2))
        self.assertEqual(window.next.text(), "Try again")
        self.assertFalse(shell.stage.active)
        self.assertTrue(pump(lambda: shell.controller.has_mapping and shell.overlay.visible, 3))

    def test_restored_live_map_does_not_mask_failed_refit_or_poison_next_success(self):
        shell = self.everyday()
        window = shell.open_setup("screen")
        window.flow.screen_phase = "running"
        window.hide()
        shell.controller.fit_failure = "The replacement failed its checks."
        window.tick(time.monotonic_ns())
        self.assertEqual(window.flow.screen_phase, "failed")
        self.assertEqual(window.pages["screen"].message.text(), shell.controller.fit_failure)
        self.assertEqual(window.next.text(), "Try again")
        self.assertTrue(shell.controller.has_mapping)
        shell.controller.fit_failure = None
        window.flow.screen_phase = "running"
        window.tick(time.monotonic_ns())
        self.assertEqual(window.flow.screen_phase, "passed")
        self.assertEqual(window.pages["screen"].message.text(), "")

    def test_failed_session_survives_until_controller_handles_the_replacement(self):
        shell = self.everyday()
        shell.controller.fit_failure = None
        self.world.detection = {"left": 1, "right": 1}
        self.assertTrue(pump(lambda: shell.controller.state["readiness"]["can_calibrate"], 5))
        shell.screen_fit.start(shell.controller.fit_scope)
        runtime = shell.controller.runtime
        with runtime.lock:
            runtime.session.stage, runtime.session.message = "failed", "Declined by validation."
            self.assertEqual(shell.screen_fit.result(), ("failed", "Declined by validation."))
            self.assertEqual(runtime.session.stage, "failed")

    def test_final_capture_shows_all_completed_points_not_the_previous_index(self):
        shell = self.shell(start=False)
        self.addCleanup(shell.quit)
        shell.controller.state["calibration"] = {
            "stage": "validate", "message": "",
            "collection": {"target": [10, 10], "phase": "captured", "completed": 10}}
        shell.screen_fit.show_progress()
        self.assertEqual(shell.stage.progress, 1.0)
        self.assertIn("10 of 10", shell.stage.detail)

    def test_done_page_is_visible_after_running_hidden_and_hotkey_updates_settings(self):
        shell = self.everyday()
        window = shell.open_setup()
        window.flow.step = "screen"
        window.flow.screen_phase = "running"
        window.hide()
        self.assertTrue(pump(lambda: window.flow.step == "done", 2))
        self.assertTrue(window.isVisible())
        window.next.click()
        self.assertTrue(pump(lambda: shell.setup_window is None, 2))
        settings = shell.open_settings("dot")
        switch = settings.body.switches["show_dot"]
        self.assertTrue(switch.isChecked())
        shell.hotkey("toggle_dot")
        self.assertFalse(switch.isChecked())
        shell.hotkey("toggle_dot")
        self.assertTrue(switch.isChecked())

    def test_loss_disables_pointer_actions_even_with_a_previous_good_tray_snapshot(self):
        shell = self.everyday()
        self.assertTrue(pump(shell.can_point, 3))
        shell.open_flyout()
        self.assertTrue(shell.flyout.fix.isEnabled())
        self.world.closed = {"left", "right"}
        self.assertTrue(pump(lambda: (shell.controller.dot_status or {}).get("state") == "lost", 4))
        shell.refresh_status(time.monotonic_ns())
        self.assertFalse(shell.flyout.fix.isEnabled())
        self.assertEqual(shell.status().title, "Gaze on hold")
        self.assertIsNone(shell.pointer_actions.jump())
        self.assertIsNone(shell.pointer_actions.adjust())
        self.assertFalse(self.pointer.moves)
        self.world.closed.clear()
        self.assertTrue(pump(shell.can_point, 4))

    def test_closing_incomplete_setup_releases_cameras_until_explicit_open(self):
        self.wearer.store.delete()
        shell = self.shell()
        self.addCleanup(shell.quit)
        window = shell.setup_window
        window.pages["connect"].name.setText("Test")
        self.assertTrue(pump(window.next.isEnabled, 3))
        window.next.click()
        self.assertTrue(pump(shell.setup.views_ready, 5))
        window.close()
        self.assertTrue(pump(lambda: shell.controller.runtime is None, 3))
        self.assertTrue(shell.setup_needed)
        shell.reveal()
        self.assertTrue(shell.setup_window.isVisible())
        self.assertIsNone(shell.controller.runtime)


if __name__ == "__main__":
    unittest.main()
