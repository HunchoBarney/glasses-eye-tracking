"""The tray app in everyday use: starting, the dot, shortcuts, the head-movement preview and setup."""
import json
import os
import subprocess
import sys
import unittest
from concurrent.futures import Future
from typing import NotRequired, get_args, get_origin, get_type_hints, is_typeddict
from unittest.mock import Mock, patch

import app_rig as rig

from eyetrack_sdk.calibration_store import CalibrationStore
from eyetrack_sdk.camera_plan import write_profile
from eyetrack_sdk.tracking import Failed
from eyetrack_sdk.wearers import WearerStore

try:
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QImage, QPainter
    from PySide6.QtTest import QTest
except ImportError:
    pass


WINDOW_FILES = ["settings_pages", "settings_window", "setup_pages", "setup_window"]
OPEN_BOTH_WINDOWS = f"""
import json, linecache, sys, tempfile
import app_rig as rig
from eyetrack_sdk.shell.app import TrayApp

def loaded():
    return [name for name in {WINDOW_FILES} if "eyetrack_sdk.shell." + name in sys.modules]

at_start = loaded()
with tempfile.TemporaryDirectory() as data:
    shell = TrayApp(rig.qt_app(), data_dir=data, simulate=rig.SimWorld(), pointer=rig.FakePointer(),
                    hotkeys=rig.GlobalHotkeys(user32=None), login=rig.FakeLogin(), tray=False, start=False)
    shell.open_setup()
    shell.open_settings()
    kept = [name for name, entry in linecache.cache.items() if len(entry) == 4]
    shell.quit()
print(json.dumps({{"at start": at_start, "opened": loaded(), "kept": kept}}))
"""

# The session is made but never started, so no camera is opened.
MAKE_A_CAMERA_SESSION = """
import json, linecache, sys, tempfile
from pathlib import Path
from types import SimpleNamespace
from fake_cameras import PROFILE
from eyetrack_sdk.shell.app import Cameras

at_start = "eyetrack_sdk.runtime" in sys.modules
settings = SimpleNamespace(begin_session=lambda refresh: (PROFILE, {}, True), eye_mode="detail", check_eye_pair=None)
with tempfile.TemporaryDirectory() as data:
    cameras = Cameras(Path(data) / "cameras.json", profile=None, isolated=True, library=None, simulate=None,
                      detector="v9", record_features=None)
    session = cameras.open_session(settings)
    kept = [name for name, entry in linecache.cache.items() if len(entry) == 4]
    session.close()
    cameras.close()
print(json.dumps({"at start": at_start, "session": type(session).__name__, "kept": kept}))
"""

RUN_THE_HEAD_MOVEMENT_PREVIEW = """
import json, linecache, sys, threading
from types import SimpleNamespace
import eyetrack_sdk.shell.app
from eyetrack_sdk.desktop import Display
from eyetrack_sdk.head_motion import HeadMotion
from eyetrack_sdk.samples import SourceKind

def loaded():
    return [name for name in ("numpy", "cv2") if name in sys.modules]

at_start = loaded()
motion = HeadMotion([Display("Main", 0, 0, 1920, 1080, True)], (0, 0))
scene = SimpleNamespace(read=lambda timeout_ms: motion.stop.set())  # Ends the preview instead of sending an image.
session = SimpleNamespace(source_kind=SourceKind.SIMULATED, motion=None)
motion.start(SimpleNamespace(session=session, world=SimpleNamespace(scene=scene), lock=threading.RLock(),
                             stop_event=threading.Event()), config=None)
motion.thread.join()
kept = [name for name, entry in linecache.cache.items() if len(entry) == 4]
print(json.dumps({"at start": at_start, "loaded": loaded(), "error": motion.error, "kept": kept}))
"""


@rig.needs_qt
class ImportTests(unittest.TestCase):
    def test_source_text_is_not_kept_in_memory(self):
        kept = subprocess.run(
            [sys.executable, "-c",
             ("import linecache, eyetrack_sdk.shell.app\n"
              "print(*(name for name, entry in linecache.cache.items() if len(entry) == 4), sep='\\n')")],
            env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}, capture_output=True, text=True, check=True)
        self.assertEqual(kept.stdout.split(), [])

    def test_setup_and_settings_load_when_first_opened_and_keep_no_source_text(self):
        self.assertEqual(self.run_alone(OPEN_BOTH_WINDOWS), {"at start": [], "opened": WINDOW_FILES, "kept": []})

    @unittest.skipUnless(sys.platform == "win32", "The made-up cameras are Windows cameras")
    def test_opening_the_cameras_keeps_no_source_text(self):
        self.assertEqual(self.run_alone(MAKE_A_CAMERA_SESSION),
                         {"at start": False, "session": "TrackingRuntime", "kept": []})

    def test_the_head_movement_preview_keeps_no_source_text(self):
        self.assertEqual(self.run_alone(RUN_THE_HEAD_MOVEMENT_PREVIEW),
                         {"at start": [], "loaded": ["numpy", "cv2"], "error": None, "kept": []})

    def run_alone(self, script):
        """What the script prints in a new Python, where nothing is loaded yet."""
        result = subprocess.run([sys.executable, "-c", script],
                                env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
                                capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)


@rig.needs_qt
class OverlayTests(unittest.TestCase):
    def setUp(self):
        self.app = rig.qt_app()

    def test_launcher_prefers_both_release_builds_before_debug_postfix(self):
        from eyetrack_sdk.shell.cameras import LIBRARY_CANDIDATES
        self.assertEqual([(item.parent.name, item.name) for item in LIBRARY_CANDIDATES],
                         [("Release", "eyetrack_sdk.dll")] * 2 + [("Debug", "eyetrack_sdkd.dll")] * 2)

    def test_controller_states_map_to_the_dot_look(self):
        from eyetrack_sdk.shell.overlay import OPACITIES, SIZES, DotOverlay
        overlay = DotOverlay(size="large", opacity="low")
        self.addCleanup(overlay.close)
        screen = self.app.primaryScreen().geometry()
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

    def test_a_fit_dot_is_shown_only_once_it_is_painted(self):
        from eyetrack_sdk.shell.screen_fit import ScreenFitStage
        stage = ScreenFitStage(Mock(), Mock())
        self.addCleanup(stage.close)
        stage.open()
        self.app.processEvents()
        centre = self.app.primaryScreen().geometry().center()
        self.assertTrue(stage.show((centre.x(), centre.y())))
        stage.painted = None
        stage.windows[0].repaint(0, 0, 5, 5)
        self.assertIsNone(stage.painted, "only a corner was painted")
        for window in stage.windows:
            window.hide()
        self.assertFalse(stage.show((centre.x() + 100, centre.y())))

    def test_windows_keeps_the_dot_out_of_recordings_and_lets_clicks_through(self):
        from eyetrack_sdk.shell import overlay as module
        native = object.__new__(module._Win32)
        native.user32, native.get_long, native.set_long = Mock(), Mock(return_value=0x100), Mock()
        overlay = module.DotOverlay()
        self.addCleanup(overlay.close)
        centre = self.app.primaryScreen().geometry().center()
        with patch.object(module, "win32", return_value=native):
            overlay.present((centre.x(), centre.y()))
            overlay.configure(style="ring", size="medium", opacity="medium", hide_from_capture=False)
        self.assertEqual([call.args[1:] for call in native.set_long.call_args_list], [(-20, 0x80801A8)])
        self.assertEqual([call.args[1] for call in native.user32.SetWindowDisplayAffinity.call_args_list], [0x11, 0])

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


class TrayAppSimulationTests(rig.SavedWearerTest):
    def test_everyday_start_shows_the_dot_with_zero_clicks_and_says_tracking(self):
        shell = self.everyday_start()
        self.assertTrue(shell.controller.fit.usable)
        self.wait_for(lambda: shell.status().title == "Tracking", 3)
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
        shell = self.everyday_start()
        shell.controller.tick()
        self.assertEqual(set(shell.controller.state["cameras"]), {"left_eye", "right_eye"})
        self.assert_described(shell.controller.state, AppState)
        self.world.detection = {"left": 1, "right": 1}
        self.wait_for(lambda: shell.controller.state["readiness"]["can_calibrate"], 5)
        shell.screen_fit.start("main")
        self.wait_for(lambda: shell.controller.state["calibration"]["collection"]["phase"] == "capture", 8)
        self.assert_described(shell.controller.state, AppState)
        self.world.plugged = False
        self.wait_for(lambda: shell.controller.cameras.state == "error", 5)
        self.assert_described(shell.controller.state, AppState)

    def test_one_failed_drawing_changes_nothing_the_wearer_sees_for_long(self):
        shell = self.everyday_start()
        self.wait_for(lambda: shell.status().title == "Tracking", 3)
        with patch("eyetrack_sdk.shell.overlay.DotWindow.place", side_effect=RuntimeError("one-off")) as place, \
                self.assertLogs("eyetrack_sdk.desktop_output", "ERROR"):
            self.wait_for(lambda: place.called, 2)
            self.assertFalse(shell.overlay.visible, "the old dot must not look live")
        self.assertTrue(shell.controller.fit.usable)
        self.wait_for(lambda: shell.overlay.visible and shell.status().title == "Tracking", 2)

    def test_fix_offset_moves_the_dot_onto_the_pointer_and_survives_a_restart(self):
        shell = self.everyday_start()
        self.world.gaze_override = (0.5, 0.5)
        self.wait_for(lambda: shell.controller.gaze_pixel() is not None, 5)
        self.wait(1.0)
        gaze = shell.controller.gaze_pixel()
        self.pointer.position = (gaze[0] + 40, gaze[1] - 20)
        offset = shell.pointer_actions.adjust()
        self.assertIsNotNone(offset)
        self.assertNotEqual(offset, (0.0, 0.0))
        self.assertEqual(CalibrationStore(self.data / "wearers", wearer=self.wearer.id).offset(), tuple(offset))
        shell.quit()
        again = self.everyday_start()
        self.assertEqual(tuple(again.controller.fit.offset), tuple(offset))

    def test_undoing_an_adjustment_waits_for_new_gaze_before_pointer_actions(self):
        self.look_steadily()
        shell = self.everyday_start()
        self.wait(1)
        gaze = shell.controller.gaze_pixel()
        self.pointer.position = (gaze[0] + 150, gaze[1])
        self.assertIsNotNone(shell.pointer_actions.adjust())
        self.wait_for(shell.can_point, 3)
        self.assertTrue(shell.pointer_actions.can_undo())
        with patch.object(shell.pointer_actions, "last", shell.pointer_actions.last._replace(fit=("another fit",))):
            self.assertFalse(shell.pointer_actions.can_undo())
        shell.do("undo_offset")
        self.assertFalse(shell.can_point(), "the gaze so far still has the adjustment in it")
        self.assertIsNone(shell.pointer_actions.jump())
        self.assertEqual(self.pointer.moves, [])
        self.wait_for(shell.can_point, 3)
        x, y = shell.pointer_actions.jump()
        self.assertAlmostEqual(x, gaze[0], delta=40)
        self.assertAlmostEqual(y, gaze[1], delta=40)

    def test_shortcuts_hide_the_dot_pause_and_jump_the_pointer(self):
        shell = self.everyday_start()
        self.world.gaze_override = (0.5, 0.5)
        self.wait_for(lambda: shell.controller.gaze_pixel() is not None, 5)
        shell.hotkey("jump_pointer")
        self.assertEqual(len(self.pointer.moves), 1)
        shell.hotkey("toggle_dot")
        self.assertFalse(shell.settings["show_dot"])
        self.wait(0.3)
        self.assertFalse(shell.overlay.visible)
        shell.hotkey("toggle_dot")
        self.wait_for(lambda: shell.overlay.visible, 3)
        shell.hotkey("pause")
        self.wait_for(lambda: shell.controller.cameras.runtime is None, 5)
        self.assertEqual(shell.status().title, "Paused")
        shell.hotkey("pause")
        self.wait_for(lambda: shell.controller.fit.usable, 10)

    def test_simulation_never_constructs_the_desktop_pointer(self):
        with patch("eyetrack_sdk.shell.app.PhysicalPointer", side_effect=AssertionError("real pointer")):
            shell = self.start_app(pointer=None)
            self.wait_for(shell.can_point, 5)
            target = shell.pointer_actions.jump()
            self.assertIsNotNone(target)
            self.assertEqual(shell.pointer_actions.pointer.get(), target)

    def test_first_run_without_a_wearer_opens_setup_and_never_offers_the_obsbot(self):
        (self.data / "settings.json").unlink()
        self.wearer.store.delete()
        shell = self.start_app()
        self.assertIsNotNone(shell.setup_window)
        flow = shell.setup_window.flow
        self.assertEqual(flow.step, "connect")
        self.wait_for(lambda: flow.plan is not None, 3)
        self.assertTrue(flow.plan.found)
        self.assertTrue(all("OBSBOT" not in camera.name for camera in flow.plan.eyes + (flow.plan.world,)))
        self.assertEqual(shell.status().title, "Not set up")

    def test_corrupt_profile_opens_recovery_and_a_slow_scan_does_not_block_the_ui(self):
        (self.data / "cameras.json").write_text("{")
        scan = Future()
        with patch("eyetrack_sdk.shell.cameras.ThreadPoolExecutor") as background:
            background.return_value.submit.return_value = scan
            shell = self.start_app(simulate=None, start=False)
        shell.cameras.plugged_in = Mock(side_effect=AssertionError("the scan would block the window"))
        shell.startup(None)
        window = shell.setup_window
        background.return_value.submit.assert_called_once_with(shell.cameras.plugged_in)
        self.wait(1)
        self.assertTrue(window.isVisible())
        self.assertFalse(window.next.isEnabled())
        window.pages["connect"].name.setText("New wearer")
        self.assertIsNone(window.flow.plan)
        scan.set_result(self.world.cameras())
        self.wait_for(window.next.isEnabled, 3)
        self.assertIsNone(shell.controller.cameras.runtime)

    def test_interrupted_setup_resumes_and_a_replug_mid_swap_requires_new_evidence(self):
        from eyetrack_sdk.camera_plan import plan_cameras

        self.wearer.store.delete()
        WearerStore(self.data / "wearers").create(self.wearer.name)
        write_profile(self.data / "cameras.json", plan_cameras(self.world.cameras()))
        self.world.autopilot = lambda *_: None
        epoch = 1
        self.world.connection = lambda config: str(epoch) + config.device_instance_id[-4:]
        shell = self.start_app()
        window = shell.setup_window
        self.wait_for(lambda: window.flow.match_phase == "waiting", 5)
        window.flow.match_left("right_eye", self.clock.ns)
        self.assertEqual(window.flow.match_phase, "swapping")
        epoch = 2
        self.wait_for(lambda: window.flow.match_phase == "waiting", 5)
        self.assertFalse(shell.setup.assignment_confirmed())
        self.assertIsNone(window.flow.pending_swap)
        window.flow.match_left("left_eye", self.clock.ns)
        self.assertTrue(shell.setup.assignment_confirmed())
        self.wait_for(lambda: window.flow.step == "fit", 4)

    def test_stage_pause_resume_escape_and_cancelled_refit_restores_the_checked_fit(self):
        shell = self.everyday_start()
        self.world.detection = {"left": 1, "right": 1}
        window = shell.open_setup("screen")
        self.wait_for(lambda: shell.controller.state["readiness"]["can_calibrate"], 5)
        window.next.click()
        self.assertTrue(shell.stage.active)
        self.assertFalse(window.isVisible())
        shell.controller.cameras.runtime.session.pause("Paused by the test.")
        self.wait_for(lambda: shell.stage.paused, 2)
        self.assertIn("Space", shell.stage.detail)
        QTest.keyClick(shell.stage.windows[0], Qt.Key.Key_Space)
        self.wait_for(lambda: not shell.stage.paused, 2)
        QTest.keyClick(shell.stage.windows[0], Qt.Key.Key_Escape)
        self.wait_for(window.isVisible, 2)
        self.assertEqual(window.next.text(), "Try again")
        self.assertIn("Stopped.", window.flow.screen_message)
        self.assertFalse(shell.stage.active)
        self.wait_for(lambda: shell.controller.fit.usable and shell.overlay.visible, 3)

    def test_only_a_simulated_fit_is_marked_as_a_test_at_every_dot(self):
        shell = self.everyday_start()
        self.world.detection = {"left": 1, "right": 1}
        self.wait_for(lambda: shell.controller.state["readiness"]["can_calibrate"], 5)
        shell.screen_fit.start("main")
        stage, runtime = shell.stage, shell.controller.cameras.runtime

        def picture():
            shell.controller.tick()
            window = next(window for window in stage.windows if window.primary)
            return window.grab().toImage()

        for kind in "target", "confirmed", "target":
            self.wait_for(lambda: stage.painted and stage.painted.kind == kind, 10)
            centre, marked = stage.target.centre.toPoint(), picture()
            with patch.object(type(runtime), "simulated", False):
                real = picture()
            changed = [(x, y) for x in range(-60, 61) for y in range(-60, 61)
                       if marked.pixel(centre.x() + x, centre.y() + y) != real.pixel(centre.x() + x, centre.y() + y)]
            self.assertGreater(len(changed), 200, "the mark is painted")
            self.assertGreater(min(y for _, y in changed), 28, "it leaves the dot and its ring alone")

    def test_restored_live_map_does_not_mask_failed_refit_or_poison_next_success(self):
        shell = self.everyday_start()
        window = shell.open_setup("screen")
        window.flow.screen_phase = "running"
        window.hide()
        shell.controller.fit.failure = "The replacement failed its checks."
        window.tick(self.clock.ns)
        self.assertEqual(window.flow.screen_phase, "failed")
        self.assertEqual(window.pages["screen"].message.text(), shell.controller.fit.failure)
        self.assertEqual(window.next.text(), "Try again")
        self.assertTrue(shell.controller.fit.usable)
        shell.controller.fit.failure = None
        window.flow.screen_phase = "running"
        window.tick(self.clock.ns)
        self.assertEqual(window.flow.screen_phase, "passed")
        self.assertEqual(window.pages["screen"].message.text(), "")

    def test_failed_session_survives_until_controller_handles_the_replacement(self):
        shell = self.everyday_start()
        shell.controller.fit.failure = None
        self.world.detection = {"left": 1, "right": 1}
        self.wait_for(lambda: shell.controller.state["readiness"]["can_calibrate"], 5)
        shell.screen_fit.start(shell.controller.fit.scope)
        runtime = shell.controller.cameras.runtime
        with runtime.lock:
            runtime.session.phase = Failed("Declined by validation.", None, doubted=False, tests_saved_fit=False)
            self.assertEqual(shell.screen_fit.result(), ("failed", "Declined by validation."))
            self.assertEqual(runtime.session.stage, "failed")

    def test_final_capture_shows_all_completed_points_not_the_previous_index(self):
        shell = self.start_app(start=False)
        shell.controller.state["calibration"] = {
            "stage": "validate", "message": "",
            "collection": {"target": [10, 10], "phase": "captured", "completed": 10}}
        shell.screen_fit.show_progress()
        self.assertEqual(shell.stage.progress, 1.0)
        self.assertIn("10 of 10", shell.stage.detail)

    def test_done_page_is_visible_after_running_hidden_and_hotkey_updates_settings(self):
        shell = self.everyday_start()
        window = shell.open_setup()
        window.flow.step = "screen"
        window.flow.screen_phase = "running"
        window.hide()
        self.wait_for(lambda: window.flow.step == "done", 2)
        self.assertTrue(window.isVisible())
        window.next.click()
        self.wait_for(lambda: shell.setup_window is None, 2)
        settings = shell.open_settings("dot")
        switch = settings.body.switches["show_dot"]
        self.assertTrue(switch.isChecked())
        shell.hotkey("toggle_dot")
        self.assertFalse(switch.isChecked())
        shell.hotkey("toggle_dot")
        self.assertTrue(switch.isChecked())

    def test_loss_disables_pointer_actions_even_with_a_previous_good_tray_snapshot(self):
        shell = self.everyday_start()
        self.wait_for(shell.can_point, 3)
        shell.open_flyout()
        self.assertTrue(shell.flyout.fix.isEnabled())
        self.world.closed = {"left", "right"}
        self.wait_for(lambda: (shell.controller.output.dot.status or {}).get("state") == "lost", 4)
        shell.refresh_status(self.clock.ns)
        self.assertFalse(shell.flyout.fix.isEnabled())
        self.assertEqual(shell.status().title, "Gaze on hold")
        self.assertIsNone(shell.pointer_actions.jump())
        self.assertIsNone(shell.pointer_actions.adjust())
        self.assertFalse(self.pointer.moves)
        self.world.closed.clear()
        self.wait_for(shell.can_point, 4)

    def test_closing_incomplete_setup_releases_cameras_until_explicit_open(self):
        self.wearer.store.delete()
        shell = self.start_app()
        window = shell.setup_window
        window.pages["connect"].name.setText("Test")
        self.wait_for(window.next.isEnabled, 3)
        window.next.click()
        self.wait_for(shell.setup.views_ready, 5)
        window.close()
        self.wait_for(lambda: shell.controller.cameras.runtime is None, 3)
        self.assertTrue(shell.setup_needed)
        shell.reveal()
        self.assertTrue(shell.setup_window.isVisible())
        self.assertIsNone(shell.controller.cameras.runtime)


if __name__ == "__main__":
    unittest.main()
