"""Which saved fit is used again after a restart, a replug or a change of screens."""
import json
import threading
from dataclasses import replace
from unittest.mock import patch

import controller_rig as rig
from clocks import MS, STUCK_S

from eyetrack_sdk import CameraConfig, Orientation
from eyetrack_sdk.app_controller import CommandError
from eyetrack_sdk.calibration_store import CalibrationStore
from eyetrack_sdk.camera_settings import write_json
from eyetrack_sdk.desktop import Display
from eyetrack_sdk.tracking import QUICK_TRAIN_TARGETS


class SavedFitTests(rig.ControllerTest):
    def test_checked_mapping_is_saved_per_wearer_and_survives_a_restart(self):
        store = self.new_store(wearer="karanvir")
        self.complete_fit()
        document = json.loads(store.path.read_text(encoding="utf-8"))
        self.assertEqual(set(document), {"version", "wearer", "fingerprint", "mapping", "offset"})
        self.assertEqual(len(document["mapping"]["training"]), len(QUICK_TRAIN_TARGETS) + 1)
        self.assertLess(store.path.stat().st_size, 20_000)
        text = store.path.read_text(encoding="utf-8")
        for forbidden in ("test-right", "test-left", "preview", "png", "data"):
            self.assertNotIn(forbidden, text)
        calibration_id = self.runtime.session.calibration_id

        runtime, controller = self.new_session(store)
        self.assertEqual(runtime.session.stage, "live")
        self.assertEqual(runtime.session.calibration_id, calibration_id)
        self.assertTrue(controller.output.enabled)
        self.runtime, self.controller = runtime, controller
        self.dot_marker.present.reset_mock()
        self.gaze((0.5, 0.5))
        self.dot_marker.present.assert_called()

    def test_a_fit_saved_in_the_other_camera_mode_is_named_without_being_used(self):
        store, _ = self.saved_fit()
        self.assertIsNone(self.controller.saved_fit_mode(), "a fit is already active")
        eyes, before = store.load()[0]["eyes"], store.path.read_bytes()
        runtime, controller = self.new_session(store, eye_mode="fast")
        self.assertEqual(controller.saved_fit_mode(), "detail")
        self.assertEqual(runtime.session.stage, "align")
        self.assertEqual(store.path.read_bytes(), before)
        runtime.assignment_confirmed = False
        self.assertIsNone(controller.saved_fit_mode())
        runtime.assignment_confirmed = True
        store.quarantine(eyes)
        self.assertIsNone(controller.saved_fit_mode(), "a doubted fit is not offered")

    def test_saved_mapping_is_not_restored_after_a_geometry_change(self):
        store = self.new_store()
        self.complete_fit()
        swapped = (CameraConfig("right_eye", "test-left", Orientation.IDENTITY),
                   CameraConfig("left_eye", "test-right", Orientation.ROTATE_180))
        for label, options in (
                ("swapped eyes", {"profile": swapped}),
                ("capture mode", {"eye_mode": "fast"}),
                ("display layout", {"displays": (Display("test-display", -1200, 0, 1920, 1080, True),)})):
            with self.subTest(label):
                runtime, _ = self.new_session(store, **options)
                self.assertEqual(runtime.session.stage, "align")
        runtime, _ = self.new_session(store)
        self.assertEqual(runtime.session.stage, "live")

    def test_saved_map_with_mismatched_extents_is_not_reused(self):
        store, _ = self.saved_fit()
        fp, mapping = store.load()
        store.save(fp, {**mapping, "height": 1024})
        _, controller = self.new_session(CalibrationStore(store.path.parent))
        self.assertFalse(controller.fit.usable)

    def test_a_saved_fit_waits_until_the_wearer_has_confirmed_the_eyes(self):
        store, saved = self.saved_fit()
        self.runtime, self.controller = self.new_session(store, confirmed=False)
        for _ in range(3):
            self.gaze((0.5, 0.5))
            self.assertFalse(self.controller.fit.usable)
            self.assertEqual(self.runtime.session.stage, "align")
            self.assert_no_gaze_action()
        self.runtime.assignment_confirmed = True
        self.controller.tick()
        self.assertTrue(self.controller.fit.usable)
        self.assertEqual(self.runtime.session.calibration_id, saved)

    def test_a_fit_does_not_come_back_with_its_screens_once_the_eyes_were_in_question(self):
        layout = self.controller.displays
        for asked_before in (True, False):
            with self.subTest(asked_before=asked_before):
                self.complete_fit()
                self.runtime.assignment_confirmed = not asked_before
                self.controller.update_displays(())
                self.runtime.assignment_confirmed = asked_before
                self.controller.tick()
                self.runtime.assignment_confirmed = True
                self.controller.update_displays(layout)
                self.assertFalse(self.controller.fit.usable)

    def test_a_saved_fit_that_was_busy_is_read_again(self):
        store, _ = self.saved_fit()
        saved = store.load()[1]["calibration_id"]
        with patch("pathlib.Path.open", side_effect=PermissionError("busy")), \
                self.assertLogs("eyetrack_sdk.screen_fit", "WARNING") as logs:
            runtime, controller = self.new_session(CalibrationStore(store.path.parent))
            controller.tick()
            self.assertFalse(controller.fit.usable)
        self.assertEqual(len(logs.output), 1)
        controller.tick()
        self.assertTrue(controller.fit.usable)
        self.assertEqual(runtime.session.calibration_id, saved)

    def test_wearer_switch_drops_pending_rollback(self):
        store, _ = self.saved_fit()
        layout = self.controller.displays
        self.controller.update_displays(())
        self.controller.use_calibration_store(CalibrationStore(store.path.parent, wearer="other"))
        self.controller.update_displays(layout)
        self.controller.tick()
        self.assertFalse(self.controller.fit.usable)
        self.assert_no_gaze_action()

    def test_return_to_checked_layout_restores_without_waiting_for_a_tick(self):
        store, original = self.saved_fit()
        layout = self.controller.displays
        side = layout + (Display("side", 0, 0, 1000, 1200),)
        for intermediate, tick in ((side, False), (side, True), ((), True)):
            with self.subTest(intermediate=intermediate, tick=tick):
                self.controller.update_displays(intermediate)
                if tick:
                    self.controller.tick()
                self.assertFalse(self.controller.fit.usable)
                self.assert_no_gaze_action()
                self.controller.update_displays(layout)
                self.controller.tick()
                self.assertTrue(self.controller.fit.usable)
                self.assertEqual(self.runtime.session.calibration_id, original)
                self.assertEqual(self.controller.fit.offset, store.offset())
                self.assert_no_gaze_action()
                self.gaze((0.5, 0.5))
                self.assertIsNotNone(self.controller.gaze_pixel())

    def test_return_to_old_layout_cannot_restore_after_camera_reset(self):
        self.saved_fit()
        layout = self.controller.displays
        self.controller.update_displays(())
        self.controller.tick()
        self.runtime.reset("Camera mode changed.")
        self.controller.update_displays(layout)
        self.controller.tick()
        self.assertFalse(self.controller.fit.usable)

    def test_other_screens_bring_their_fit_back_after_a_pupil_was_picked_and_new_dots_began(self):
        self.new_store()
        layout, other = self.controller.displays, (replace(rig.SCREEN, width=1000),)
        self.controller.update_displays(other)
        self.complete_fit()
        saved = self.runtime.session.calibration_id
        self.controller.update_displays(layout)
        self.complete_fit()
        self.pick_pupil()
        self.gaze((0.5, 0.5))
        self.assertTrue(self.controller.fit.usable, "the map holds for the whole picture")
        self.start_fit()
        self.controller.update_displays(other)
        self.controller.tick()
        self.assertTrue(self.controller.fit.usable)
        self.assertEqual(self.runtime.session.calibration_id, saved)

    def test_temporary_layout_loss_rebinds_the_right_offset_entry(self):
        store, _ = self.saved_fit()
        layout = self.controller.displays
        self.controller.update_displays((Display("other", 0, 0, 1200, 700, True),))
        self.controller.tick()
        self.assertFalse(self.controller.fit.usable)
        with self.assertRaises(OSError):
            store.save_offset((0.1, 0.1))
        self.controller.update_displays(layout)
        self.assertTrue(self.controller.fit.usable)
        store.save_offset((0.03, 0.05))
        _, controller = self.new_session(CalibrationStore(store.path.parent))
        self.assertEqual(controller.fit.offset, (0.03, 0.05))

    def test_two_layouts_and_two_modes_recall_exact_fits_and_their_own_offsets(self):
        store, wide = self.saved_fit()
        layout = self.controller.displays
        side = layout + (Display("side", 0, 0, 1000, 1200),)
        self.controller.update_displays(side)
        self.complete_fit()
        dual = self.runtime.session.calibration_id
        self.controller.fit.offset = (0.02, 0.03)
        store.save_offset(self.controller.fit.offset)
        self.runtime, self.controller = self.new_session(store, eye_mode="fast", displays=layout)
        self.assertFalse(self.controller.fit.usable)
        self.feed(33 * MS)
        self.complete_fit()
        fast = self.runtime.session.calibration_id
        self.runtime, self.controller = self.new_session(store, displays=layout)
        self.assertEqual(self.runtime.session.calibration_id, wide)
        self.assertEqual(self.controller.fit.offset, (0.05, -0.02))
        self.feed(33 * MS)
        self.start_fit()
        self.command(self.controller.cancel_screen_fit)
        self.controller.update_displays(side)
        self.controller.tick()
        self.assertEqual(self.runtime.session.calibration_id, dual)
        self.assertEqual(self.controller.fit.offset, (0.02, 0.03))
        self.assert_no_gaze_action()
        self.controller.update_displays(layout)
        self.controller.tick()
        self.assertEqual(self.runtime.session.calibration_id, wide)
        self.assertEqual(self.controller.fit.offset, (0.05, -0.02))
        runtime, controller = self.new_session(store, eye_mode="fast", displays=layout)
        self.assertEqual(runtime.session.calibration_id, fast)
        self.assertEqual(controller.fit.offset, (0, 0))
        _, unmatched = self.new_session(store, eye_mode="fast", displays=side)
        self.assertFalse(unmatched.fit.usable)
        runtime, controller = self.new_session(store, displays=tuple(reversed(side)))
        self.assertEqual(runtime.session.calibration_id, dual)
        self.assertEqual(controller.fit.offset, (0.02, 0.03))


class ScreenNameTests(rig.ControllerTest):
    """Which fit belongs to a screen that Windows has renamed."""

    def test_a_screen_with_a_new_name_keeps_its_saved_fit(self):
        main = replace(self.controller.displays[0], monitor="GSM5B08")
        side = Display("side", 0, 0, 1000, 1200, monitor="DEL4141")
        store = self.main_screen_fit()
        fit_id = self.runtime.session.calibration_id
        store.save_offset((0.035, -0.02))
        self.assertEqual(self.new_session(store, displays=(main,))[0].session.calibration_id, fit_id)
        for name in ("second name", "third name"):
            with self.subTest(name=name):
                renamed = replace(main, identity=name)
                runtime, restored = self.new_session(CalibrationStore(store.path.parent), displays=(side, renamed))
                self.assertTrue(restored.fit.usable)
                self.assertEqual(runtime.session.calibration_id, fit_id)
                self.assertEqual(restored.fit.offset, (0.035, -0.02))
                self.assertEqual(restored.fit.displays, (renamed,))
                again = replace(main, identity=name + " while running")
                restored.update_displays((side, again))
                self.assertTrue(restored.fit.usable)
                self.assertEqual(restored.fit.offset, (0.035, -0.02))
                restored.fit.store.save_offset((0.035, -0.02))
        self.assertEqual(json.loads(store.path.read_text(encoding="utf-8")).get("fits", []), [])

    def test_a_new_name_never_brings_a_fit_to_another_screen(self):
        main = replace(self.controller.displays[0], monitor="GSM5B08")
        store = self.main_screen_fit()
        self.assertTrue(self.new_session(store, displays=(replace(main, monitor=""),))[1].fit.usable)
        self.assertFalse(self.new_session(store, displays=(replace(main, identity="new"),))[1].fit.usable,
                         "nothing says yet which monitor the fit was made on")
        self.assertTrue(self.new_session(store, displays=(main,))[1].fit.usable)
        saved = store.path.read_bytes()
        renamed = replace(main, identity="new")
        for other in (replace(renamed, monitor="DEL4141"), replace(renamed, monitor=""), replace(renamed, left=100),
                      replace(renamed, width=1201), replace(renamed, primary=False)):
            with self.subTest(other=other):
                _, restored = self.new_session(store, displays=(other, Display("side", 0, 0, 1000, 1200)))
                self.assertFalse(restored.fit.usable)
                self.assertEqual(store.path.read_bytes(), saved)
        self.assertTrue(self.new_session(store, displays=(renamed,))[1].fit.usable)

    def test_a_fit_on_all_screens_survives_swapped_names_but_not_swapped_monitors(self):
        left = Display("one", 0, 0, 1000, 700, True, monitor="GSM5B08")
        right = Display("two", 1000, 0, 1000, 700, monitor="DEL4141")
        self.controller.update_displays((left, right))
        store = self.new_store()
        self.complete_fit()
        self.assertEqual(self.controller.fit.scope, "all")
        swapped = replace(left, identity="two"), replace(right, identity="one")
        for displays, usable in (((replace(left, identity="two", monitor="DEL4141"),
                                   replace(right, identity="one", monitor="GSM5B08")), False),
                                 (swapped, True), (swapped[::-1], True)):
            with self.subTest(displays=displays):
                self.assertEqual(self.new_session(store, displays=displays)[1].fit.usable, usable)

    def test_screen_names_that_cannot_be_written_do_not_cost_the_fit(self):
        main = replace(self.controller.displays[0], monitor="GSM5B08")
        store = self.main_screen_fit()
        store.save_offset((0.01, 0.02))
        with (patch("eyetrack_sdk.calibration_store.write_json", side_effect=OSError("read only")),
              self.assertLogs("eyetrack_sdk", "WARNING")):
            _, restored = self.new_session(store, displays=(main,))
        self.assertTrue(restored.fit.usable)
        store.save_offset((0.03, 0.02))
        self.assertEqual(CalibrationStore(store.path.parent).offset(), (0.03, 0.02))


class MainScreenOrAllTests(rig.ControllerTest):
    """Fits for the main screen and for all screens, next to each other."""

    def test_main_fit_covers_only_primary_even_with_negative_origin_and_other_screen_first(self):
        main, = self.controller.displays
        side = Display("other", 0, -300, 1000, 1200)
        self.controller.update_displays((side, main))
        self.assertEqual(self.controller.fit.scope, "main")
        self.assertEqual(self.controller.fit.plan("main").targets, 10)
        self.assertEqual(self.controller.fit.plan("all").targets, 21)
        self.assertIsNone(self.controller.fit.plan("main", check=True).check_targets)
        with self.assertRaises(CommandError):
            self.start_fit(scope="main", check=True)
        with self.assertRaises(CommandError):
            self.start_fit(scope="bad")
        store = self.main_screen_fit()
        self.assertEqual(self.controller.fit.displays, (main,))
        self.assertEqual(self.controller.fit.plan("main", check=True).check_targets, 5)
        self.assertIsNone(self.controller.fit.plan("all", check=True).check_targets)
        for _ in range(4):
            self.gaze((0.9, 0.5))
        self.assertTrue(main.contains(self.controller.gaze_pixel()))
        with self.assertRaises(CommandError):
            self.controller.fix_offset((20, 350))
        self.assertEqual(self.controller.fit.offset, (0, 0))
        for _ in range(15):
            self.gaze((1.06, 0.5))
            self.assert_no_gaze_action()
        self.assertTrue(self.dot()["edge"])
        self.assertEqual(self.dot_marker.present.call_args.args[0][0], -17)
        self.controller.fit.offset = (-0.10, 0)
        for _ in range(8):
            self.gaze((1.06, 0.5))
            self.assert_no_gaze_action()
        self.assertEqual(store.load()[0]["scope"], "main")

    def test_main_fit_survives_uncovered_screens_changing_but_not_primary_or_camera_changes(self):
        main, = self.controller.displays
        store = self.main_screen_fit()
        fit_id = self.runtime.session.calibration_id
        self.controller.fit.offset = (0.035, -0.02)
        store.save_offset(self.controller.fit.offset)
        side = Display("side", -2300, 200, 1100, 750)
        for layout in ((side, main), (main, replace(side, left=100)), (main,)):
            self.controller.update_displays(layout)
            self.controller.tick()
            self.assertTrue(self.controller.fit.usable)
            self.assert_no_gaze_action()
            self.gaze((0.5, 0.5))
            self.assertTrue(main.contains(self.controller.gaze_pixel()))
            runtime, restored = self.new_session(store, displays=layout)
            self.assertEqual(restored.fit.scope, "main")
            self.assertEqual(restored.fit.displays, (main,))
            self.assertEqual(runtime.session.calibration_id, fit_id)
            self.assertEqual(restored.fit.offset, (0.035, -0.02))
        for other in (replace(main, identity="different"), replace(main, left=100),
                      replace(main, width=1201), replace(main, primary=False)):
            _, restored = self.new_session(store, displays=(other, side))
            self.assertFalse(restored.fit.usable)
        _, restored = self.new_session(store, eye_mode="fast")
        self.assertFalse(restored.fit.usable)

    def test_all_and_main_scope_swaps_preserve_checked_offsets_and_compare_same_physical_point(self):
        main, = self.controller.displays
        side = Display("side", 0, 0, main.width, main.height)
        self.controller.update_displays((side, main))
        store, original = self.saved_fit()
        self.assertEqual(self.controller.fit.scope, "all")
        self.start_fit(scope="main")
        look_at_dot = self.look_at_dot
        main_share = (main.width - 1) / (2 * main.width - 1)
        self.look_at_dot = lambda target: (main_share * target[0], target[1])
        self.finish_dot()
        self.assertFalse(self.controller.fit.suspect)
        self.command(self.controller.cancel_screen_fit)
        self.assertEqual(self.controller.fit.scope, "all")
        self.assertEqual(self.runtime.session.calibration_id, original)
        self.assertEqual(self.controller.fit.offset, (.05, -.02))
        self.start_fit(scope="main")
        for _ in range(10):
            self.finish_dot()
        self.look_at_dot = look_at_dot
        self.assertTrue(self.controller.fit.usable)
        self.assertEqual(self.controller.fit.scope, "main")
        self.start_fit()
        self.command(self.controller.cancel_screen_fit)
        self.assertEqual(self.controller.fit.scope, "main")
        _, restored = self.new_session(store, displays=(main, side))
        self.assertEqual(restored.fit.scope, "main")
        self.assertEqual(restored.fit.offset, (0, 0))
        self.assertEqual(store.find([self.controller.fit.screens.fingerprints(self.runtime)[0]])[2], (.05, -.02))

    def two_saved_scopes(self):
        main, = self.controller.displays
        side = Display("side", 0, 0, main.width, main.height)
        store = self.main_screen_fit()
        single = self.runtime.session.calibration_id
        self.controller.fit.offset = (.01, .02)
        store.save_offset(self.controller.fit.offset)
        self.controller.update_displays((side, main))
        self.assertEqual(self.controller.fit.scope, "main")
        self.start_fit()
        main_share = (main.width - 1) / (2 * main.width - 1)
        self.look_at_dot = lambda target: (target[0] / main_share, target[1])
        for _ in range(21):
            self.finish_dot()
        both = self.runtime.session.calibration_id
        self.assertTrue(self.controller.fit.usable)
        self.assertNotEqual(single, both)
        self.controller.fit.offset = (.03, .01)
        store.save_offset(self.controller.fit.offset)
        return main, side, single, both, store

    def test_reconnecting_side_screen_restores_newer_all_screen_choice(self):
        main, side, single, both, _ = self.two_saved_scopes()
        self.controller.update_displays((main,))
        self.controller.tick()
        self.assertEqual(self.runtime.session.calibration_id, single)
        self.controller.update_displays((main, side))
        self.controller.tick()
        self.assertEqual(self.controller.fit.scope, "all")
        self.assertEqual(self.runtime.session.calibration_id, both)

    def test_saved_scope_swap_preserves_preference_own_offset_and_scene_and_needs_fresh_gaze(self):
        main, side, single, both, store = self.two_saved_scopes()
        store.save_scene_reference({"fit": both}, [[0, 1], [2, 3]])
        for scope, expected, offset in (("main", single, (.01, .02)), ("all", both, (.03, .01))):
            self.gaze((.35, .45))
            self.assertIsNotNone(self.controller.gaze_pixel())
            old = store.path.read_bytes()
            old_fit = store.load()
            self.assertTrue(self.controller.can_use_saved_fit(scope))
            self.assertFalse(self.controller.can_use_saved_fit(self.controller.fit.scope))
            self.assertEqual(store.path.read_bytes(), old)
            self.assertEqual(store.load(), old_fit)
            self.command(self.controller.use_saved_fit, scope=scope)
            self.assertEqual(self.runtime.session.stage, "live")
            self.assertEqual(self.runtime.session.calibration_id, expected)
            self.assertEqual(store.offset(), offset)
            self.assertEqual(self.controller.fit.offset, offset)
            self.assert_no_gaze_action()
            runtime, restored = self.new_session(CalibrationStore(store.path.parent), displays=(main, side))
            self.assertEqual(runtime.session.calibration_id, expected)
            self.assertEqual(restored.fit.scope, scope)
            self.assertEqual(restored.fit.offset, offset)
        self.assertEqual(store.scene_reference({"fit": both}), [[0, 1], [2, 3]])

    def test_the_eyes_are_followed_while_a_change_of_screens_is_saved(self):
        *_, single, _, _ = self.two_saved_scopes()
        followed = []

        def slow_disk(path, document):
            eyes = threading.Thread(target=lambda: followed.append(self.runtime.gaze_pair()), daemon=True)
            eyes.start()
            eyes.join(STUCK_S)
            self.assertTrue(followed, "the eye threads had to wait for the disk")
            write_json(path, document)

        with patch("eyetrack_sdk.calibration_store.write_json", side_effect=slow_disk):
            self.command(self.controller.use_saved_fit, scope="main")
        self.assertTrue(followed)
        self.assertEqual(self.runtime.session.calibration_id, single)

    def test_glasses_that_move_while_a_change_of_screens_is_saved_stop_the_change(self):
        *_, both, store = self.two_saved_scopes()

        def warn_meanwhile(path, document):
            write_json(path, document)
            self.runtime.session.fit_warning_pending = True

        with patch("eyetrack_sdk.calibration_store.write_json", side_effect=warn_meanwhile):
            with self.assertRaisesRegex(CommandError, "Tracking changed"):
                self.command(self.controller.use_saved_fit, scope="main")
        self.assertEqual(self.runtime.session.calibration_id, both)
        self.assertEqual(store.load()[1]["calibration_id"], both, "corrections still belong to the fit in use")
        self.controller.tick()
        self.assertTrue(self.controller.fit.suspect)
        self.assertFalse(self.controller.fit.usable)
        self.assertIsNone(store.load(), "no saved fit of these cameras may be trusted now")

    def test_saved_scope_refuses_suspect_or_stale_fits_and_leaves_active_binding_on_write_failure(self):
        _, _, _, both, store = self.two_saved_scopes()
        contents = store.path.read_bytes()
        with patch("eyetrack_sdk.calibration_store.write_json", side_effect=OSError("read only")):
            with self.assertRaises(CommandError):
                self.command(self.controller.use_saved_fit, scope="main")
        self.assertEqual(store.path.read_bytes(), contents)
        self.assertEqual(store.load()[1]["calibration_id"], both)
        self.assertEqual(self.controller.fit.offset, (.03, .01))
        self.assertEqual(self.runtime.session.calibration_id, both)
        with patch.object(self.runtime, "assignment_confirmed", False):
            self.assertFalse(self.controller.can_use_saved_fit("main"))
        with patch.object(self.runtime, "eye_mode", "fast"):
            self.assertFalse(self.controller.can_use_saved_fit("main"))
        fp = self.controller.fit.screens.fingerprints(self.runtime)[1]
        prior = store.find([fp])
        writer = CalibrationStore(store.path.parent)
        writer.quarantine(fp["eyes"])
        with self.assertRaises(OSError):
            writer.prefer(prior)
        self.assertFalse(self.controller.can_use_saved_fit("main"))
        with self.assertRaises(CommandError):
            self.command(self.controller.use_saved_fit, scope="main")
        self.assertEqual(self.runtime.session.calibration_id, both)
