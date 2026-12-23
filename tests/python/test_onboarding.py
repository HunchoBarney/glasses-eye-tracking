"""First-run logic without widgets or cameras: camera discovery, the wink, the
fit check and the setup steps. Every camera and observation is a fixture."""
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from eyetrack_sdk import Orientation, load_camera_profile
from eyetrack_sdk.camera_plan import NO_EYE_CAMERAS, TOO_MANY_PAIRS, CameraPlan, plan_cameras, write_profile
from eyetrack_sdk.camera_settings import CameraSettings
from eyetrack_sdk.capture import CameraInfo
from eyetrack_sdk.errors import FaultCode, FaultError
from eyetrack_sdk.eye_check import FitCheck, WinkMatcher
from eyetrack_sdk.onboarding import SetupFlow
from eyetrack_sdk.wearers import WearerStore

OBSBOT = CameraInfo(r"USB\VID_3564&PID_FEF8&MI_00\7&AABBCC&0&0000", "OBSBOT Tiny 2", 1)
EYE_A = CameraInfo(r"USB\VID_32E4&PID_9230&MI_00\7&1A2B3C&0&0000", "USB2.0 Camera", 1)
EYE_B = CameraInfo(r"USB\VID_32E4&PID_9230&MI_00\7&4D5E6F&0&0002", "USB2.0 Camera", 1)
SCENE = CameraInfo(r"USB\VID_0C45&PID_6366&MI_00\7&778899&0&0000", "HD USB Camera", 1)
MS = 1_000_000


class CameraPlanTests(unittest.TestCase):
    def test_distinguish_missing_devices_and_reject_unrelated_or_duplicate_pairs(self):
        self.assertEqual(plan_cameras((OBSBOT,)).detected, 0)
        self.assertEqual(plan_cameras((EYE_A, OBSBOT)).detected, 1)
        self.assertFalse(plan_cameras((EYE_A, EYE_A)).found)
        twins = [CameraInfo(fr"USB\VID_ABCD&PID_ABCD\{index}", "Webcam", 1) for index in range(2)]
        self.assertFalse(plan_cameras(twins).found)
        self.assertIsNone(plan_cameras((EYE_A, EYE_B, twins[0])).world)

    def test_only_compatible_scene_survives_new_ports_or_a_delayed_plug(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "cameras.json"
            write_profile(path, CameraPlan((EYE_A, EYE_B), SCENE))
            saved = load_camera_profile(path)
            replacement = replace(EYE_A, device_id=EYE_A.device_id + "2")
            scene = replace(SCENE, device_id=SCENE.device_id + "2")
            for plugged in (SCENE, scene, None):
                with self.subTest(scene=plugged):
                    cameras = (replacement, EYE_B, OBSBOT) + ((plugged,) if plugged else ())
                    plan = plan_cameras(cameras, saved)
                    self.assertFalse(plan.from_profile)
                    self.assertEqual(plan.world, plugged)
                    write_profile(path, plan, saved=saved)
                    self.assertEqual(load_camera_profile(path)[2].device_instance_id, (plugged or SCENE).device_id)
            plan = plan_cameras((EYE_A, EYE_B, scene), saved[:2])
            self.assertTrue(plan.from_profile and plan.scene_changed)
            self.assertEqual(plan.world, scene)
            self.assertIsNone(plan_cameras((EYE_A, EYE_B, SCENE, scene), saved[:2]).world)

    def test_previously_saved_excluded_or_missing_device_is_rejected_before_capture(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "cameras.json"
            write_profile(path, CameraPlan((EYE_A, EYE_B)))
            cameras = [EYE_A, EYE_B]
            settings = CameraSettings(path, lambda: cameras)
            settings.check_eye_pair()
            cameras[1] = replace(EYE_B, name="OBSBOT")
            with self.assertRaisesRegex(FaultError, "not found") as caught:
                settings.check_eye_pair()
            self.assertEqual(caught.exception.fault.code, FaultCode.CAMERA_MISSING)
            cameras.pop()
            with self.assertRaisesRegex(FaultError, "not found"):
                settings.check_eye_pair()

    def test_a_disconnected_profile_cannot_be_replaced_by_an_unrelated_pair(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "cameras.json"
            write_profile(path, CameraPlan((EYE_A, EYE_B), SCENE))
            others = [CameraInfo(fr"USB\VID_1234&PID_ABCD\{index}", "Camera", 1) for index in range(2)]
            self.assertFalse(plan_cameras(others, load_camera_profile(path)).found)
            self.assertEqual(plan_cameras([*others, EYE_A, EYE_B, EYE_A]).problem, TOO_MANY_PAIRS)

    def test_eye_pair_is_the_matching_usb_pair_and_the_obsbot_is_never_chosen(self):
        plan = plan_cameras((OBSBOT, EYE_B, SCENE, EYE_A))
        self.assertTrue(plan.found)
        self.assertEqual(plan.eyes, (EYE_A, EYE_B))
        self.assertEqual(plan.world, SCENE)
        twin = CameraInfo(r"USB\VID_3564&PID_FEF8&MI_00\7&DDEEFF&0&0000", "OBSBOT Tiny 2", 1)
        plan = plan_cameras((OBSBOT, twin, SCENE))
        self.assertFalse(plan.found)
        self.assertEqual(plan.problem, NO_EYE_CAMERAS)
        self.assertNotIn(OBSBOT, plan.eyes)

    def test_missing_and_ambiguous_cameras_are_reported_not_guessed(self):
        self.assertEqual(plan_cameras(()).problem, NO_EYE_CAMERAS)
        self.assertEqual(plan_cameras((EYE_A, SCENE)).problem, NO_EYE_CAMERAS)
        other = (CameraInfo(r"USB\VID_1111&PID_2222&MI_00\7&1&0&0000", "Cam X", 1),
                 CameraInfo(r"USB\VID_1111&PID_2222&MI_00\7&2&0&0000", "Cam Y", 1))
        self.assertEqual(plan_cameras((EYE_A, EYE_B, *other)).eyes, (EYE_A, EYE_B),
                         "the pair sharing one name wins over a mixed pair")
        twins = tuple(CameraInfo(camera.device_id, "Cam X", 1) for camera in other)
        self.assertEqual(plan_cameras((EYE_A, EYE_B, *twins)).problem, TOO_MANY_PAIRS)

    def test_an_existing_profile_is_kept_as_it_is(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "cameras.json"
            write_profile(path, CameraPlan((EYE_B, EYE_A), SCENE))
            saved = load_camera_profile(path)
            plan = plan_cameras((EYE_A, EYE_B, SCENE, OBSBOT), saved)
            self.assertTrue(plan.from_profile)
            self.assertEqual(plan.eyes, (EYE_B, EYE_A))
            self.assertFalse(plan_cameras((EYE_A, SCENE), saved).found)

    def test_profile_is_schema_3_with_this_rigs_orientations_and_keeps_earlier_ones(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sub" / "cameras.json"
            write_profile(path, CameraPlan((EYE_A, EYE_B), SCENE))
            profile = {config.role: config for config in load_camera_profile(path)}
            self.assertEqual(profile["right_eye"].device_instance_id, EYE_A.device_id)
            self.assertEqual(profile["right_eye"].orientation, Orientation.IDENTITY)
            self.assertEqual(profile["left_eye"].orientation, Orientation.ROTATE_180)
            self.assertEqual(profile["world"].orientation, Orientation.ROTATE_180)
            path.write_text(path.read_text().replace('"identity"', '"rotate_90_cw"', 1))
            saved = load_camera_profile(path)
            write_profile(path, CameraPlan((EYE_A, EYE_B), None), saved=saved)
            profile = {config.role: config for config in load_camera_profile(path)}
            self.assertEqual(profile["right_eye"].orientation, Orientation.ROTATE_90_CW)
            self.assertNotIn("world", profile)


def feed(matcher, start_ms, end_ms, right, left):
    for ms in range(start_ms, end_ms, 33):
        matcher.observe("right_eye", right, ms * MS)
        matcher.observe("left_eye", left, ms * MS)
    return end_ms


class WinkMatcherTests(unittest.TestCase):
    def test_a_frozen_picture_or_single_spurious_pupil_is_not_a_wink(self):
        matcher = WinkMatcher()
        t = feed(matcher, 0, 1200, True, True)
        matcher.observe("left_eye", False, t * MS)
        for n in range(25):
            matcher.observe("right_eye", True, (t + n * 33) * MS)
        self.assertIsNone(matcher.closed_eye((t + 825) * MS))
        matcher.reset()
        t = feed(matcher, 0, 33, True, True)
        t = feed(matcher, t, t + 700, True, False)
        self.assertIsNone(matcher.closed_eye(t * MS))

    def test_the_eye_that_closes_while_the_other_tracks_is_the_left_eye(self):
        matcher = WinkMatcher()
        t = feed(matcher, 0, 1500, True, True)
        t = feed(matcher, t, t + 400, True, False)
        self.assertIsNone(matcher.closed_eye(t * MS), "under 500 ms is not a wink yet")
        t = feed(matcher, t, t + 200, True, False)
        self.assertEqual(matcher.closed_eye(t * MS), "left_eye")

    def test_a_blink_or_a_never_seen_eye_decides_nothing(self):
        matcher = WinkMatcher()
        t = feed(matcher, 0, 1500, True, True)
        t = feed(matcher, t, t + 800, False, False)
        self.assertIsNone(matcher.closed_eye(t * MS))
        matcher = WinkMatcher()
        t = feed(matcher, 0, 2000, True, False)
        self.assertIsNone(matcher.closed_eye(t * MS))


class FakeEnv:
    def __init__(self):
        self.camera_list = (OBSBOT, EYE_A, EYE_B, SCENE)
        self.confirmed, self.ready, self.suspect = False, True, False
        self.points = {"right_eye": (0.5, 0.5), "left_eye": (0.5, 0.5)}
        self.sequence = 0
        self.screen = ("running", None)
        self.calls = []

    def cameras(self):
        return self.camera_list

    def saved_profile(self):
        return None

    def wearer_name(self, name):
        return WearerStore.clean_name(name)

    def default_wearer_name(self):
        return "Wearer 1"

    def begin(self, plan, name):
        self.calls.append(("begin", plan.eyes, name))

    def assignment_confirmed(self):
        return self.confirmed

    def fit_suspect(self):
        return self.suspect

    def views_ready(self):
        return self.ready

    def observations(self):
        self.sequence += 1
        return {role: (self.sequence, point) for role, point in self.points.items()}

    def swap_eyes(self):
        self.calls.append("swap")

    def confirm_eyes(self):
        self.calls.append("confirm")
        self.confirmed = True

    def start_screen_fit(self, scope, check):
        self.calls.append("screen")

    def screen_fit_state(self):
        return self.screen

    def finish(self):
        self.calls.append("finish")


class SetupFlowTests(unittest.TestCase):
    def setUp(self):
        self.env = FakeEnv()
        self.flow = SetupFlow(self.env)
        self.ms = 0

    def run_for(self, ms, **points):
        self.env.points.update(points)
        end = self.ms + ms
        while self.ms < end:
            self.flow.tick(self.ms * MS)
            self.ms += 33

    def connect(self):
        self.run_for(33)
        self.assertTrue(self.flow.plan.found)
        self.assertTrue(self.flow.can_continue)
        self.flow.set_name("  Priya   Raman ")
        self.flow.proceed()
        self.assertEqual(self.env.calls[0], ("begin", (EYE_A, EYE_B), "Priya Raman"))
        self.assertEqual(self.flow.step, "match")

    def test_wink_of_the_left_eye_confirms_and_moves_on_without_a_click(self):
        self.connect()
        self.run_for(1600)
        self.assertEqual(self.flow.match_phase, "waiting")
        self.run_for(700, left_eye=None)
        self.assertEqual(self.flow.match_phase, "waiting")
        self.assertEqual(len(self.env.calls), 1)
        self.flow.match_left("left_eye", self.ms * MS)
        self.assertEqual(self.flow.match_phase, "matched")
        self.assertEqual(self.env.calls[1:], ["confirm"])
        self.run_for(1300, left_eye=(0.5, 0.5))
        self.assertEqual(self.flow.step, "fit")

    def test_a_right_wink_swaps_the_cameras_before_confirming(self):
        self.connect()
        self.run_for(1600)
        self.env.points["right_eye"] = None
        self.run_for(1000)
        self.assertEqual(len(self.env.calls), 1)
        self.flow.match_left("right_eye", self.ms * MS)
        self.assertEqual(self.env.calls[1:], ["swap"])
        self.assertEqual(self.flow.match_phase, "swapping")
        self.env.ready = False
        self.run_for(100, right_eye=(0.5, 0.5))
        self.assertEqual(self.flow.match_phase, "swapping")
        self.assertEqual(self.env.calls[1:], ["swap"])
        self.env.ready = True
        self.run_for(33)
        self.assertEqual(self.env.calls[1:], ["swap", "confirm"])
        self.assertEqual(self.flow.match_phase, "matched")

    def test_no_typing_or_camera_activation_until_start(self):
        self.run_for(3000)
        self.assertEqual(self.env.calls, [])
        self.flow.proceed()
        self.assertEqual(self.env.calls, [("begin", (EYE_A, EYE_B), "Wearer 1")])

    def test_one_sided_loss_and_recovery_never_change_assignment(self):
        self.connect()
        self.run_for(1500)
        self.run_for(800, right_eye=None)
        self.run_for(2500, right_eye=(0.5, 0.5))
        self.assertEqual(self.flow.match_phase, "waiting")
        self.assertEqual(len(self.env.calls), 1)
        self.assertFalse(self.env.confirmed)

    def test_confirmed_cameras_skip_the_wink_and_back_skips_it_too(self):
        self.env.confirmed = True
        self.connect()
        self.run_for(33)
        self.assertEqual(self.flow.match_phase, "skipped")
        self.assertEqual(self.flow.step, "fit")
        self.flow.back()
        self.assertEqual(self.flow.step, "connect")

    def test_fit_check_unlocks_only_after_every_direction_and_a_steady_hold(self):
        self.env.confirmed = True
        self.connect()
        self.run_for(33)
        self.run_for(1500, right_eye=(0.5, 0.95), left_eye=(0.5, 0.5))
        self.assertFalse(self.flow.can_continue)
        eyes = self.flow.fit_status["eyes"]
        self.assertEqual(eyes["right_eye"]["color"], "danger")
        self.assertEqual(eyes["right_eye"]["guide"][0], "up")
        import math
        for step in range(300):
            angle = step * 2 * math.pi / 45
            point = (0.5 + 0.1 * math.cos(angle), 0.48 + 0.08 * math.sin(angle))
            self.run_for(33, right_eye=point, left_eye=point)
        self.assertTrue(self.flow.can_continue)
        self.assertEqual(self.flow.fit_status["heading"], "Both eyes look good")

    def test_screen_fit_pass_reaches_done_and_finish_closes(self):
        self.env.confirmed = True
        self.connect()
        self.run_for(33)
        self.flow.step = "screen"
        self.flow.start_screen_fit()
        self.assertEqual(self.flow.screen_phase, "running")
        self.run_for(66)
        self.assertEqual(self.flow.step, "screen")
        self.env.screen = ("passed", "Checked")
        self.run_for(33)
        self.assertEqual(self.flow.step, "done")
        self.flow.proceed()
        self.assertTrue(self.flow.finished)
        self.assertEqual(self.env.calls[-1], "finish")

    def test_a_doubted_fit_goes_straight_to_the_dots(self):
        self.env.confirmed = self.env.suspect = True
        self.connect()
        self.run_for(33)
        self.assertEqual((self.flow.step, self.flow.screen_phase), ("screen", "intro"))

    def test_back_from_the_dots_of_a_doubted_fit_returns_to_the_pictures(self):
        self.flow = SetupFlow(self.env, mode="match")
        self.env.suspect = True
        self.run_for(33)
        self.flow.match_left("left_eye", self.ms * MS)
        self.run_for(1300)
        self.assertEqual(self.flow.step, "screen")
        self.flow.back()
        self.assertEqual((self.flow.step, self.flow.match_phase), ("match", "starting"))

    def test_trouble_names_paused_failed_and_silent_cameras_only_where_they_are_needed(self):
        self.flow.follow_cameras("first", "error")
        self.run_for(33)
        self.assertIsNone(self.flow.trouble, "no camera is needed to look for the glasses")
        self.flow.follow_cameras("first", "connected")
        self.connect()
        self.env.ready = False
        self.run_for(3900)
        self.assertIsNone(self.flow.trouble)
        self.run_for(200)
        self.assertEqual(self.flow.trouble, "silent")
        for state, trouble in (("error", "failed"), ("paused", "paused")):
            self.flow.follow_cameras("first", state)
            self.run_for(33)
            self.assertEqual(self.flow.trouble, trouble)
        self.env.ready = True
        self.flow.follow_cameras("second", "connected")
        self.run_for(33)
        self.assertIsNone(self.flow.trouble)

    def test_check_fit_mode_is_a_single_step(self):
        flow = SetupFlow(self.env, mode="fit")
        self.assertEqual(flow.steps, ("fit",))
        flow = SetupFlow(self.env, mode="screen")
        flow.finish()
        self.assertTrue(flow.finished)
        self.assertEqual(self.env.calls[-1], "finish")


class FitCheckTests(unittest.TestCase):
    def test_stable_pupils_can_start_screen_fit_but_stale_samples_cannot(self):
        env = FakeEnv()
        flow = SetupFlow(env)
        flow.step = "fit"
        for step in range(100):
            flow.tick(step * 33 * MS)
        self.assertFalse(flow.can_continue)
        self.assertTrue(flow.fit_status["steady"])
        flow.fit_status = flow.fit.status(3800 * MS)
        flow.proceed(steady=True)
        self.assertEqual(flow.step, "fit")
        for step in range(120, 220):
            flow.tick(step * 33 * MS)
        flow.proceed(steady=True)
        self.assertEqual(flow.step, "screen")
        self.assertFalse(env.calls)

    def test_a_pupil_is_good_up_to_each_edge_of_the_box_and_close_just_beside_it(self):
        def view_of(point):
            check = FitCheck()
            for step in range(20):
                check.observe("right_eye", point, step * 33 * MS)
            eye = check.status(20 * 33 * MS)["eyes"]["right_eye"]
            return eye["box"], eye["view"]

        for edge, inside, close, far in (("left", (0.331, 0.5), (0.329, 0.5), (0.24, 0.5)),
                                         ("right", (0.669, 0.5), (0.671, 0.5), (0.76, 0.5)),
                                         ("top", (0.5, 0.281), (0.5, 0.279), (0.5, 0.19)),
                                         ("bottom", (0.5, 0.679), (0.5, 0.681), (0.5, 0.77))):
            with self.subTest(edge=edge):
                self.assertEqual(view_of(inside), ("success", "clear"))
                self.assertEqual(view_of(close), ("warning", "close"))
                self.assertEqual(view_of(far), ("neutral", "edge"))

    def test_lower_lid_and_lost_pupil_have_their_own_guidance(self):
        check = FitCheck()
        for step in range(60):
            check.observe("right_eye", (0.5, 0.66) if step % 3 == 0 else None, step * 33 * MS)
            check.observe("left_eye", None, step * 33 * MS)
        status = check.status(60 * 33 * MS)
        self.assertEqual(status["eyes"]["right_eye"]["label"], "Pupil behind the lower lid")
        self.assertEqual(status["eyes"]["left_eye"]["label"], "Can't find the pupil")
        self.assertFalse(status["ready"])


if __name__ == "__main__":
    unittest.main()
