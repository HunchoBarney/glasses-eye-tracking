"""The real controller, tracking runtime and screen fit, with made-up eyes, no cameras and no windows."""
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from clocks import MS, Clock
from fake_cameras import PROFILE
from synthetic_eyes import eyes_looking_at

from eyetrack_sdk import Sdk
from eyetrack_sdk.app_controller import AppController, CommandError
from eyetrack_sdk.calibration_store import CalibrationStore
from eyetrack_sdk.desktop import Display
from eyetrack_sdk.presentation import ReferencePresenter
from eyetrack_sdk.runtime import TrackingRuntime
from eyetrack_sdk.samples import SourceKind

EYES = ("right_eye", "left_eye")
SCREEN = Display("test-display", -1200, 0, 1200, 700, True)


class ControllerTest(unittest.TestCase):
    """A wearer in front of one screen, with both pupils tracked and no fit yet."""

    @classmethod
    def setUpClass(cls):
        cls.sdk = Sdk(os.environ["EYETRACK_LIBRARY"])

    def setUp(self):
        self.clock, self.sequence, self.slip = Clock(), 0, 0
        for module in ("app_controller", "calibration_store", "desktop_output", "screen_fit"):
            self.start_patch(f"eyetrack_sdk.{module}.time", SimpleNamespace(monotonic=self.clock.monotonic))
        self.start_patch("eyetrack_sdk.runtime.CameraCapture", Mock(side_effect=AssertionError("opened a camera")))
        self.start_patch("eyetrack_sdk.app_controller.AppController.PUBLISH_SECONDS", 0)
        self.root, self.marker, self.dot_marker = Mock(), Mock(), Mock()
        self.idle = []
        self.root.after_idle.side_effect = self.idle.append
        self.presenter = ReferencePresenter(self.root, self.marker)
        self.runtime, self.controller = self.new_session()
        self.feed(0)

    def start_patch(self, target, replacement):
        patcher = patch(target, replacement)
        patcher.start()
        self.addCleanup(patcher.stop)

    def new_runtime(self, *, profile=PROFILE, eye_mode="detail", confirmed=True):
        runtime = TrackingRuntime(self.sdk, profile, eye_mode=eye_mode, assignment_confirmed=confirmed)
        clock = patch.object(runtime.capture_api, "now", self.clock.now)
        clock.start()
        self.addCleanup(clock.stop)
        runtime.start, runtime.ready = Mock(), True
        runtime.selected_regions.update(EYES)
        return runtime

    def new_session(self, store=None, *, displays=(SCREEN,), **options):
        """The cameras are opened, by a start of the app or by a reconnect."""
        runtime = self.new_runtime(**options)
        controller = AppController(lambda: runtime, reference=self.presenter, dot_marker=self.dot_marker,
                                   calibration_store=store)
        controller.update_displays(displays)
        self.addCleanup(controller.close)
        controller.start()
        controller.tick()
        return runtime, controller

    # The wearer's eyes.

    def look_at_dot(self, target):
        """Where the eyes look while this dot is shown. Replaced by tests in which the wearer looks elsewhere."""
        return target

    def feed(self, after_ns):
        """The next eye images, this much later. The wearer looks at the dot of the running fit."""
        self.see(self.look_at_dot(self.runtime.session.target or (0.5, 0.5)), after_ns, fit=True)

    def gaze(self, target, *, left_target=None):
        """The next eye images, looking at target. left_target makes the eyes disagree."""
        self.see(target, 33 * MS, left_target=left_target)

    def see(self, target, after_ns, *, left_target=None, fit=False):
        self.clock.ns += after_ns
        self.sequence += 1
        now, session = self.clock.now(), self.runtime.session
        pair = eyes_looking_at(target, now, self.sequence, SourceKind.LIVE, left_point=left_target, slip=self.slip)
        self.runtime.observations = dict(zip(EYES, pair, strict=True))
        if fit:
            session.tick(pair, now)
        self.runtime.dot.submit(session.estimate(pair, now))
        self.controller.tick()

    def pick_pupil(self):
        """The wearer points at the pupil in one picture."""
        views = Mock(select_pupil=lambda role, **_: self.runtime.set_region(role, 200, 200, 640, 480))
        with patch.object(self.controller.cameras, "eye_views", views):
            self.controller.select_pupil("right_eye", sequence=1, generation=1, x=200, y=200)

    # The steps of a screen fit.

    def start_fit(self, scope="all", **options):
        self.command(self.controller.start_screen_fit, scope=scope, **options)

    def acknowledge(self):
        """The dot has been painted."""
        self.controller.tick()
        while self.idle:
            self.idle.pop(0)()

    def wait_for_dot(self):
        """Until the next dot has arrived, is painted, and may be looked at."""
        self.controller.tick()
        if self.presenter.animation is not None:
            self.feed(350 * MS + 1)
        self.acknowledge()
        state = self.runtime.session.collection(self.clock.ns)
        if state["phase"] in ("countdown", "validation_intro"):
            self.feed(int(state["remaining_ms"] * MS))

    def hold_still(self):
        """Look at the dot for the whole settle and the whole collection."""
        self.feed(1_200 * MS)
        for _ in range(30):
            self.feed(40 * MS)

    def capture_dot(self):
        self.wait_for_dot()
        self.hold_still()
        self.assertEqual(self.runtime.session.collection(self.clock.ns)["phase"], "captured")

    def finish_dot(self):
        """Capture one dot and wait until the "Captured" pause is over."""
        self.capture_dot()
        self.acknowledge()
        self.feed(600 * MS)

    def complete_fit(self, scope="all"):
        self.start_fit(scope)
        for _ in range(self.runtime.session.dots.number[1]):
            self.finish_dot()
        self.assertEqual(self.runtime.session.stage, "live")
        self.controller.tick()

    def new_store(self, **options):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        store = self.controller.fit.store = CalibrationStore(folder.name, **options)
        return store

    def main_screen_fit(self):
        store = self.new_store()
        self.complete_fit("main")
        return store

    def saved_fit(self):
        """A checked fit in its file, with an offset of its own."""
        store = self.new_store()
        self.complete_fit()
        self.controller.fit.offset = (0.05, -0.02)
        store.save_offset(self.controller.fit.offset)
        return store, self.runtime.session.calibration_id

    # What the app does and shows.

    def command(self, action, **options):
        action(**options)
        self.controller.tick()

    def state(self):
        """What the windows are told. Up to date after every tick, action and new pair of eye images."""
        return self.controller.state

    def dot(self):
        return self.state()["output"]["dot"]

    def assert_no_gaze_action(self):
        """The pointer and the offset must stay where they are."""
        self.assertIsNone(self.controller.gaze_pixel())
        offset = self.controller.fit.offset
        with self.assertRaises(CommandError):
            self.controller.fix_offset((-600, 350))
        self.assertEqual(self.controller.fit.offset, offset)
