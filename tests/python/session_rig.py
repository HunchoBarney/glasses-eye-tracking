"""A CalibrationSession on its own: made-up eyes and a test clock, without cameras, controller or windows."""
import os
import unittest

from clocks import MS, Clock
from synthetic_eyes import eyes_looking_at

from eyetrack_sdk import Sdk
from eyetrack_sdk.experimental import ExperimentalApi
from eyetrack_sdk.samples import SourceKind
from eyetrack_sdk.tracking import CalibrationSession


class SessionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sdk = Sdk(os.environ["EYETRACK_LIBRARY"])
        cls.api = ExperimentalApi(cls.sdk)

    def setUp(self):
        self.clock, self.sequence = Clock(), 0
        self.session = CalibrationSession(self.api, source_kind=SourceKind.SIMULATED)

    def pair(self, ns, target=(0.5, 0.5)):
        """The next image of each eye, taken at ns while the wearer looks at target."""
        self.sequence += 1
        return eyes_looking_at(target, self.clock.at(ns), self.sequence, SourceKind.SIMULATED)

    def wait_for_collection(self):
        """Paint the dot, then wait until its intro and the settle are over."""
        self.session.present_target(self.session.target_token, self.clock.ns)
        state = self.session.collection(self.clock.ns)
        if state["phase"] in ("countdown", "validation_intro"):
            self.clock.ns += int(state["remaining_ms"] * MS)
            self.session.tick(None, self.clock.now())
        self.clock.ns += 1_200 * MS

    def hold(self, offset=(0, 0), jitter=0):
        """Look at the dot, or this far beside it, for one whole collection. True when it was captured."""
        x, y = self.session.target
        self.wait_for_collection()
        for index in range(24):
            ns = self.clock.ns + index * 50 * MS
            seen_at = x + offset[0] + (jitter if index % 2 else -jitter), y + offset[1]
            self.session.tick(self.pair(ns, seen_at), self.clock.at(ns))
        self.clock.ns += 1_200 * MS
        self.session.tick(None, self.clock.now())
        return self.session.collection(self.clock.ns)["phase"] == "captured"

    def collect_target(self, offset=(0, 0), jitter=0):
        self.assertTrue(self.hold(offset, jitter))
        self.session.present_target(self.session.target_token, self.clock.ns)
        self.clock.ns += 600 * MS
        self.session.tick(None, self.clock.now())

    def live_session(self):
        self.session.start(1200, 700, mode="quick")
        for _ in range(len(self.session.train_targets) + len(self.session.validation_targets)):
            self.collect_target()
        self.assertEqual(self.session.stage, "live")
