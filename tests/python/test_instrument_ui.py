"""Desktop controls on simulated cameras with no desktop integration."""
from dataclasses import replace
import unittest

import test_guided_setup as setup
import test_tray_app as rig
from eyetrack_sdk.status import Status


@unittest.skipIf(rig.QApplication is None, "PySide6 is not installed")
class InstrumentTests(unittest.TestCase):
    def test_optional_name_and_enter_from_the_initial_focus(self):
        from PySide6.QtTest import QTest
        setup.GuidedSetupTests.setUp(self)
        window = self.window
        self.app.processEvents()
        name = window.pages["connect"]["name"]
        self.assertFalse(name.isVisible())
        self.assertIsNone(self.shell.controller.runtime)
        QTest.keyClick(window.focusWidget(), rig.Qt.Key.Key_Return)
        self.assertEqual(self.flow.step, "match")
        self.assertEqual(self.shell.current_wearer().name, "Wearer 1")

    def test_cancelling_name_returns_to_automatic_naming(self):
        from PySide6.QtTest import QTest
        setup.GuidedSetupTests.setUp(self)
        self.app.processEvents()
        name = self.window.pages["connect"]["name"]
        self.window.rename.click()
        self.assertTrue(name.hasFocus())
        QTest.keyClicks(name, "Sam")
        self.assertEqual(self.flow.name, "Sam")
        self.window.rename.click()
        self.assertFalse(name.isVisible())
        self.assertFalse(self.flow.name)
        self.assertIsNone(self.shell.controller.runtime)

    def test_flyout_row_and_switch_each_toggle_exactly_once(self):
        from PySide6.QtTest import QTest
        from eyetrack_sdk.shell.flyout import Flyout, FlyoutModel
        flyout = Flyout()
        self.addCleanup(flyout.close)
        actions = []
        flyout.action.connect(actions.append)
        model = FlyoutModel(status=Status("Tracking", "success", "Both eyes"), wearer_name="Sam", failed={},
                            has_mapping=True, paused=False, setup_needed=False, motion=False, can_undo=False, can_point=True,
                            show_dot=True)
        flyout.update_view(model)
        QTest.keyClick(flyout.dot_row, rig.Qt.Key.Key_Return)
        flyout.update_view(replace(model, show_dot=False))
        flyout.dot_switch.click()
        self.assertEqual(actions, ["toggle_dot", "toggle_dot"])

    @classmethod
    def setUpClass(cls):
        rig.setUpModule()
