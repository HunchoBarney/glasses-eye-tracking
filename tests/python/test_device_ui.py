"""Device screens on an isolated synthetic rig."""
import unittest

import test_guided_setup as setup
import test_tray_app as rig


@unittest.skipIf(rig.QApplication is None, "PySide6 is not installed")
class DeviceUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rig.setUpModule()

    def setUp(self):
        setup.GuidedSetupTests.setUp(self)

    def test_compact_picture_choices_fit_without_scrolling(self):
        from PySide6.QtTest import QTest
        self.window.resize(544, 360)
        self.app.processEvents()
        QTest.keyClick(self.window, rig.Qt.Key.Key_Return)
        cards = self.window.pages["match"].cards
        self.assertTrue(rig.pump(lambda: self.flow.match_phase == "waiting" and
                                 all(panel.choose.isEnabled() for panel in cards.values()), 6))
        self.app.processEvents()
        self.assertEqual(self.window.scroll_area.horizontalScrollBar().maximum(), 0)
        self.assertEqual(self.window.scroll_area.verticalScrollBar().maximum(), 0)
        for i, panel in enumerate(cards.values(), 1):
            self.assertTrue(panel.choose.isVisible())
            self.assertEqual(panel.view.accessibleName(), f"Picture {i} camera view")

    def test_appearance_persists_and_dot_controls_keep_their_keyboard_actions(self):
        from PySide6.QtTest import QTest

        from eyetrack_sdk.shell import theme
        from eyetrack_sdk.shell.settings_pages import DotOptions
        from eyetrack_sdk.shell.widgets import Segmented
        from eyetrack_sdk.wearers import AppSettings
        ui = self.shell.open_settings()
        self.assertTrue(theme.current().dark)
        appearance = ui.findChild(Segmented)
        QTest.keyClick(appearance, rig.Qt.Key.Key_Right)
        self.assertFalse(theme.current().dark)
        self.assertEqual(AppSettings(self.shell.settings.path)["appearance"], "light")
        QTest.keyClick(appearance, rig.Qt.Key.Key_Left)
        self.assertTrue(theme.current().dark)
        ui.show_page("dot")
        controls = ui.findChildren(DotOptions)
        self.assertEqual(len(controls), 2)
        for control in controls:
            QTest.keyClick(control, rig.Qt.Key.Key_Right)
        self.assertEqual(self.shell.settings["dot_size"], "large")
        self.assertEqual(self.shell.settings["dot_opacity"], "high")
        self.assertIsNone(self.shell.controller.runtime)
