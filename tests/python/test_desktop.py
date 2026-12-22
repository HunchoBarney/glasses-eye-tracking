"""Screens: where they are, which dots cover them, and which monitor is behind a name."""
import unittest

from eyetrack_sdk.desktop import Display, desktop_point, desktop_targets, monitor_model


class DesktopGeometryTests(unittest.TestCase):
    def test_negative_monitor_origins_and_pixel_centers(self):
        display = Display("left", -1920, -120, 1920, 1080)
        self.assertEqual(display.point((0, 0)), (-1920, -120))
        self.assertEqual(display.point((1, 1)), (-1, 959))
        self.assertTrue(display.contains((-1, 959)))
        self.assertFalse(display.contains((0, 959)))
        self.assertIsNone(display.point((1.01, 0.5)))

    def test_desktop_preview_does_not_project_into_gaps(self):
        screens = (Display("left", -200, 0, 100, 100),
                   Display("main", 0, 0, 100, 100, True))
        self.assertIsNone(desktop_point(screens, (0.5, 0.5)))
        self.assertEqual(desktop_point(screens, (0, 0)), (-200, 0))
        self.assertEqual(desktop_point(screens, (1, 1)), (99, 99))

    def test_desktop_targets_cover_each_display_with_spread_points(self):
        screens = (Display("left", -100, 0, 100, 100),
                   Display("main", 0, 0, 100, 100, True))
        local = ((0.5, 0.5), (0.1, 0.1), (0.9, 0.1), (0.1, 0.9), (0.9, 0.9))
        targets = desktop_targets(screens, local)
        self.assertEqual(len(targets), 6)
        left_points = [desktop_point(screens, target) for target in targets]
        self.assertTrue(all(point is not None for point in left_points))
        left_count = sum(1 for point in left_points if point[0] < 0)
        self.assertEqual((left_count, len(targets) - left_count), (3, 3))
        self.assertEqual(desktop_targets((), local), local)
        self.assertEqual(desktop_targets(screens[:1], local), local)
        validation = desktop_targets(screens, local[:4], minimum=2)
        self.assertEqual(len(validation), 4)


class MonitorModelTests(unittest.TestCase):
    ACTIVE, ATTACHED = 1, 2

    def model(self, *monitors):
        def enumerate_devices(name, index, device, flags):
            self.assertEqual((name, flags), ("screen", 0))
            if index >= len(monitors):
                return 0
            device._obj.id, device._obj.flags = monitors[index]
            return 1
        return monitor_model("screen", enumerate_devices)

    def test_the_model_does_not_depend_on_the_port_or_the_driver_number(self):
        for port in ("0002", "0011"):
            self.assertEqual(self.model((rf"MONITOR\GSM5B08\{{4d36e96e-e325-11ce-bfc1-08002be10318}}\{port}",
                                         self.ACTIVE | self.ATTACHED)), "GSM5B08")

    def test_mirrored_monitors_count_together_and_inactive_ones_do_not(self):
        one, two = r"MONITOR\GSM5B08\{x}\0001", r"MONITOR\DEL4141\{x}\0002"
        self.assertEqual(self.model((one, self.ACTIVE), (two, self.ACTIVE)), "DEL4141+GSM5B08")
        self.assertEqual(self.model((two, self.ATTACHED), (one, self.ACTIVE)), "GSM5B08")

    def test_a_monitor_that_windows_does_not_know_has_no_model(self):
        for name in ("", "MONITOR", r"MONITOR\Default_Monitor\{x}\0001", "MONITOR\\"):
            with self.subTest(name=name):
                self.assertEqual(self.model((r"MONITOR\GSM5B08\{x}\0001", self.ACTIVE), (name, self.ACTIVE)), "")
        self.assertEqual(self.model(), "")
