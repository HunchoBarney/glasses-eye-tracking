"""Tray app logic without widgets: shortcuts, Start with Windows, wearers and
preferences, the saved pointer offset and the tray status copy."""
import json
import tempfile
import unittest
from pathlib import Path

from eyetrack_sdk.calibration_store import CalibrationStore
from eyetrack_sdk.errors import FaultCode
from eyetrack_sdk.hotkeys import (DEFAULT_SHORTCUTS, MOD_ALT, MOD_CONTROL, MOD_NOREPEAT, RUN_KEY, RUN_VALUE,
                                  WM_HOTKEY, GlobalHotkeys, StartWithWindows, command_works, parse_shortcut)
from eyetrack_sdk.status import LOST_AMBER_S, Situation, eye_meters, tray_status
from eyetrack_sdk.wearers import DEFAULT_SETTINGS, AppSettings, WearerStore


class FakeUser32:
    def __init__(self, taken=()):
        self.taken, self.calls = set(taken), []

    def register(self, hwnd, identifier, modifiers, key):
        self.calls.append(("register", identifier, modifiers, key))
        return (modifiers & ~MOD_NOREPEAT, key) not in self.taken

    def unregister(self, hwnd, identifier):
        self.calls.append(("unregister", identifier))
        return True


class FakeRegistry:
    HKEY_CURRENT_USER, KEY_SET_VALUE, REG_SZ = "HKCU", 2, 1

    def __init__(self):
        self.values = {}

    class _Key:
        def __init__(self, path):
            self.path = path

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    def OpenKey(self, root, path):
        return self._Key(path)

    def CreateKeyEx(self, root, path, reserved, access):
        return self._Key(path)

    def QueryValueEx(self, key, name):
        if (key.path, name) not in self.values:
            raise FileNotFoundError(name)
        return self.values[(key.path, name)], self.REG_SZ

    def SetValueEx(self, key, name, reserved, kind, value):
        self.values[(key.path, name)] = value

    def DeleteValue(self, key, name):
        if (key.path, name) not in self.values:
            raise FileNotFoundError(name)
        del self.values[(key.path, name)]


class HotkeyTests(unittest.TestCase):
    def test_shortcut_text_parses_to_win32_modifiers_and_keys(self):
        self.assertEqual(parse_shortcut("Ctrl+Alt+J"), (MOD_CONTROL | MOD_ALT, ord("J")))
        self.assertEqual(parse_shortcut("ctrl + alt + space"), (MOD_CONTROL | MOD_ALT, 0x20))
        self.assertEqual(parse_shortcut("Alt+F4")[1], 0x73)
        for bad in ("J", "Shift+J", "Ctrl+", "Ctrl+Alt+Nope", "Hyper+J", "Ctrl+J+K"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_shortcut(bad)

    def test_defaults_cover_the_four_actions(self):
        self.assertEqual(DEFAULT_SHORTCUTS, {"fix_offset": "Ctrl+Alt+Space", "toggle_dot": "Ctrl+Alt+G",
                                             "jump_pointer": "Ctrl+Alt+J", "pause": "Ctrl+Alt+P"})

    def test_a_shortcut_owned_by_another_app_is_reported_and_the_rest_still_work(self):
        user32 = FakeUser32(taken={(MOD_CONTROL | MOD_ALT, ord("G"))})
        hotkeys = GlobalHotkeys(user32)
        failed = hotkeys.register(42, DEFAULT_SHORTCUTS)
        self.assertEqual(set(failed), {"toggle_dot"})
        self.assertIn("another app", failed["toggle_dot"])
        self.assertEqual(sorted(hotkeys.registered.values()), ["fix_offset", "jump_pointer", "pause"])
        self.assertTrue(all(call[2] & MOD_NOREPEAT for call in user32.calls))
        identifier = next(key for key, action in hotkeys.registered.items() if action == "jump_pointer")
        self.assertEqual(hotkeys.action(WM_HOTKEY, identifier), "jump_pointer")
        self.assertIsNone(hotkeys.action(WM_HOTKEY + 1, identifier))
        self.assertIsNone(hotkeys.action(WM_HOTKEY, 1))
        hotkeys.unregister_all()
        self.assertEqual(hotkeys.registered, {})
        self.assertEqual(sum(call[0] == "unregister" for call in user32.calls), 3)

    def test_start_with_windows_is_one_user_run_value(self):
        registry = FakeRegistry()
        login = StartWithWindows(registry)
        self.assertTrue(login.available)
        self.assertIsNone(login.command())
        login.set(True, '"pythonw.exe" "eyetrack.pyw"')
        self.assertEqual(registry.values, {(RUN_KEY, RUN_VALUE): '"pythonw.exe" "eyetrack.pyw"'})
        self.assertEqual(login.command(), '"pythonw.exe" "eyetrack.pyw"')
        with self.assertRaises(ValueError):
            login.set(True, "")
        login.set(False)
        login.set(False)
        self.assertEqual(registry.values, {})


    def test_a_start_command_counts_only_while_its_files_exist(self):
        with tempfile.TemporaryDirectory() as folder:
            runner, script = Path(folder) / "pythonw.exe", Path(folder) / "eyetrack.pyw"
            for path in (runner, script):
                path.touch()
            command = f'"{runner}" "{script}"'
            self.assertTrue(command_works(command))
            script.unlink()
            self.assertFalse(command_works(command))
        self.assertFalse(command_works(None))
        self.assertTrue(command_works("old launcher"), "a command without full paths cannot be judged")

    def test_a_run_value_that_is_not_text_is_no_command(self):
        registry = FakeRegistry()
        registry.values[RUN_KEY, RUN_VALUE] = 7
        self.assertIsNone(StartWithWindows(registry).command())


class WearerAndSettingsTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_wearers_are_one_file_each_and_a_repeated_name_is_the_same_wearer(self):
        store = WearerStore(self.root / "wearers")
        priya = store.create("  Priya   Raman ")
        self.assertEqual((priya.id, priya.name, priya.first_name), ("priya-raman", "Priya Raman", "Priya"))
        self.assertEqual(store.create("priya raman").id, priya.id)
        other = store.create("Priya-Raman!")
        self.assertEqual(other.id, "priya-raman-2")
        self.assertEqual([wearer.id for wearer in store.list()], ["priya-raman", "priya-raman-2"])
        self.assertFalse(priya.has_mapping)
        for bad in ("", "   ", "x" * 41):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                store.create(bad)
        self.assertIsNone(store.get("../settings"))
        store.delete(other.id)
        self.assertIsNone(store.get(other.id))
        with self.assertRaises(ValueError):
            store.delete(other.id)

    def test_settings_default_to_start_at_login_and_reject_unknown_values(self):
        path = self.root / "settings.json"
        settings = AppSettings(path)
        self.assertTrue(settings["start_at_login"])
        self.assertTrue(settings["show_dot"])
        settings.set(dot_size="large", show_dot=False, wearer="priya-raman")
        reloaded = AppSettings(path)
        self.assertEqual((reloaded["dot_size"], reloaded["show_dot"], reloaded["wearer"]),
                         ("large", False, "priya-raman"))
        with self.assertRaises(ValueError):
            settings.set(dot_size="huge")
        with self.assertRaises(KeyError):
            settings.set(colour="red")
        path.write_text(json.dumps({"version": 1, "dot_size": "huge", "show_dot": "yes", "wearer": 3}))
        damaged = AppSettings(path)
        self.assertEqual((damaged["dot_size"], damaged["show_dot"], damaged["wearer"]),
                         (DEFAULT_SETTINGS["dot_size"], True, None))
        path.write_text("{broken")
        self.assertEqual(AppSettings(path).values, DEFAULT_SETTINGS)


    def test_a_deeply_nested_settings_file_means_the_defaults(self):
        path = self.root / "settings.json"
        for depth in (5_000, 30_000):
            path.write_text("[" * depth + "]" * depth)
            self.assertEqual(AppSettings(path).values, DEFAULT_SETTINGS)

    def test_a_wearer_file_with_a_damaged_date_is_still_listed(self):
        store = WearerStore(self.root / "wearers")
        store.create("Sam")
        for name, created in (("ann", 5), ("bo", ["2026"]), ("cy", None)):
            (store.root / f"{name}.json").write_text(json.dumps(
                {"version": 1, "wearer": name, "name": name.title(), "created": created}))
        self.assertEqual([wearer.name for wearer in store.list()], ["Ann", "Bo", "Cy", "Sam"])


class OffsetPersistenceTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.store = CalibrationStore(folder.name, wearer="priya")

    def test_offset_is_saved_beside_the_mapping_and_a_new_mapping_resets_it(self):
        self.assertEqual(self.store.offset(), (0.0, 0.0))
        self.store.save({"eye_mode": "detail"}, {"training": [[0.1] * 6]})
        self.store.update_metadata(name="Priya")
        self.store.save_offset((0.02, -0.01))
        self.assertEqual(self.store.offset(), (0.02, -0.01))
        self.assertEqual(self.store.load(), ({"eye_mode": "detail"}, {"training": [[0.1] * 6]}))
        self.assertEqual(self.store.metadata()["name"], "Priya")
        self.store.save({"eye_mode": "detail"}, {"training": [[0.2] * 6]})
        self.assertEqual(self.store.offset(), (0.0, 0.0))
        self.assertEqual(self.store.metadata()["name"], "Priya")

    def test_bad_offsets_and_fields_are_refused(self):
        for bad in ((float("nan"), 0), (0, float("inf")), (1.5, 0)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.store.save_offset(bad)
        with self.assertRaises(ValueError):
            self.store.update_metadata(mapping={})
        self.store.save_offset((0.01, 0.01))
        document = json.loads(self.store.path.read_text())
        document["offset"] = [5, 0]
        self.store.path.write_text(json.dumps(document))
        self.assertEqual(self.store.offset(), (0.0, 0.0))
        self.store.delete()
        self.assertFalse(self.store.path.exists())


class TrayStatusTests(unittest.TestCase):
    TRACKING = {"connection": "connected", "has_mapping": True, "dot_state": "tracking"}

    def status(self, **changes):
        return tray_status(Situation(**{**self.TRACKING, **changes}))

    def test_unavailable_gaze_takes_priority_over_hidden_dot_or_previous_support(self):
        for state in ("lost", "blink", "uncertain", "tracking"):
            with self.subTest(state=state):
                result = self.status(dot_state=state, can_point=False, weak_eye="left_eye", dot_hidden=True)
                self.assertNotEqual(result.color, "success")
                self.assertNotIn("Both eyes", result.detail)
                self.assertNotEqual(result.title, "Tracking")

    def test_tracking_lines_and_their_detail(self):
        self.assertEqual(self.status().title, "Tracking")
        self.assertEqual(self.status().detail, "Both eyes")
        self.assertEqual(self.status(dot_state="one_eye", one_eye="left_eye").detail,
                         "Left eye only, right eye hidden")
        self.assertEqual(self.status(dot_hidden=True).detail, "Dot hidden · Ctrl+Alt+G shows it")
        self.assertEqual(self.status(offscreen=True).detail, "You are looking away from the screen")
        for state in ("uncertain", "blink"):
            self.assertEqual(self.status(dot_state=state).color, "success")

    def test_each_problem_has_one_line_and_its_fix(self):
        cases = {
            "Not set up": ({"setup_needed": True}, "setup"),
            "Paused": ({"paused": True}, "resume"),
            "Glasses not connected": ({"connection": "error", "fault": FaultCode.CAMERA_MISSING}, "reconnect"),
            "Eye camera in use": ({"connection": "error", "fault": FaultCode.CAMERA_BUSY}, "reconnect"),
            "Camera access is off": ({"connection": "error", "fault": FaultCode.CAMERA_DENIED}, "reconnect"),
            "Dot unavailable": ({"fault": FaultCode.DISPLAY_FAILED}, "reconnect"),
            "Eye cameras disconnected": ({"connection": "error"}, "reconnect"),
            "Match your eyes": ({"confirmed": False}, "match"),
            "Fit to screen to see the dot": ({"has_mapping": False}, "fit_screen"),
            "Can't see your eyes": ({"dot_state": "lost", "lost_for_s": LOST_AMBER_S}, "check_fit"),
            "Right eye hard to see": ({"weak_eye": "right_eye"}, "check_fit"),
        }
        for title, (changes, action) in cases.items():
            with self.subTest(title=title):
                result = self.status(**changes)
                self.assertEqual((result.title, result.action), (title, action))
                self.assertTrue(result.action_label)
        self.assertEqual(self.status(dot_state="lost", lost_for_s=1).title, "Tracking")
        self.assertEqual(self.status(dot_state="parked").title, "Glasses off")
        self.assertEqual(self.status(calibrating=True).title, "Fitting to screen")
        self.assertEqual(self.status(connection="starting").title, "Connecting")

    def test_eye_meters_list_left_first_and_mark_missing_data(self):
        rows = eye_meters({"right_eye": {"recent_pupil_support": 0.97, "status_state": "tracking"},
                           "left_eye": {"recent_pupil_support": 0.02, "status_state": "searching"}})
        self.assertEqual(rows, [("Left eye", 0.02, "danger", "2%"), ("Right eye", 0.97, "success", "97%")])
        self.assertEqual(eye_meters({})[0], ("Left eye", None, "neutral", "None"))


if __name__ == "__main__":
    unittest.main()
