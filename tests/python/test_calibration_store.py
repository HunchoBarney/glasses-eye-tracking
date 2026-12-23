import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from eyetrack_sdk.calibration_store import CalibrationStore, app_data_dir, same_setup


class CalibrationStoreTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = folder.name

    def test_default_location_is_the_users_app_data_not_the_repository(self):
        with patch("eyetrack_sdk.calibration_store.sys.platform", "win32"), \
                patch.dict(os.environ, {"APPDATA": self.root}):
            self.assertEqual(app_data_dir(), app_data_dir().__class__(self.root) / "EyeTrack")
            self.assertEqual(CalibrationStore(wearer="kv").path.parent.parent, app_data_dir())

    def test_each_other_system_keeps_wearers_where_its_apps_do(self):
        for system, folder in (("darwin", "Library/Application Support/EyeTrack"), ("linux", ".config/EyeTrack")):
            with (patch("eyetrack_sdk.calibration_store.sys.platform", system), patch.dict(os.environ),
                  patch("eyetrack_sdk.calibration_store.Path.home", return_value=Path(self.root))):
                os.environ.pop("XDG_CONFIG_HOME", None)
                self.assertEqual(app_data_dir(), Path(self.root) / folder)

    def test_the_place_of_the_screen_is_given_only_for_a_trusted_fit(self):
        store, key = CalibrationStore(self.root), {"fit": 1}
        self.assertIsNone(store.scene_reference(key))
        eyes = {"left_eye": ["a", 1], "right_eye": ["b", 2]}
        store.save({"eyes": eyes}, {"calibration_id": 1})
        store.save_scene_reference(key, [1, 2])
        self.assertEqual(store.scene_reference(key), [1, 2])
        store.quarantine(eyes)
        self.assertIsNone(store.scene_reference(key))
        store.save_scene_reference(key, [3, 4])
        self.assertIsNone(store.select([{"eyes": {**eyes, "left_eye": ["c", 1]}}]))
        self.assertIsNone(store.scene_reference(key), "no fit was found")

    def test_round_trip_and_rejection_of_damaged_files(self):
        store = CalibrationStore(self.root, wearer="kv")
        self.assertIsNone(store.load())
        store.save({"eye_mode": "detail"}, {"training": [[0.1] * 6]})
        self.assertEqual(store.load(), ({"eye_mode": "detail"}, {"training": [[0.1] * 6]}))
        self.assertEqual(CalibrationStore(self.root, wearer="other").load(), None)
        store.path.write_text("{not json", encoding="utf-8")
        self.assertIsNone(store.load())
        store.path.write_text(json.dumps({"version": 99, "fingerprint": {}, "mapping": {}}), encoding="utf-8")
        self.assertIsNone(store.load())

    def test_misfiled_fit_and_oversized_offsets_are_not_restored(self):
        store = CalibrationStore(self.root, wearer="one")
        store.save({"eye_mode": "detail"}, {"training": [[0.1] * 6]})
        document = json.loads(store.path.read_text())
        for offset in ([0.34, 0.34], [True, 0], [10**400, 0]):
            store.path.write_text(json.dumps({**document, "offset": offset}))
            self.assertEqual(store.offset(), (0, 0))
        store.path.write_text(json.dumps({**document, "wearer": "other"}))
        self.assertIsNone(store.load())

    def test_transient_read_error_cannot_replace_a_good_fit_with_metadata(self):
        store = CalibrationStore(self.root)
        store.save({"eye_mode": "detail"}, {"training": [[0.1] * 6]})
        previous = store.path.read_bytes()
        with patch("pathlib.Path.open", side_effect=PermissionError("busy")):
            with self.assertRaises(PermissionError):
                store.update_metadata(name="Sam")
        self.assertEqual(store.path.read_bytes(), previous)

    def test_legacy_fit_offset_and_scene_survive_other_fits_and_metadata_changes(self):
        store = CalibrationStore(self.root, wearer="sam")
        wide = {"eyes": {"left_eye": ["a", 1], "right_eye": ["b", 2]}, "eye_mode": "detail"}
        fast = {**wide, "eye_mode": "fast"}
        key = {"fit": 1, "camera": "scene"}
        original = {"version": 1, "name": "Sam", "wearer": "sam", "created": "then", "used": "then",
                    "eyes": {"left": 3},
                    "fingerprint": wide, "mapping": {"calibration_id": 1}, "offset": [0.02, -0.03],
                    "scene": {"key": key, "corners": [1, 2]}}
        store.path.write_text(json.dumps(original))
        legacy = store.path.read_bytes()
        self.assertEqual(store.select([wide]), (wide, original["mapping"], (0.02, -0.03), False))
        self.assertEqual(store.path.read_bytes(), legacy)
        store.save(fast, {"calibration_id": 2})
        store.save_offset((0.11, 0.01))
        store.update_metadata(created="now")
        fresh = CalibrationStore(self.root, wearer="sam")
        self.assertEqual(fresh.select([wide]), (wide, original["mapping"], (0.02, -0.03), False))
        self.assertEqual(fresh.scene_reference(key), [1, 2])
        fresh.save_offset((-0.01, 0.01))
        fresh.save_scene_reference(key, [2, 3])
        self.assertEqual(store.offset(), (0.11, 0.01))
        self.assertIsNone(store.scene_reference(key))
        self.assertEqual(fresh.offset(), (-0.01, 0.01))
        self.assertEqual(fresh.scene_reference(key), [2, 3])
        self.assertEqual(fresh.metadata(), {"name": "Sam", "created": "now", "eyes": {"left": 3}})
        store.save(wide, {"calibration_id": 3})
        self.assertIsNone(store.scene_reference(key))
        with self.assertRaises(OSError):
            fresh.save_offset((0.1, 0.1))
        self.assertEqual(store.offset(), (0, 0))
        self.assertEqual(len(json.loads(store.path.read_text())["fits"]), 1)

    def test_slip_quarantines_this_wearer_and_eye_pair_only_and_cannot_revive_other_modes(self):
        store = CalibrationStore(self.root)
        other = CalibrationStore(self.root, wearer="other")
        eyes = {"left_eye": ["a", 1], "right_eye": ["b", 2]}
        wide = {"eyes": eyes, "eye_mode": "detail"}
        fast = {**wide, "eye_mode": "fast"}
        separate = {**wide, "eyes": {**eyes, "left_eye": ["c", 1]}}
        for i, fingerprint in enumerate((wide, separate, fast), 1):
            store.save(fingerprint, {"calibration_id": i})
        other.save(wide, {"calibration_id": 4})
        store.quarantine(eyes)
        store.update_metadata(name="Sam")
        saved = CalibrationStore(self.root)
        for key in (wide, fast):
            self.assertTrue(saved.select([key])[3])
            self.assertIsNone(saved.load())
            with self.assertRaises(OSError):
                saved.save_offset((0.02, 0.02))
        self.assertFalse(saved.select([separate])[3])
        self.assertFalse(other.select([wide])[3])
        saved.save(fast, {"calibration_id": 5})
        self.assertFalse(saved.select([fast])[3])
        self.assertTrue(saved.select([wide])[3])

    def test_unreadable_or_misfiled_profiles_are_not_replaced_on_save(self):
        store = CalibrationStore(self.root)
        for contents in ("{broken", '{"version":1,"wearer":"other"}', '{"version":2,"wearer":"default"}'):
            store.path.write_text(contents)
            with self.assertRaises(OSError):
                store.save({"eye_mode": "fast"}, {"calibration_id": 1})
            self.assertEqual(store.path.read_text(), contents)

    def test_damaged_screens_or_monitors_never_match_a_new_name(self):
        screen = {"identity": "one", "left": 0, "top": 0, "width": 100, "height": 100, "primary": True}
        now = {"displays": [{**screen, "identity": "two"}]}
        self.assertTrue(same_setup({"displays": [screen]}, {"one": "GSM5B08"}, now, {"two": "GSM5B08"}))
        for monitors in (None, [], {}, "GSM5B08", {"one": ""}, {"one": None}, {"one": ["GSM5B08"]}, {"two": "GSM5B08"}):
            with self.subTest(monitors=monitors):
                self.assertFalse(same_setup({"displays": [screen]}, monitors, now, {"two": "GSM5B08"}))
                self.assertFalse(same_setup({"displays": [screen]}, monitors, now, {}))
        for displays in (None, "one", 1, [], [1], ["one"], [screen, screen], [{**screen, "identity": ["one"]}],
                         [{**screen, "identity": None}], [{"identity": "one"}]):
            with self.subTest(displays=displays):
                self.assertFalse(same_setup({"displays": displays}, {"one": "GSM5B08"}, now, {"two": "GSM5B08"}))

    def test_wearer_names_cannot_escape_the_store(self):
        for wearer in ("", "../x", "a/b", "x" * 65, None):
            with self.subTest(wearer=wearer), self.assertRaises(ValueError):
                CalibrationStore(self.root, wearer=wearer)


if __name__ == "__main__":
    unittest.main()
