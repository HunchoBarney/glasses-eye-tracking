import json
import os
import tempfile
import unittest
from unittest.mock import patch

from eyetrack_sdk.calibration_store import CalibrationStore, app_data_dir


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
                store.update_metadata(used="today")
        self.assertEqual(store.path.read_bytes(), previous)

    def test_wearer_names_cannot_escape_the_store(self):
        for wearer in ("", "../x", "a/b", "x" * 65, None):
            with self.subTest(wearer=wearer), self.assertRaises(ValueError):
                CalibrationStore(self.root, wearer=wearer)


if __name__ == "__main__":
    unittest.main()
