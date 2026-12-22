import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from eyetrack_sdk import (
    CameraIntrinsics, Feature, Orientation, PixelFormat, Sdk, SdkError, Status,
    load_camera_profile, orient_intrinsics,
)
from eyetrack_sdk.camera_settings import CameraSettings
from eyetrack_sdk.capture import CameraInfo


class NativeBindingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.library = os.environ["EYETRACK_LIBRARY"]
        cls.sdk = Sdk(cls.library)

    def test_real_library_and_honest_capabilities(self):
        self.assertEqual(self.sdk.version, "0.1.0-dev")
        self.assertEqual(self.sdk.abi_version, 1)
        self.assertTrue(self.sdk.features & Feature.IMAGE_ORIENTATION)
        self.assertTrue(self.sdk.features & Feature.SAMPLE_CONTRACTS)
        self.assertFalse(self.sdk.features & Feature.GAZE_ESTIMATION)

    def test_status_names_match_the_native_library(self):
        message = self.sdk._native.et_status_message
        self.assertEqual(message(Status.DEVICE_BUSY), b"Camera is busy")
        for status in Status:
            with self.subTest(status=status.name):
                self.assertNotEqual(message(status), b"Unknown status")
        self.assertEqual(message(max(Status) + 1), b"Unknown status")

    def test_missing_library_is_not_simulated(self):
        with self.assertRaises(FileNotFoundError):
            Sdk(Path(self.library).parent / "missing-sdk-library")

    def test_abi_is_checked_before_version_specific_exports(self):
        class Function:
            def __init__(self, callback):
                self.callback = callback

            def __call__(self, *arguments):
                return self.callback(*arguments)

        class WrongAbiLibrary:
            def __init__(self):
                self.et_status_message = Function(lambda _: b"Success")
                self.et_get_abi_info = Function(self.abi_info)

            @staticmethod
            def abi_info(pointer):
                pointer._obj.abi_version = 999
                return 0

            def __getattr__(self, name):
                raise AssertionError(f"Resolved {name} before rejecting incompatible ABI")

        with patch("ctypes.CDLL", return_value=WrongAbiLibrary()):
            with self.assertRaisesRegex(RuntimeError, "ABI"):
                Sdk(self.library)

    def test_all_orientations_against_known_rasters(self):
        source = bytes([1, 2, 3, 4, 5, 6])
        expected = [
            [1, 2, 3, 4, 5, 6], [4, 1, 5, 2, 6, 3],
            [6, 5, 4, 3, 2, 1], [3, 6, 2, 5, 1, 4],
            [3, 2, 1, 6, 5, 4], [4, 5, 6, 1, 2, 3],
        ]
        for orientation in Orientation:
            with self.subTest(orientation=orientation):
                result = self.sdk.orient_image(source, 3, 2, PixelFormat.GRAY8, orientation)
                self.assertEqual(result.data, bytes(expected[orientation]))
                self.assertEqual((result.width, result.height),
                                 (2, 3) if orientation in (1, 3) else (3, 2))
                self.assertEqual(result.orientation, orientation)
                self.assertEqual((result.source_width, result.source_height), (3, 2))
        self.assertEqual(source, bytes([1, 2, 3, 4, 5, 6]))

    def test_rgb_pixels_not_individual_channel_reversal(self):
        result = self.sdk.orient_image(
            bytes([1, 2, 3, 10, 20, 30]), 2, 1, PixelFormat.RGB24, Orientation.ROTATE_180
        )
        self.assertEqual(result.data, bytes([10, 20, 30, 1, 2, 3]))

    def test_stride_without_final_padding(self):
        result = self.sdk.orient_image(
            bytes([1, 2, 3, 99, 99, 4, 5, 6]), 3, 2,
            PixelFormat.GRAY8, Orientation.ROTATE_180, row_stride=5
        )
        self.assertEqual(result.data, bytes([6, 5, 4, 3, 2, 1]))
        self.assertEqual(result.row_stride, 3)

    def test_mutable_raw_input_preserved(self):
        source = bytearray([1, 2, 3, 4])
        self.sdk.orient_image(source, 2, 2, PixelFormat.GRAY8, Orientation.ROTATE_180)
        self.assertEqual(source, bytearray([1, 2, 3, 4]))

    def test_point_conventions_and_inverse(self):
        self.assertEqual(self.sdk.map_point(640, 480, Orientation.ROTATE_180, 0, 0), (639, 479))
        mapped = self.sdk.map_point(640, 480, Orientation.ROTATE_90_CW, 1.25, 2.5)
        self.assertEqual(mapped, (476.5, 1.25))
        self.assertEqual(self.sdk.map_point(
            640, 480, Orientation.ROTATE_90_CW, *mapped, inverse=True
        ), (1.25, 2.5))

    def test_off_image_points_are_not_clamped(self):
        self.assertEqual(self.sdk.map_point(3, 2, Orientation.ROTATE_180, -2, 4), (4, -3))

    def test_invalid_values_do_not_wrap(self):
        for width in (0, -1, 0x100000000, True):
            with self.subTest(width=width), self.assertRaises(ValueError):
                self.sdk.dimensions(width, 2, Orientation.IDENTITY)
        with self.assertRaises(SdkError):
            self.sdk.map_point(3, 2, Orientation.IDENTITY, math.nan, 0)
        with self.assertRaises(ValueError):
            self.sdk.orient_image(b"\0", 0xFFFFFFFF, 2, PixelFormat.GRAY8, Orientation.IDENTITY)

    def test_noncontiguous_buffer_rejected(self):
        with self.assertRaises(ValueError):
            self.sdk.orient_image(
                memoryview(b"abcdef")[::2], 3, 1, PixelFormat.GRAY8, Orientation.IDENTITY
            )

    def test_parallel_stateless_calls(self):
        def transform(_):
            return self.sdk.orient_image(
                b"\x01\x02\x03\x04", 2, 2, PixelFormat.GRAY8, Orientation.ROTATE_180
            ).data
        with ThreadPoolExecutor(max_workers=4) as executor:
            self.assertEqual(list(executor.map(transform, range(100))),
                             [b"\x04\x03\x02\x01"] * 100)

    def test_diagnostic_cli_does_not_open_cameras(self):
        result = subprocess.run(
            [sys.executable, "-m", "eyetrack_sdk", "--library", self.library],
            capture_output=True, text=True, check=True, timeout=15
        )
        document = json.loads(result.stdout)
        self.assertFalse(document["cameras_opened"])
        self.assertEqual(document["detector_version"], 9)
        self.assertFalse(document["features"]["gaze_estimation"])


class CameraProfileTests(unittest.TestCase):
    def document(self):
        return {"schema_version": 1, "cameras": [
            {"role": "right_eye", "device_instance_id": "right-device", "orientation": "identity"},
            {"role": "left_eye", "device_instance_id": "left-device", "orientation": "rotate_180"},
            {"role": "world", "device_instance_id": "world-device", "orientation": "rotate_180"},
        ]}

    def load(self, document):
        with tempfile.TemporaryDirectory(prefix="eyetrack-profile-test-") as folder:
            path = Path(folder) / "cameras.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            return load_camera_profile(path)

    def test_confirmed_role_orientations(self):
        configs = self.load(self.document())
        self.assertEqual({item.role: item.orientation for item in configs}, {
            "right_eye": Orientation.IDENTITY,
            "left_eye": Orientation.ROTATE_180,
            "world": Orientation.ROTATE_180,
        })

    def test_duplicate_roles_rejected(self):
        document = self.document()
        document["cameras"][1]["role"] = "right_eye"
        with self.assertRaises(ValueError):
            self.load(document)

    def test_duplicate_device_identity_rejected(self):
        document = self.document()
        document["cameras"][1]["device_instance_id"] = "RIGHT-DEVICE"
        with self.assertRaises(ValueError):
            self.load(document)

    def test_profile_rejects_identities_that_cannot_be_opened(self):
        for identity in ("camera\0suffix", "é" * 512, "\ud800"):
            document = self.document()
            document["cameras"][0]["device_instance_id"] = identity
            with self.assertRaises(ValueError):
                self.load(document)

    def test_intrinsics_outside_native_double_range_are_bad_configuration(self):
        document = self.document()
        document.update(schema_version=3, platform="windows")
        document["cameras"][0]["intrinsics"] = dict(focal_x=10**400, focal_y=1, center_x=0, center_y=0)
        with self.assertRaises(ValueError):
            self.load(document)

    def test_macos_device_id_comparison_is_case_sensitive(self):
        document = self.document()
        document.update(schema_version=2, platform="macos")
        document["cameras"][0]["device_instance_id"] = "Camera-ID"
        document["cameras"][1]["device_instance_id"] = "camera-id"
        configs = self.load(document)
        self.assertEqual(len(configs), 3)
        self.assertTrue(all(config.platform == "macos" for config in configs))

    def test_windows_device_id_comparison_remains_case_insensitive(self):
        document = self.document()
        document.update(schema_version=2, platform="windows")
        document["cameras"][1]["device_instance_id"] = "RIGHT-DEVICE"
        with self.assertRaises(ValueError):
            self.load(document)

    def test_unsupported_version_and_fields_rejected(self):
        for version in (0, 2, True, "1"):
            document = self.document()
            document["schema_version"] = version
            with self.subTest(version=version), self.assertRaises(ValueError):
                self.load(document)
        document = self.document()
        document["unexpected"] = True
        with self.assertRaises(ValueError):
            self.load(document)

    def test_schema3_eye_only_profile_and_intrinsics(self):
        document = self.document()
        document.update(schema_version=3, platform="windows")
        document["cameras"] = document["cameras"][:2]
        document["cameras"][0]["intrinsics"] = {
            "focal_x": 580.0, "focal_y": 581.0, "center_x": 321.5, "center_y": 239.5,
        }
        configs = self.load(document)
        self.assertEqual([config.role for config in configs], ["right_eye", "left_eye"])
        self.assertEqual(configs[0].intrinsics, CameraIntrinsics(580.0, 581.0, 321.5, 239.5))
        self.assertIsNone(configs[1].intrinsics)

    def test_schema3_intrinsic_fields_rejected(self):
        for intrinsics in (
            {"focal_x": 580.0, "focal_y": 581.0, "center_x": 320.0},
            {"focal_x": 580.0, "focal_y": 581.0, "center_x": 320.0,
             "center_y": 240.0, "distortion": []},
            {"focal_x": 0.0, "focal_y": 581.0, "center_x": 320.0, "center_y": 240.0},
            {"focal_x": 580.0, "focal_y": 581.0, "center_x": math.nan, "center_y": 240.0},
        ):
            document = self.document()
            document.update(schema_version=3, platform="windows")
            document["cameras"] = document["cameras"][:2]
            document["cameras"][0]["intrinsics"] = intrinsics
            with self.subTest(intrinsics=intrinsics), self.assertRaises(ValueError):
                self.load(document)

    def test_schema3_still_requires_both_eye_roles(self):
        document = self.document()
        document.update(schema_version=3, platform="windows")
        document["cameras"] = document["cameras"][1:]
        with self.assertRaises(ValueError):
            self.load(document)

    def test_intrinsics_follow_presentation_orientation(self):
        intrinsics = CameraIntrinsics(500.0, 510.0, 320.0, 240.0)
        self.assertEqual(
            orient_intrinsics(intrinsics, 640, 480, Orientation.ROTATE_180),
            CameraIntrinsics(500.0, 510.0, 319.0, 239.0))
        self.assertEqual(
            orient_intrinsics(intrinsics, 640, 480, Orientation.ROTATE_90_CW),
            CameraIntrinsics(510.0, 500.0, 239.0, 320.0))

    def test_bad_role_transform_and_identity_rejected(self):
        for field, value in (
            ("role", "webcam"), ("role", []), ("orientation", "automatic"),
            ("orientation", 180), ("device_instance_id", ""), ("device_instance_id", " padded "),
        ):
            document = self.document()
            document["cameras"][0][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                self.load(document)

    def test_duplicate_json_keys_and_oversized_input_rejected(self):
        with tempfile.TemporaryDirectory(prefix="eyetrack-profile-test-") as folder:
            path = Path(folder) / "cameras.json"
            for payload in ('{"schema_version":1,"schema_version":1,"cameras":[]}', " " * 65537):
                path.write_text(payload, encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_camera_profile(path)


class CameraAssignmentTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix="eyetrack-assignment-test-")
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "cameras.json"
        self.right = r"USB\VID_0C45&PID_6366&MI_00\port-a"
        self.left = r"USB\VID_0C45&PID_6366&MI_00\port-b"
        self.world = r"USB\VID_32E4&PID_9230&MI_00\scene"
        document = {"schema_version": 3, "platform": "windows", "cameras": [
            {"role": "right_eye", "device_instance_id": self.right, "orientation": "identity",
             "intrinsics": {"focal_x": 500, "focal_y": 501, "center_x": 320, "center_y": 240}},
            {"role": "left_eye", "device_instance_id": self.left, "orientation": "rotate_180"},
            {"role": "world", "device_instance_id": self.world, "orientation": "rotate_180"},
        ]}
        self.path.write_text(json.dumps(document), encoding="utf-8")
        self.available = [CameraInfo(self.right, "USB Camera", 1),
                          CameraInfo(self.left, "USB Camera", 1),
                          CameraInfo(self.world, "HD USB Camera", 1)]
        self.arrivals = {self.right: "100", self.left: "200"}
        self.settings = self.make_settings()

    def make_settings(self):
        return CameraSettings(self.path, lambda: tuple(self.available),
                              read_connection=lambda config: self.arrivals.get(config.device_instance_id))

    def confirm(self):
        profile, connections, _ = self.settings.begin_session()
        self.settings.confirm(profile, connections)

    def test_confirmation_survives_restart_but_not_replug_at_identical_ids(self):
        self.confirm()
        self.assertTrue(self.make_settings().begin_session()[2])
        self.arrivals[self.left] = "201"  # Same interface ID, different USB arrival.
        self.assertFalse(self.make_settings().begin_session()[2])
        self.assertEqual(load_camera_profile(self.path)[0].device_instance_id, self.right)

    def test_identical_names_and_enumeration_order_never_reassign_eyes(self):
        self.confirm()
        self.available.reverse()
        profile, _, confirmed = self.settings.begin_session()
        self.assertTrue(confirmed)
        self.assertEqual([c.device_instance_id for c in profile[:2]], [self.right, self.left])
        replacement = r"USB\VID_0C45&PID_6366&MI_00\new-port"
        self.available = [c for c in self.available if c.device_id != self.left]
        self.available.append(CameraInfo(replacement, "USB Camera", 1))
        self.arrivals.pop(self.left)
        profile, _, confirmed = self.settings.begin_session()
        self.assertFalse(confirmed)
        self.assertEqual(profile[1].device_instance_id, self.left)
        choice = self.settings.choices()["left_eye"]
        self.assertFalse(next(o for o in choice["options"] if o["value"] == choice["selected"])["connected"])

    def test_unknown_connection_identity_is_never_silently_trusted_after_restart(self):
        self.arrivals[self.right] = None
        self.confirm()
        self.assertFalse(self.make_settings().begin_session()[2])

    def test_deferred_discovery_still_reads_fresh_arrivals_and_confirmation(self):
        self.confirm()
        self.settings.enumerate_cameras = lambda: self.fail("enumeration belongs to the worker")
        profile, connections, confirmed = self.settings.begin_session(refresh=False)
        self.assertTrue(confirmed)
        self.assertEqual(profile, self.settings.profile)
        self.arrivals[self.right] = "101"
        self.assertFalse(self.settings.begin_session(refresh=False)[2])
        with self.assertRaises(ValueError):
            self.settings.confirm(profile, connections)
        self.arrivals[self.right] = "100"
        self.settings.state_path.unlink()
        self.assertFalse(self.settings.begin_session(refresh=False)[2])

    def test_unusable_camera_preferences_only_cost_the_mode_and_the_confirmation(self):
        self.confirm()
        self.settings.set_mode("fast")
        for contents in ("{broken", "[]", "[" * 20_000, '{"version": 2, "eye_mode": "fast"}', " " * 65537):
            self.settings.state_path.write_text(contents, encoding="utf-8")
            with self.subTest(contents=contents[:20]):
                reopened = self.make_settings()
                self.assertEqual(reopened.eye_mode, "detail")
                self.assertFalse(reopened.begin_session()[2])

    def test_swap_persists_sources_keeps_mounted_rotations_and_moves_sensor_intrinsics(self):
        self.confirm()
        self.settings.swap_eyes()
        right, left, world = load_camera_profile(self.path)
        self.assertEqual((right.device_instance_id, left.device_instance_id), (self.left, self.right))
        self.assertEqual((right.orientation, left.orientation), (Orientation.IDENTITY, Orientation.ROTATE_180))
        self.assertIsNone(right.intrinsics)
        self.assertEqual(left.intrinsics.focal_x, 500)
        self.assertEqual(world.device_instance_id, self.world)
        self.assertFalse(self.make_settings().begin_session()[2])

    def test_missing_optional_world_does_not_block_swapping_eyes(self):
        self.available = self.available[:2]
        self.settings.begin_session()
        self.settings.swap_eyes()
        self.assertEqual(load_camera_profile(self.path)[0].device_instance_id, self.left)

    def test_rejects_duplicate_and_unrelated_sources_without_changing_profile(self):
        self.available.append(CameraInfo(r"USB\VID_3564&PID_FEF9&MI_00\other", "USB Camera", 1))
        self.settings.begin_session()
        choices = self.settings.choices()
        self.assertEqual(len(choices["right_eye"]["options"]), 2)
        bindings = {role: choice["selected"] for role, choice in choices.items()}
        before = self.path.read_bytes()
        for change in ({**bindings, "right_eye": bindings["left_eye"]},
                       {**bindings, "right_eye": "unknown-camera"}):
            with self.subTest(bindings=change), self.assertRaises(ValueError):
                self.settings.assign(change)
            self.assertEqual(self.path.read_bytes(), before)

    def test_confirmation_rejects_connections_that_changed_while_previews_were_open(self):
        profile, connections, _ = self.settings.begin_session()
        self.arrivals[self.right] = "101"
        with self.assertRaisesRegex(ValueError, "connections changed"):
            self.settings.confirm(profile, connections)
        self.assertFalse(self.make_settings().begin_session()[2])

    def test_mode_persists_without_requiring_identity_check_for_unchanged_connections(self):
        self.confirm()
        self.settings.set_mode("fast")
        reopened = self.make_settings()
        self.assertEqual(reopened.eye_mode, "fast")
        self.assertTrue(reopened.begin_session()[2])
        with self.assertRaises(ValueError):
            self.settings.set_mode("invented-fps")
        self.assertEqual(self.make_settings().eye_mode, "fast")

    def test_failed_confirmation_write_never_changes_camera_bindings(self):
        self.confirm()
        before = self.path.read_bytes()
        with patch("eyetrack_sdk.camera_settings.os.replace", side_effect=OSError("read-only")):
            with self.assertRaises(OSError):
                self.settings.swap_eyes()
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(list(self.path.parent.glob("*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
