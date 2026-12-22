import ctypes as ct
import os
import unittest
from unittest.mock import patch

from eyetrack_sdk import Sdk, SdkError
from eyetrack_sdk.capture import CaptureApi, CameraCapture, _Config, _Info
from eyetrack_sdk.samples import CameraRole, ClockDomain, SampleApi


class CaptureContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sdk = Sdk(os.environ["EYETRACK_LIBRARY"])
        cls.api = CaptureApi(cls.sdk)

    def test_host_clock_is_identified_monotonic_and_shared(self):
        first, second = self.api.now(), self.api.now()
        self.assertTrue(first.valid)
        self.assertEqual(first.domain, ClockDomain.HOST_MONOTONIC)
        self.assertNotEqual(first.clock_id, 0)
        self.assertEqual(first.clock_id, second.clock_id)
        self.assertGreaterEqual(second.value_ns, first.value_ns)
        SampleApi(self.sdk).validate_timestamp(first)

    def test_invalid_config_is_rejected_without_opening_a_device(self):
        config, handle = _Config(), ct.c_void_p()
        config.struct_size = ct.sizeof(config)
        self.assertEqual(self.sdk._native.et_capture_open(ct.byref(config), ct.byref(handle)), 1)
        self.assertIsNone(handle.value)

    def test_capture_validates_the_timestamp_and_frame_contract_before_use(self):
        sdk = Sdk(os.environ["EYETRACK_LIBRARY"])
        with patch.object(sdk._native, "et_get_sample_abi_info", return_value=0):
            with self.assertRaisesRegex(RuntimeError, "sample contract ABI"):
                CaptureApi(sdk)

    def test_read_reports_native_failure_code_without_delivering_old_data(self):
        def open_fixture(config, handle):
            handle._obj.value = 123
            return 0

        def stats(handle, output):
            output._obj.last_status = 11
            output._obj.platform_code = 0xc00d3ea2
            return 0

        with patch.multiple(self.sdk._native, et_capture_open=open_fixture,
                            et_capture_get_info=lambda *args: 0, et_capture_read=lambda *args: 11,
                            et_capture_get_stats=stats, et_capture_close=lambda *args: 0):
            with CameraCapture(self.api, "fixture", CameraRole.RIGHT_EYE) as capture:
                with self.assertRaisesRegex(SdkError, "0xc00d3ea2") as caught:
                    capture.read()
                self.assertEqual(caught.exception.status, 11)

    def test_open_error_names_a_platform_code_only_when_there_is_one(self):
        for code, expected in ((0, "Camera is busy"), (0xc00d3704, "Camera is busy (platform code 0xc00d3704)")):
            with self.subTest(code=code), patch.multiple(
                    self.sdk._native, et_capture_open=lambda *args: 13,
                    et_capture_last_platform_code=lambda: code):
                with self.assertRaises(SdkError) as caught:
                    CameraCapture(self.api, "fixture", CameraRole.RIGHT_EYE)
                self.assertEqual(str(caught.exception), expected)

    def test_null_capture_and_repeated_null_close_are_safe(self):
        info, handle = _Info(), ct.c_void_p()
        info.struct_size = ct.sizeof(info)
        self.assertEqual(self.sdk._native.et_capture_get_info(None, ct.byref(info)), 1)
        self.assertEqual(self.sdk._native.et_capture_close(ct.byref(handle)), 0)
        self.assertEqual(self.sdk._native.et_capture_close(ct.byref(handle)), 0)

    def test_invalid_id_and_wrapping_fields_fail_before_open(self):
        for identity in ("", "bad\0id", "a" * 1024):
            with self.subTest(identity=identity[:8]), self.assertRaises(ValueError):
                CameraCapture(self.api, identity, CameraRole.RIGHT_EYE)
        with self.assertRaises(ValueError):
            CameraCapture(self.api, "fixture-not-opened", CameraRole.RIGHT_EYE, width=1 << 32)


if __name__ == "__main__":
    unittest.main()
