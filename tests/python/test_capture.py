import ctypes as ct
import os
import unittest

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
