"""The fault contract: every stop has a name, so no caller reads message text."""
import unittest

from eyetrack_sdk import SdkError
from eyetrack_sdk.errors import Fault, FaultCode, FaultError, fault_from


class FaultFromTests(unittest.TestCase):
    def test_native_camera_statuses_keep_their_meaning(self):
        for status, code in ((11, FaultCode.CAMERA_MISSING), (12, FaultCode.CAMERA_DENIED),
                             (13, FaultCode.CAMERA_BUSY), (14, FaultCode.CAMERA_FAILED),
                             (15, FaultCode.CAMERA_FAILED), (19, FaultCode.CAMERA_FAILED),
                             (1, FaultCode.INTERNAL), (10, FaultCode.INTERNAL), (9999, FaultCode.INTERNAL)):
            with self.subTest(status=status):
                self.assertEqual(fault_from(SdkError(status, "native text")), Fault(code, "native text"))

    def test_a_named_fault_is_passed_on_unchanged(self):
        error = FaultError(FaultCode.STREAM_STALE, "No images.")
        self.assertEqual(fault_from(error), Fault(FaultCode.STREAM_STALE, "No images."))
        self.assertEqual(str(error), "No images.")

    def test_anything_unnamed_is_an_internal_error_with_some_message(self):
        self.assertEqual(fault_from(ValueError("Camera is busy")), Fault(FaultCode.INTERNAL, "Camera is busy"))
        self.assertEqual(fault_from(ZeroDivisionError()), Fault(FaultCode.INTERNAL, "ZeroDivisionError"))

    def test_codes_are_published_as_plain_text(self):
        self.assertEqual({code.value for code in FaultCode}, {
            "camera_busy", "camera_missing", "camera_denied", "camera_failed", "camera_disconnected",
            "settings_busy", "stream_stale", "display_failed", "internal"})


if __name__ == "__main__":
    unittest.main()
