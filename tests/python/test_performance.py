import unittest

from eyetrack_sdk import Orientation, PixelFormat
from eyetrack_sdk.performance import RateMeter, preview_rgb
from eyetrack_sdk.runtime import EYE_MODES, eye_region_size


class PreviewPerformanceTests(unittest.TestCase):
    def test_cropped_high_rate_mode_keeps_a_pixel_sized_eye_region(self):
        self.assertEqual(EYE_MODES["detail"], (640, 480, 30))
        self.assertEqual(EYE_MODES["fast"], (320, 240, 120))
        self.assertEqual(eye_region_size(640, 480), (240, 180))
        self.assertEqual(eye_region_size(320, 240), (240, 180))

    def test_rate_meter_expires_old_frames(self):
        meter = RateMeter()
        for timestamp in (0, 0.01, 0.02):
            meter.mark(timestamp)
        self.assertAlmostEqual(meter.rate(0.02), 100)
        self.assertEqual(meter.rate(3), 0)

    def test_raw_preview_orients_and_subsamples_without_copying_full_image(self):
        width, height, stride = 3, 2, 11
        data = bytearray([250] * (stride * height))
        for y in range(height):
            for x in range(width):
                data[y * stride + x * 3:y * stride + x * 3 + 3] = bytes((x, y, 20 + x))
        rgb, oriented_width, oriented_height = preview_rgb(
            data, width, height, stride, PixelFormat.BGR24, Orientation.ROTATE_180,
            factor=2)
        self.assertEqual(rgb, bytes((22, 1, 2)) + bytes((20, 1, 0)))
        self.assertEqual((oriented_width, oriented_height), (3, 2))

    def test_optimized_rows_match_all_orientations_strides_and_odd_subsampling(self):
        # Build the reference as a matrix, not with the production index/slice formulas.
        for width, height in ((1, 1), (1, 5), (7, 1), (7, 5), (6, 4)):
            for padding in (0, 5):
                stride = width * 3 + padding
                data = bytearray([251] * ((height - 1) * stride + width * 3))
                rows = [[bytes((30 + x + y, 10 + y, x)) for x in range(width)]
                        for y in range(height)]
                for y in range(height):
                    for x in range(width):
                        start = y * stride + x * 3
                        data[start:start + 3] = rows[y][x][::-1]
                before = bytes(data)
                oriented = {
                    Orientation.IDENTITY: rows,
                    Orientation.ROTATE_180: [list(reversed(row)) for row in reversed(rows)],
                    Orientation.MIRROR_HORIZONTAL: [list(reversed(row)) for row in rows],
                    Orientation.MIRROR_VERTICAL: list(reversed(rows)),
                    Orientation.ROTATE_90_CW: [list(row) for row in zip(*reversed(rows))],
                    Orientation.ROTATE_270_CW: [list(row) for row in reversed(list(zip(*rows)))],
                }
                for orientation, expected_rows in oriented.items():
                    for factor in (1, 2, 3, 16):
                        with self.subTest(size=(width, height), padding=padding,
                                          orientation=orientation, factor=factor):
                            sampled = [row[::factor] for row in expected_rows[::factor]]
                            rgb, ow, oh = preview_rgb(
                                data, width, height, stride, PixelFormat.BGR24, orientation, factor=factor)
                            self.assertEqual(rgb, b"".join(pixel for row in sampled for pixel in row))
                            self.assertEqual((ow, oh), (len(expected_rows[0]), len(expected_rows)))
                            self.assertEqual(bytes(data), before)

    def test_raw_preview_rejects_invalid_stride_short_buffers_formats_and_factors(self):
        for orientation in Orientation:
            for factor in (0, -1, 17, True, 1.5):
                with self.subTest(orientation=orientation, factor=factor), self.assertRaises(ValueError):
                    preview_rgb(b"\0" * 18, 3, 2, 9, PixelFormat.BGR24, orientation, factor=factor)
            for data, stride, pixel_format in (
                (b"\0" * 17, 9, PixelFormat.BGR24),
                (b"\0" * 18, 8, PixelFormat.BGR24),
                (b"\0" * 18, 9, PixelFormat.RGB24),
            ):
                with self.subTest(orientation=orientation, stride=stride), self.assertRaises(ValueError):
                    preview_rgb(data, 3, 2, stride, pixel_format, orientation, factor=2)


if __name__ == "__main__":
    unittest.main()
