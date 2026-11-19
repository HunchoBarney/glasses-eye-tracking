import unittest
from types import SimpleNamespace

from eyetrack_sdk import Orientation, PixelFormat
from eyetrack_sdk.performance import PreviewSchedule, RateMeter, preview_ppm, preview_ppm_raw
from eyetrack_sdk.runtime import EYE_MODES, eye_region_size


class PreviewPerformanceTests(unittest.TestCase):
    def test_cropped_high_rate_mode_keeps_a_pixel_sized_eye_region(self):
        self.assertEqual(EYE_MODES["detail"], (640, 480, 30))
        self.assertEqual(EYE_MODES["fast"], (320, 240, 120))
        self.assertEqual(eye_region_size(640, 480), (240, 180))
        self.assertEqual(eye_region_size(320, 240), (240, 180))

    def test_preview_is_not_capped_at_six_frames_per_second(self):
        schedule = PreviewSchedule(60)
        count = sum(schedule.due(index * 0.008) for index in range(250))
        self.assertGreaterEqual(count, 119)
        self.assertLessEqual(count, 121)

    def test_missed_deadlines_do_not_cause_catchup_render_bursts(self):
        schedule = PreviewSchedule(30)
        self.assertTrue(schedule.due(0))
        self.assertFalse(schedule.due(0.001))
        self.assertTrue(schedule.due(0.5))
        self.assertFalse(schedule.due(0.501))

    def test_rate_meter_expires_old_frames(self):
        meter = RateMeter()
        for timestamp in (0, 0.01, 0.02):
            meter.mark(timestamp)
        self.assertAlmostEqual(meter.rate(0.02), 100)
        self.assertEqual(meter.rate(3), 0)

    def test_subsampled_ppm_respects_stride_and_channel_order(self):
        width, height, stride = 7, 5, 23
        data = bytearray([250] * (stride * height))
        for y in range(height):
            for x in range(width):
                data[y * stride + x * 3:y * stride + x * 3 + 3] = bytes((x, y, 10 + x))
        image = SimpleNamespace(data=data, width=width, height=height,
                                row_stride=stride, pixel_format=PixelFormat.BGR24)
        ppm, factor = preview_ppm(image, factor=3)
        expected = b"P6\n3 2\n255\n" + b"".join(bytes((10 + x, y, x)) for y in (0, 3) for x in (0, 3, 6))
        self.assertEqual(ppm, expected)
        self.assertEqual(factor, 3)

    def test_raw_preview_orients_and_subsamples_without_copying_full_image(self):
        width, height, stride = 3, 2, 11
        data = bytearray([250] * (stride * height))
        for y in range(height):
            for x in range(width):
                data[y * stride + x * 3:y * stride + x * 3 + 3] = bytes((x, y, 20 + x))
        ppm, factor, oriented_width, oriented_height = preview_ppm_raw(
            data, width, height, stride, PixelFormat.BGR24, Orientation.ROTATE_180,
            factor=2)
        expected = b"P6\n2 1\n255\n" + bytes((22, 1, 2)) + bytes((20, 1, 0))
        self.assertEqual(ppm, expected)
        self.assertEqual((factor, oriented_width, oriented_height), (2, 3, 2))

    def test_preview_configuration_is_strict(self):
        for fps in (0, -1, float("nan"), float("inf"), 1000):
            with self.assertRaises(ValueError):
                PreviewSchedule(fps)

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
                            expected = (f"P6\n{len(sampled[0])} {len(sampled)}\n255\n".encode() +
                                        b"".join(pixel for row in sampled for pixel in row))
                            ppm, returned_factor, ow, oh = preview_ppm_raw(
                                data, width, height, stride, PixelFormat.BGR24, orientation, factor=factor)
                            self.assertEqual(ppm, expected)
                            self.assertEqual(returned_factor, factor)
                            self.assertEqual((ow, oh), (len(expected_rows[0]), len(expected_rows)))
                            self.assertEqual(bytes(data), before)
                            if orientation == Orientation.IDENTITY:
                                image = SimpleNamespace(data=data, width=width, height=height,
                                                        row_stride=stride, pixel_format=PixelFormat.BGR24)
                                self.assertEqual(preview_ppm(image, factor=factor), (expected, factor))

    def test_raw_preview_rejects_invalid_stride_short_buffers_formats_and_factors(self):
        for orientation in Orientation:
            for factor in (0, -1, 17, True, 1.5):
                with self.subTest(orientation=orientation, factor=factor), self.assertRaises(ValueError):
                    preview_ppm_raw(b"\0" * 18, 3, 2, 9, PixelFormat.BGR24, orientation, factor=factor)
            for data, stride, pixel_format in (
                (b"\0" * 17, 9, PixelFormat.BGR24),
                (b"\0" * 18, 8, PixelFormat.BGR24),
                (b"\0" * 18, 9, PixelFormat.RGB24),
            ):
                with self.subTest(orientation=orientation, stride=stride), self.assertRaises(ValueError):
                    preview_ppm_raw(data, 3, 2, stride, pixel_format, orientation, factor=2)


if __name__ == "__main__":
    unittest.main()
