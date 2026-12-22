import contextlib
import importlib.util
import io
import json
import math
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from eyetrack_sdk import Orientation, PixelFormat, Sdk
from eyetrack_sdk.capture import CameraCapture, CapturedFrame, CaptureApi
from eyetrack_sdk.feature_log import read_feature_log
from eyetrack_sdk.samples import CameraRole, FrameMetadata, SourceKind

path = Path(__file__).resolve().parents[2] / "tools/eye_recording.py"
spec = importlib.util.spec_from_file_location("eyetrack_eye_recording", path)
tool = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = tool
spec.loader.exec_module(tool)

WIDTH, HEIGHT = 320, 240


def eye_image(center=(160, 120), radius=18):
    image = np.full((HEIGHT, WIDTH), 195, np.uint8)
    if center is not None:
        cv2.circle(image, center, radius, 35, -1)
    return image


class FakeEye:
    """Stands in for CameraCapture: emits SIMULATED frames; marks the raw corner so orientation is visible."""

    def __init__(self, api, role, fail=False):
        self.api, self.role, self.fail, self.sequence = api, role, fail, 0
        self.info = SimpleNamespace(width=WIDTH, height=HEIGHT)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def read(self, timeout_ms=0):
        if self.fail:
            raise RuntimeError("Injected capture failure")
        time.sleep(0.004)
        self.sequence += 1
        image = eye_image()
        image[5, 10] = 255
        stamp = self.api.now()
        metadata = FrameMetadata(1, self.sequence, 1, WIDTH, HEIGHT, PixelFormat.GRAY8, Orientation.IDENTITY,
                                 self.role, stamp, publish_time=stamp)
        return CapturedFrame(image.tobytes(), metadata, WIDTH, 0)


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sdk = Sdk(os.environ["EYETRACK_LIBRARY"])

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)


class OutputFolderTests(Base):
    def test_refuses_repo_drive_git_and_non_empty_folders(self):
        repo = Path(__file__).resolve().parents[2]
        for refused in (repo / "recording", repo, Path.home() / ".capy" / "drive" / "captain" / "rec",
                        self.root / ".capy" / "drive" / "x"):
            with self.subTest(path=str(refused)), self.assertRaises(ValueError):
                tool.check_output_dir(refused)
        (self.root / "checkout" / ".git").mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "repository"):
            tool.check_output_dir(self.root / "checkout" / "rec")
        busy = self.root / "busy"
        busy.mkdir()
        (busy / "file.txt").write_text("x")
        with self.assertRaisesRegex(ValueError, "not empty"):
            tool.check_output_dir(busy)
        self.assertEqual(tool.check_output_dir(self.root / "fresh"), (self.root / "fresh").resolve())
        empty = self.root / "empty"
        empty.mkdir()
        self.assertEqual(tool.check_output_dir(empty), empty.resolve())

    def test_default_location_is_under_local_app_data(self):
        self.assertIn(str(Path("EyeTrack") / "recordings"), str(tool.default_output()))

    def test_known_synced_locations_are_not_recording_destinations(self):
        for name in ("OneDrive", "OneDrive - Company", "Dropbox", ".CaPy/DRIVE", ".capy/artifacts"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                tool.check_output_dir(self.root / name / "recording")

    def test_record_refuses_a_bad_folder_before_opening_any_camera(self):
        opened = []
        eyes = {"right_eye": Orientation.IDENTITY, "left_eye": Orientation.IDENTITY}
        repo = Path(__file__).resolve().parents[2]
        with self.assertRaises(ValueError):
            tool.record(repo / "rec", sdk=self.sdk, eyes=eyes, open_capture=opened.append, seconds=1)
        with self.assertRaises(ValueError):
            tool.record(self.root, sdk=self.sdk, eyes={"right_eye": Orientation.IDENTITY},
                        open_capture=opened.append, seconds=1)
        self.assertEqual(opened, [])


class RecordTests(Base):
    def test_open_failure_and_empty_streams_never_claim_success(self):
        def fail(role):
            raise RuntimeError("fixture open failure")

        idle = contextlib.nullcontext(SimpleNamespace(
            info=SimpleNamespace(width=WIDTH, height=HEIGHT), read=lambda timeout_ms: time.sleep(timeout_ms / 1000)))
        for opener, reason in ((fail, "open failure"), (lambda role: idle, "no frames")):
            out = self.root / "rec"
            with self.assertRaisesRegex(RuntimeError, reason):
                tool.record(out, sdk=self.sdk, eyes=dict.fromkeys(tool.EYE_ROLES, Orientation.IDENTITY),
                            open_capture=opener, seconds=0.05, source_kind=SourceKind.SIMULATED)
            self.assertFalse(tool.load_manifest(out)["complete"])
            tool.delete_recording(out)

    def record(self, out, *, every=3, seconds=0.6, fail_role=None, opened=None):
        api = CaptureApi(self.sdk)
        roles = {"right_eye": CameraRole.RIGHT_EYE, "left_eye": CameraRole.LEFT_EYE}

        def opener(role):
            if opened is not None:
                opened.append(role)
            return FakeEye(api, roles[role], fail=role == fail_role)

        return tool.record(out, sdk=self.sdk, eyes={"right_eye": Orientation.IDENTITY,
                                                    "left_eye": Orientation.ROTATE_180},
                           open_capture=opener, seconds=seconds, every=every, detector="v9",
                           source_kind=SourceKind.SIMULATED)

    def test_writes_every_nth_png_in_presentation_orientation_manifest_and_feature_log(self):
        out, opened = self.root / "rec", []
        manifest = self.record(out, opened=opened)
        self.assertEqual(sorted(opened), ["left_eye", "right_eye"])
        self.assertTrue(manifest["complete"])
        self.assertEqual(tool.load_manifest(out)["kind"], tool.KIND)
        log = read_feature_log(out / tool.FEATURES)
        for role in ("right_eye", "left_eye"):
            frames = [item for item in manifest["frames"] if item["role"] == role]
            seen = sum(1 for row in log.rows if row["role"] == role)
            self.assertEqual(seen, manifest["stats"][role]["frames"])
            self.assertGreater(seen, 10)
            self.assertEqual(len(frames), math.ceil(seen / 3))
            self.assertEqual([item["sequence"] for item in frames], list(range(1, seen + 1, 3)))
            self.assertEqual(manifest["eyes"][role]["width"], WIDTH)
        self.assertEqual(log.header["detector"], "v9")
        right = next(item for item in manifest["frames"] if item["role"] == "right_eye")
        left = next(item for item in manifest["frames"] if item["role"] == "left_eye")
        right_image = cv2.imdecode(np.fromfile(str(out / right["file"]), np.uint8), cv2.IMREAD_UNCHANGED)
        left_image = cv2.imdecode(np.fromfile(str(out / left["file"]), np.uint8), cv2.IMREAD_UNCHANGED)
        self.assertEqual(right_image.shape, (HEIGHT, WIDTH))
        self.assertEqual(right_image[5, 10], 255)
        self.assertEqual(left_image[HEIGHT - 1 - 5, WIDTH - 1 - 10], 255)
        self.assertEqual(manifest["eyes"]["left_eye"]["orientation"], "ROTATE_180")
        self.assertTrue(all(item["file"].startswith("frames/") for item in manifest["frames"]))
        self.assertEqual({item.suffix for item in (out / "frames").iterdir()}, {".png"})
        self.assertEqual(sorted(item.name for item in out.iterdir()), [tool.FEATURES, "frames", tool.MANIFEST])

    def test_capture_failure_still_closes_files_and_marks_the_manifest_incomplete(self):
        out = self.root / "rec"
        with self.assertRaisesRegex(RuntimeError, "Injected capture failure"):
            self.record(out, fail_role="left_eye")
        manifest = tool.load_manifest(out)
        self.assertFalse(manifest["complete"])
        read_feature_log(out / tool.FEATURES)
        tool.delete_recording(out)
        self.assertFalse(out.exists())

    def test_images_can_be_deleted_when_the_final_manifest_was_never_written(self):
        out = self.root / "rec"
        with patch.object(tool, "_write_json", side_effect=OSError("No space left on device")), \
                self.assertRaisesRegex(OSError, "No space left"):
            self.record(out)
        self.assertEqual(tool.load_manifest(out)["frames"], [])
        self.assertTrue(list((out / "frames").iterdir()))
        tool.delete_recording(out)
        self.assertFalse(out.exists())

    def test_a_half_written_image_is_removed_and_never_listed(self):
        out = self.root / "rec"
        with patch.object(tool.cv2, "imencode", return_value=(True, "not image bytes")), \
                self.assertRaises(RuntimeError):
            self.record(out)
        self.assertEqual(tool.load_manifest(out)["frames"], [])
        self.assertEqual(list((out / "frames").iterdir()), [])
        tool.delete_recording(out)
        self.assertFalse(out.exists())

    def test_record_into_a_non_empty_folder_is_refused(self):
        (self.root / "x.txt").write_text("x")
        with self.assertRaisesRegex(ValueError, "not empty"):
            self.record(self.root)


class LabelTests(Base):
    def test_fit_recovers_a_rotated_ellipse_from_boundary_clicks(self):
        truth = {"cx": 100.0, "cy": 60.0, "semi_major": 22.0, "semi_minor": 13.0, "angle_degrees": 30.0}
        points = tool.ellipse_outline(truth, 9)
        fit = tool.fit_ellipse(points)
        for key, value in truth.items():
            self.assertAlmostEqual(fit[key], value, delta=0.3, msg=key)
        swapped = tool.fit_ellipse(tool.ellipse_outline({**truth, "angle_degrees": 120.0}, 7))
        self.assertAlmostEqual(swapped["semi_major"], 22.0, delta=0.3)
        self.assertAlmostEqual(swapped["angle_degrees"], 120.0, delta=1.0)

    def test_fit_rejects_too_few_or_degenerate_points(self):
        with self.assertRaisesRegex(ValueError, "at least 5"):
            tool.fit_ellipse([(1, 1), (2, 2), (3, 5), (8, 3)])
        with self.assertRaises(ValueError):
            tool.fit_ellipse([(float(x), 5.0) for x in range(10, 16)])

    def test_labels_are_saved_resumable_and_versioned(self):
        store = tool.LabelStore(self.root)
        points = tool.ellipse_outline({"cx": 50.0, "cy": 40.0, "semi_major": 12.0, "semi_minor": 9.0,
                                       "angle_degrees": 10.0}, 8)
        store.set_ellipse("frames/a.png", points)
        store.set_none("frames/b.png")
        store.set_skipped("frames/c.png")
        again = tool.LabelStore(self.root)
        self.assertEqual({key: value["status"] for key, value in again.labels.items()},
                         {"frames/a.png": "ellipse", "frames/b.png": "none", "frames/c.png": "skipped"})
        self.assertAlmostEqual(again.labels["frames/a.png"]["ellipse"]["cx"], 50.0, delta=0.3)
        self.assertEqual(len(again.labels["frames/a.png"]["points"]), 8)
        (self.root / tool.LABELS).write_text(json.dumps({"version": 9, "labels": {}}))
        with self.assertRaises(ValueError):
            tool.LabelStore(self.root)
        self.assertEqual([item.name for item in self.root.iterdir()], [tool.LABELS])

    def test_an_interrupted_save_blocks_neither_later_labels_nor_deletion(self):
        out = self.root / "rec"
        self.record_two_frames(out)
        (out / f"{tool.LABELS}.tmp").write_text('{"version": 1, "lab')
        tool.LabelStore(out).set_none("frames/right_eye_00000000.png")
        self.assertEqual(len(tool.LabelStore(out).labels), 1)
        (out / f"{tool.LABELS}.tmp").write_text('{"version": 1, "lab')
        tool.delete_recording(out)
        self.assertFalse(out.exists())

    def test_keyboard_flow_in_the_tk_app(self):
        out = self.root / "rec"
        self.record_two_frames(out)
        try:
            app = tool.LabelApp(out, zoom=1)
        except Exception as error:
            if type(error).__name__ == "TclError" or isinstance(error, ImportError):
                self.skipTest(f"Tk is unavailable: {error}")
            raise
        app.root.withdraw()
        try:
            self.assertEqual(app.index, 0)
            for x, y in tool.ellipse_outline({"cx": 160.0, "cy": 120.0, "semi_major": 18.0, "semi_minor": 18.0,
                                              "angle_degrees": 0.0}, 6):
                app.click((x + 0.5), (y + 0.5))
            app.undo()
            self.assertEqual(len(app.points), 5)
            app.click(-20, 10)
            self.assertEqual(len(app.points), 5)
            app.commit()
            self.assertEqual(app.index, 1)
            self.assertEqual(app.store.labels[app.frames[0]["file"]]["status"], "ellipse")
            app.commit()
            self.assertEqual(app.index, 1)
            self.assertIn("at least 5", app.message)
            app.step(-1)
            self.assertEqual(app.index, 0)
            app.step(1)
            app.mark_none()
            self.assertEqual(app.message, "That was the last frame.")
            app.quit()
        finally:
            with contextlib.suppress(Exception):
                app.root.destroy()
        self.assertEqual(tool.LabelStore(out).labels[tool.load_manifest(out)["frames"][1]["file"]]["status"], "none")
        store = tool.LabelStore(out)
        del store.labels[tool.load_manifest(out)["frames"][1]["file"]]
        store.save()
        resumed = tool.LabelApp(out, zoom=1)
        resumed.root.withdraw()
        self.assertEqual(resumed.index, 1)
        resumed.quit()

    def record_two_frames(self, out):
        write_recording(out, [(eye_image(), "right_eye"), (eye_image(center=None), "left_eye")])


def write_recording(out, items):
    out.mkdir(parents=True)
    (out / "frames").mkdir()
    frames = []
    for index, (image, role) in enumerate(items):
        relative = f"frames/{role}_{index:08d}.png"
        ok, png = cv2.imencode(".png", image)
        (out / relative).write_bytes(png.tobytes())
        frames.append({"file": relative, "role": role, "sequence": index, "t_ns": 1000 + index,
                       "clock_id": 1, "domain": "HOST_MONOTONIC"})
    tool._write_json(out / tool.MANIFEST, {"kind": tool.KIND, "version": 1, "frames": frames, "eyes": {},
                                           "complete": True})
    return frames


class BenchAndDeleteTests(Base):
    def test_delete_refuses_unrelated_content_before_removing_anything(self):
        out = self.root / "rec"
        entries = write_recording(out, [(eye_image(), "right_eye")])
        for relative in ("notes.txt", "frames/notes.txt", "frames/left_eye_00000002.png"):
            extra = out / relative
            extra.write_text("keep me")
            with self.assertRaises(ValueError):
                tool.delete_recording(out)
            self.assertTrue((out / entries[0]["file"]).is_file())
            self.assertEqual(extra.read_text(), "keep me")
            extra.unlink()
        manifest = tool.load_manifest(out)
        manifest["complete"] = False
        manifest["frames"] = []
        tool._write_json(out / tool.MANIFEST, manifest)
        with self.assertRaises(ValueError):
            tool.delete_recording(out)
        self.assertTrue((out / entries[0]["file"]).exists())

    def test_manifest_frame_paths_must_match_the_eye_and_sequence(self):
        out = self.root / "rec"
        write_recording(out, [(eye_image(), "right_eye")])
        manifest = tool.load_manifest(out)
        manifest["frames"][0]["file"] = "../elsewhere.png"
        tool._write_json(out / tool.MANIFEST, manifest)
        with self.assertRaisesRegex(ValueError, "Invalid frame"):
            tool.load_manifest(out)

    def test_bench_scores_labelled_frames_and_counts_no_pupil_detections_as_wrong_place(self):
        out = self.root / "rec"
        frames = write_recording(out, [(eye_image(), "right_eye"), (eye_image(center=None), "right_eye"),
                                       (eye_image((100, 90), 15), "left_eye"), (eye_image(), "left_eye")])
        store = tool.LabelStore(out)
        store.set_ellipse(frames[0]["file"], tool.ellipse_outline(
            {"cx": 160.0, "cy": 120.0, "semi_major": 18.0, "semi_minor": 18.0, "angle_degrees": 0.0}, 8))
        store.set_none(frames[1]["file"])
        store.set_ellipse(frames[2]["file"], tool.ellipse_outline(
            {"cx": 140.0, "cy": 90.0, "semi_major": 15.0, "semi_minor": 15.0, "angle_degrees": 0.0}, 8))
        text, records = tool.bench(out, self.sdk)
        self.assertEqual(len(records), 6)
        self.assertEqual({record["detector"] for record in records}, {"v9", "pure"})
        self.assertIn("labelled/right_eye", text)
        self.assertIn("labelled/left_eye", text)
        self.assertIn("3 labelled frames used, 1 unlabelled or skipped", text)
        self.assertIn("median", text)
        by = {(record["detector"], record["frame"]): record for record in records}
        for name in ("v9", "pure"):
            self.assertFalse(by[(name, frames[1]["file"])]["present"])
            self.assertTrue(by[(name, frames[0]["file"])]["present"])
            self.assertEqual(by[(name, frames[0]["file"])]["radius"], by[(name, frames[0]["file"])]["radius"])
        helpers = tool._load_bench_helpers()
        for name in ("v9", "pure"):
            first = by[(name, frames[0]["file"])]
            self.assertEqual(helpers.classify(first, None if name == "v9" else 0.0), "correct", name)
            blank = by[(name, frames[1]["file"])]
            self.assertIn(helpers.classify(blank, None if name == "v9" else 0.0), ("wrong", "rejected"))
        far = by[("v9", frames[2]["file"])]
        self.assertTrue(far["error"] is None or far["error"] > 20)
        self.assertNotEqual(helpers.classify(far, None), "correct")

    def test_bench_needs_labels(self):
        out = self.root / "rec"
        write_recording(out, [(eye_image(), "right_eye")])
        with self.assertRaisesRegex(ValueError, "No labelled frames"):
            tool.bench(out, self.sdk)

    def test_delete_refuses_without_a_manifest_from_this_tool(self):
        folder = self.root / "photos"
        folder.mkdir()
        (folder / "keep.txt").write_text("precious")
        with self.assertRaises(ValueError):
            tool.delete_recording(folder)
        (folder / tool.MANIFEST).write_text(json.dumps({"kind": "something-else", "version": 1}))
        with self.assertRaises(ValueError):
            tool.delete_recording(folder)
        self.assertTrue((folder / "keep.txt").exists())
        recording = self.root / "rec"
        write_recording(recording, [(eye_image(), "right_eye")])
        tool.delete_recording(recording)
        self.assertFalse(recording.exists())

    def test_cli_delete_needs_yes_and_reports_errors(self):
        recording = self.root / "rec"
        write_recording(recording, [(eye_image(), "right_eye")])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            tool.main(["delete", str(recording)])
        self.assertTrue(recording.exists())
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(tool.main(["delete", str(recording), "--yes"]), 0)
        self.assertFalse(recording.exists())
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(tool.main(["delete", str(self.root), "--yes"]), 1)
        self.assertTrue(self.root.exists())


if __name__ == "__main__":
    unittest.main()
