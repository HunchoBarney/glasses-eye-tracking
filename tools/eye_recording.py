"""Owner-approved labelled eye recording: record, label, bench, delete.

The folder holds camera images of the wearer's eyes. It must live outside the
repository and outside any Capy drive, stays on this PC, and must be deleted
after use. Only the two eye cameras of the profile are opened (never the world
camera or any other device); nothing is shown on screen while recording.

    python tools/eye_recording.py record --library <dll> --profile .local/cameras.windows.json --seconds 60 --every 3
    python tools/eye_recording.py label <dir>
    python tools/eye_recording.py bench <dir> --library <dll>
    python tools/eye_recording.py delete <dir> --yes
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import stat
import statistics
import sys
import threading
import time
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "bindings" / "python"))

from eyetrack_sdk import Orientation, PixelFormat, Sdk, load_camera_profile  # noqa: E402
from eyetrack_sdk.capture import CameraCapture, CaptureApi  # noqa: E402
from eyetrack_sdk.experimental import ExperimentalApi  # noqa: E402
from eyetrack_sdk.feature_log import FeatureRecorder  # noqa: E402
from eyetrack_sdk.pupil_detector import DEFAULT_DETECTOR, DETECTORS, PureDetector, make_detector, oriented_gray  # noqa: E402
from eyetrack_sdk.pupil_tracking import PupilTracker  # noqa: E402
from eyetrack_sdk.samples import CameraRole, SourceKind  # noqa: E402

MANIFEST, LABELS, FEATURES = "manifest.json", "labels.json", "features.jsonl"
# One line per image, written before the image itself. It exists only until the
# manifest is complete, so an interrupted recording can still be deleted.
IN_PROGRESS = "in-progress.txt"
KIND = "eyetrack-eye-recording"
EYE_ROLES = {"right_eye": CameraRole.RIGHT_EYE, "left_eye": CameraRole.LEFT_EYE}
REMINDER = ("REMINDER: {folder} holds camera images of your eyes. Keep it local and delete it after use:\n"
            "    python tools/eye_recording.py delete \"{folder}\" --yes")


def default_output():
    base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    return base / "EyeTrack" / "recordings" / datetime.now().strftime("%Y%m%d-%H%M%S")


def _local_folder(path):
    path = Path(path).expanduser().absolute()
    if os.name == "nt":
        import ctypes

        if path.drive.startswith("\\\\") or ctypes.windll.kernel32.GetDriveTypeW(path.anchor) == 4:
            raise ValueError("Recordings must stay on a local drive")
    path = path.resolve()
    if path.drive.startswith("\\\\"):
        raise ValueError("Recordings must stay on a local drive")
    sync_roots = {Path(os.environ[key]).resolve() for key in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial")
                  if os.environ.get(key)}
    for parent in (path, *path.parents):
        if (parent / ".git").exists() or parent == REPO.resolve():
            raise ValueError(f"Refusing {path}: recordings must stay outside the repository ({parent})")
        name = parent.name.casefold()
        if name in ("drive", "artifacts") and parent.parent.name.casefold() == ".capy":
            raise ValueError(f"Refusing {path}: recordings must never go into a Capy drive folder")
        if (parent in sync_roots or name in ("onedrive", "dropbox", "google drive", "iclouddrive")
                or name.startswith("onedrive - ")):
            raise ValueError(f"Refusing {path}: recordings must stay outside synced folders")
    return path


def check_output_dir(path):
    path = _local_folder(path)
    if path.exists():
        if not path.is_dir():
            raise ValueError(f"{path} is not a folder")
        if any(path.iterdir()):
            raise ValueError(f"Refusing {path}: the folder is not empty")
    return path


def _linked(path):
    return path.is_symlink() or (os.name == "nt" and path.exists() and
                                 bool(path.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT))


def load_manifest(folder):
    folder = Path(folder)
    path = folder / MANIFEST
    if any(_linked(item) for item in (folder, path, folder / "frames", folder / LABELS, folder / IN_PROGRESS)):
        raise ValueError("Refusing links in recording")
    if not path.is_file():
        raise ValueError(f"{folder} has no {MANIFEST} written by this tool")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(manifest, dict) or manifest.get("kind") != KIND or manifest.get("version") != 1
            or not isinstance(manifest.get("frames"), list) or not isinstance(manifest.get("complete"), bool)):
        raise ValueError(f"{path} was not written by this tool")
    for item in manifest["frames"]:
        if (not isinstance(item, dict) or item.get("role") not in tuple(EYE_ROLES)
                or type(item.get("sequence")) is not int or not 0 <= item["sequence"] < 2**64
                or type(item.get("t_ns")) is not int
                or item.get("file") != f"frames/{item['role']}_{item['sequence']:08d}.png"
                or _linked(folder / item["file"])):
            raise ValueError(f"Invalid frame in {path}")
    return manifest


def _write_json(path, document):
    temporary = path.with_name(path.name + ".tmp")
    temporary.unlink(missing_ok=True)
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(document, stream, indent=1)
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def record(out, *, sdk, eyes, open_capture, seconds=60, every=3, detector=None,
           source_kind=SourceKind.LIVE):
    """Record every Nth frame per eye as grayscale PNG plus a feature log of all frames.

    `eyes` maps role -> Orientation for the two eye cameras only;
    `open_capture(role)` returns the capture context manager (injected in tests)."""
    if set(eyes) != set(EYE_ROLES) or every < 1 or not 0 < seconds <= 3600:
        raise ValueError("Recording needs both eye cameras, every >= 1 and 0 < seconds <= 3600")
    out = check_output_dir(out)
    out.mkdir(parents=True, exist_ok=True)
    name = detector or DEFAULT_DETECTOR
    api, experimental = CaptureApi(sdk), ExperimentalApi(sdk)
    manifest = {"kind": KIND, "version": 1, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "detector": name, "every": every, "seconds": seconds, "features": FEATURES,
                "complete": False, "eyes": {}, "frames": [], "stats": {}}
    manifest_path = out / MANIFEST
    with manifest_path.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=1)
    recorder = FeatureRecorder(out / FEATURES, {"detector": name})
    in_progress = (out / IN_PROGRESS).open("x", encoding="utf-8")
    stop, lock, failures = threading.Event(), threading.Lock(), []
    stats = {role: {"frames": 0, "saved": 0, "errors": 0} for role in eyes}

    def work(role, capture, orientation):
        try:
            tracker = PupilTracker(experimental, orientation=orientation, source_kind=source_kind,
                                   camera_role=EYE_ROLES[role], detector=make_detector(name, experimental))
            while not stop.is_set():
                frame = capture.read(timeout_ms=20)
                if frame is None:
                    continue
                metadata = frame.metadata
                if metadata.camera_role != EYE_ROLES[role] or metadata.source_kind != source_kind:
                    raise RuntimeError("Unexpected frame source or camera role")
                result = tracker.process(frame, api.now())
                recorder.record(role, sequence=metadata.sequence, timestamp=metadata.received_time,
                                source_kind=metadata.source_kind, detector=name, feature=result.feature,
                                confidence=result.confidence, state=result.state, reason=result.reason)
                with lock:
                    stats[role]["frames"] += 1
                    saved = (stats[role]["frames"] - 1) % every == 0
                if not saved:
                    continue
                gray = oriented_gray(frame.data, metadata.width, metadata.height, frame.row_stride,
                                     metadata.pixel_format, orientation)
                encoded, png = cv2.imencode(".png", gray, [cv2.IMWRITE_PNG_COMPRESSION, 3])
                if not encoded:
                    raise RuntimeError("PNG encoding failed")
                relative = f"frames/{role}_{metadata.sequence:08d}.png"
                with lock:
                    in_progress.write(relative + "\n")
                    in_progress.flush()
                try:
                    with (out / relative).open("xb") as stream:
                        stream.write(png)
                except BaseException:
                    (out / relative).unlink(missing_ok=True)
                    raise
                with lock:
                    stats[role]["saved"] += 1
                    manifest["frames"].append({
                        "file": relative, "role": role, "sequence": metadata.sequence,
                        "t_ns": metadata.received_time.value_ns, "clock_id": metadata.received_time.clock_id,
                        "domain": metadata.received_time.domain.name})
        except Exception as error:
            with lock:
                stats[role]["errors"] += 1
                failures.append(f"{role}: {error}")
            stop.set()

    try:
        (out / "frames").mkdir()
        with ExitStack() as stack:
            captures = {role: stack.enter_context(open_capture(role)) for role in EYE_ROLES}
            for role, capture in captures.items():
                width, height = sdk.dimensions(capture.info.width, capture.info.height, eyes[role])
                manifest["eyes"][role] = {"width": width, "height": height,
                                          "orientation": Orientation(eyes[role]).name,
                                          "camera_role": EYE_ROLES[role].name}
                recorder.set_stream(role, width=width, height=height, orientation=eyes[role], camera_role=role)
            workers = [threading.Thread(target=work, args=(role, capture, eyes[role]), name=f"record-{role}")
                       for role, capture in captures.items()]
            try:
                for worker in workers:
                    worker.start()
                stop.wait(seconds)
            finally:
                stop.set()
                for worker in workers:
                    if worker.ident is not None:
                        worker.join()
        for role in eyes:
            if not stats[role]["saved"]:
                failures.append(f"{role}: no frames saved")
    except BaseException:
        failures.append("Recording interrupted")
        raise
    finally:
        recorder.close()
        in_progress.close()
        if recorder.write_errors or recorder.dropped_rows:
            failures.append("Feature log could not be written completely")
        manifest["frames"].sort(key=lambda item: (item["t_ns"], item["role"]))
        manifest["stats"] = {**stats, "feature_write_errors": recorder.write_errors,
                             "feature_rows_dropped": recorder.dropped_rows}
        manifest["complete"] = not failures
        _write_json(manifest_path, manifest)
        (out / IN_PROGRESS).unlink()
    if failures:
        raise RuntimeError("; ".join(failures))
    return manifest


def fit_ellipse(points):
    """Fit boundary clicks (pixel-centre coordinates) with cv2.fitEllipse."""
    if len(points) < 5:
        raise ValueError("Click at least 5 points on the pupil boundary")
    try:
        (cx, cy), (first, second), angle = cv2.fitEllipse(np.asarray(points, np.float32).reshape(-1, 1, 2))
    except cv2.error as error:
        raise ValueError("Those points do not define an ellipse") from error
    major, minor = max(first, second) / 2, min(first, second) / 2
    if second > first:
        angle += 90
    if not all(math.isfinite(value) for value in (cx, cy, major, minor, angle)) or minor < 1:
        raise ValueError("Those points do not define an ellipse")
    return {"cx": float(cx), "cy": float(cy), "semi_major": float(major), "semi_minor": float(minor),
            "angle_degrees": float(angle % 180)}


def ellipse_outline(ellipse, count=72):
    angle = math.radians(ellipse["angle_degrees"])
    result = []
    for step in range(count):
        t = 2 * math.pi * step / count
        u, v = ellipse["semi_major"] * math.cos(t), ellipse["semi_minor"] * math.sin(t)
        result.append((ellipse["cx"] + u * math.cos(angle) - v * math.sin(angle),
                       ellipse["cy"] + u * math.sin(angle) + v * math.cos(angle)))
    return result


class LabelStore:
    """Labels in labels.json: status ellipse (with the fit and clicked points), none, or skipped."""

    def __init__(self, folder):
        self.path = Path(folder) / LABELS
        self.labels = {}
        if self.path.is_file():
            document = json.loads(self.path.read_text(encoding="utf-8"))
            if document.get("version") != 1:
                raise ValueError("Unsupported labels.json version")
            self.labels = document["labels"]

    def save(self):
        _write_json(self.path, {"version": 1, "labels": self.labels})

    def set_ellipse(self, file, points):
        self.labels[file] = {"status": "ellipse", "ellipse": fit_ellipse(points),
                             "points": [[float(x), float(y)] for x, y in points]}
        self.save()

    def set_none(self, file):
        self.labels[file] = {"status": "none"}
        self.save()

    def set_skipped(self, file):
        self.labels[file] = {"status": "skipped"}
        self.save()


class LabelApp:
    """Keyboard-driven Tk labeller: click boundary points, Enter fits, N no pupil, S skip, U undo."""

    HELP = "click pupil boundary (5+)   Enter fit   N no pupil   S skip   U undo   Left/Right move   Q quit"

    def __init__(self, folder, zoom=None):
        import tkinter

        self.tk, self.folder = tkinter, Path(folder)
        self.frames = sorted(load_manifest(folder)["frames"], key=lambda item: (item["t_ns"], item["role"]))
        if not self.frames:
            raise ValueError("The recording has no frames to label")
        self.store, self.points, self.message, self.photo = LabelStore(folder), [], "", None
        self.root = tkinter.Tk()
        self.root.title("EyeTrack labeller")
        self.canvas = tkinter.Canvas(self.root, highlightthickness=0, bg="black", cursor="crosshair")
        self.canvas.pack()
        self.status = tkinter.Label(self.root, anchor="w", justify="left", font=("Segoe UI", 10))
        self.status.pack(fill="x")
        self.zoom_override = zoom
        self.index = next((i for i, item in enumerate(self.frames) if item["file"] not in self.store.labels), 0)
        self.canvas.bind("<Button-1>", lambda event: self.click(event.x, event.y))
        for keys, action in ((("<Return>",), self.commit), (("n", "N"), self.mark_none),
                             (("s", "S"), self.skip), (("u", "U"), self.undo),
                             (("<Left>",), lambda: self.step(-1)), (("<Right>",), lambda: self.step(1)),
                             (("q", "Q"), self.quit)):
            for key in keys:
                self.root.bind(key, lambda _event, action=action: action())
        self.root.protocol("WM_DELETE_WINDOW", self.quit)
        self.show()

    @property
    def file(self):
        return self.frames[self.index]["file"]

    def show(self):
        item = self.frames[self.index]
        self.photo = self.tk.PhotoImage(file=str(self.folder / item["file"]))
        width, height = self.photo.width(), self.photo.height()
        self.zoom = self.zoom_override or max(1, min(3, int(self.root.winfo_screenwidth() * 0.9) // width,
                                                     (self.root.winfo_screenheight() - 140) // height))
        if self.zoom > 1:
            self.photo = self.photo.zoom(self.zoom)
        self.canvas.config(width=self.photo.width(), height=self.photo.height())
        self.redraw()

    def redraw(self):
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.photo)
        label = self.store.labels.get(self.file)
        if label and label["status"] == "ellipse":
            self._outline(label["ellipse"], "#33dd55")
        if len(self.points) >= 5:
            try:
                self._outline(fit_ellipse(self.points), "#ffd23f")
            except ValueError:
                pass
        for x, y in self.points:
            px, py = (x + 0.5) * self.zoom, (y + 0.5) * self.zoom
            self.canvas.create_oval(px - 3, py - 3, px + 3, py + 3, outline="#ff4040", width=2)
        done = sum(1 for item in self.frames if item["file"] in self.store.labels)
        state = label["status"] if label else "unlabelled"
        item = self.frames[self.index]
        self.status.config(text=f"{self.index + 1}/{len(self.frames)} {item['role']} [{state}]  "
                                f"labelled {done}  points {len(self.points)}  {self.message}\n{self.HELP}")

    def _outline(self, ellipse, colour):
        coordinates = [value for x, y in ellipse_outline(ellipse)
                       for value in ((x + 0.5) * self.zoom, (y + 0.5) * self.zoom)]
        self.canvas.create_polygon(coordinates, outline=colour, fill="", width=2)

    def click(self, canvas_x, canvas_y):
        x, y = canvas_x / self.zoom - 0.5, canvas_y / self.zoom - 0.5
        if -0.5 <= x < self.photo.width() / self.zoom - 0.5 and -0.5 <= y < self.photo.height() / self.zoom - 0.5:
            self.points.append((x, y))
            self.message = ""
            self.redraw()

    def undo(self):
        if self.points:
            self.points.pop()
            self.redraw()

    def commit(self):
        try:
            self.store.set_ellipse(self.file, self.points)
        except ValueError as error:
            self.message = str(error)
            self.redraw()
            return
        self.move(1)

    def mark_none(self):
        self.store.set_none(self.file)
        self.move(1)

    def skip(self):
        self.store.set_skipped(self.file)
        self.move(1)

    def step(self, delta):
        self.move(delta)

    def move(self, delta):
        self.points, self.message = [], ""
        target = self.index + delta
        if 0 <= target < len(self.frames):
            self.index = target
            self.show()
        else:
            self.message = "That was the last frame." if delta > 0 else "That is the first frame."
            self.redraw()

    def quit(self):
        self.store.save()
        self.root.destroy()

    def run(self):
        self.root.mainloop()


def _load_bench_helpers():
    path = REPO / "tools" / "pupil_bench" / "bench.py"
    spec = importlib.util.spec_from_file_location("eyetrack_pupil_bench", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def bench(folder, sdk, pure_threshold=None):
    """Run v9 and pure on the labelled frames; returns (table text, per-frame records)."""
    helpers = _load_bench_helpers()
    folder = Path(folder)
    manifest = load_manifest(folder)
    labels = LabelStore(folder).labels
    names = ("v9", "pure")
    pure = PureDetector(threshold=0.0)
    detectors = {"v9": make_detector("v9", ExperimentalApi(sdk)), "pure": pure}
    threshold = PureDetector().threshold if pure_threshold is None else pure_threshold
    records, skipped = [], 0
    for entry in sorted(manifest["frames"], key=lambda item: (item["t_ns"], item["role"])):
        label = labels.get(entry["file"])
        if label is None or label["status"] == "skipped":
            skipped += 1
            continue
        encoded = np.fromfile(str(folder / entry["file"]), np.uint8)
        gray = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE) if encoded.size else None
        if gray is None:
            raise ValueError(f"Cannot decode {entry['file']}")
        height, width = gray.shape
        data = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR).tobytes()
        ellipse = label.get("ellipse")
        for name in names:
            start = time.perf_counter()
            feature = detectors[name].detect(data, width, height, width * 3, PixelFormat.BGR24)
            elapsed = (time.perf_counter() - start) * 1000
            error = (math.hypot(feature.x - ellipse["cx"], feature.y - ellipse["cy"])
                     if feature.valid and ellipse else None)
            records.append(dict(family="labelled", case=entry["role"], frame=entry["file"], detector=name,
                                present=label["status"] == "ellipse", visible=1.0,
                                radius=ellipse["semi_major"] if ellipse else 0.0, valid=bool(feature.valid),
                                confidence=feature.quality if feature.valid else 0.0, error=error, ms=elapsed))
    if not records:
        raise ValueError("No labelled frames to benchmark; run the label step first")
    rows = helpers.summarize(records, {"pure": threshold})
    lines = [helpers.table(rows, names)]
    for name in names:
        times = sorted(record["ms"] for record in records if record["detector"] == name)
        lines.append(f"{name}: median {statistics.median(times):.2f} ms, "
                     f"p95 {times[int(0.95 * (len(times) - 1))]:.2f} ms per frame")
    lines.append(f"{len(records) // len(names)} labelled frames used, {skipped} unlabelled or skipped. "
                 "Columns: correct / wrong place / missed (a 'no pupil' label makes any detection wrong place).")
    return "\n".join(lines), records


def delete_recording(folder):
    folder = Path(folder)
    if _linked(folder):
        raise ValueError("Refusing to delete a link")
    folder = _local_folder(folder)
    manifest = load_manifest(folder)
    frames, in_progress = folder / "frames", folder / IN_PROGRESS
    listed = {entry["file"] for entry in manifest["frames"]}
    if in_progress.exists():
        listed.update(in_progress.read_text(encoding="utf-8").splitlines())
    images = list(frames.iterdir()) if frames.is_dir() else []
    others = [path for path in folder.iterdir() if path != frames]
    # The two files that identify the images go last, so a failed deletion can be repeated.
    last = [in_progress, folder / MANIFEST]
    known = {LABELS, FEATURES, MANIFEST, IN_PROGRESS, f"{LABELS}.tmp", f"{MANIFEST}.tmp"}
    unexpected = [path for path in images if f"frames/{path.name}" not in listed]
    unexpected += [path for path in others if path.name not in known]
    unexpected += [path for path in images + others if _linked(path) or not path.is_file()]
    if unexpected:
        raise ValueError(f"Refusing to remove unexpected file: {unexpected[0]}")
    for path in images + [path for path in others if path not in last]:
        path.unlink()
    if frames.exists():
        frames.rmdir()
    for path in last:
        path.unlink(missing_ok=True)
    folder.rmdir()


def _hardware_opener(sdk, profile):
    api = CaptureApi(sdk)
    configs = {config.role: config for config in profile if config.role in EYE_ROLES}
    if set(configs) != set(EYE_ROLES):
        raise ValueError("The camera profile must define both eye cameras")

    def open_capture(role):
        return CameraCapture(api, configs[role].device_instance_id, EYE_ROLES[role], width=640, height=480,
                             fps_numerator=30, configuration_id=1)

    return open_capture, {role: config.orientation for role, config in configs.items()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    rec = commands.add_parser("record", help="Record the two eye cameras (owner-approved sessions only)")
    rec.add_argument("--library", default=os.environ.get("EYETRACK_LIBRARY"))
    rec.add_argument("--profile", required=True)
    rec.add_argument("--seconds", type=float, default=60)
    rec.add_argument("--every", type=int, default=3, help="Save every Nth frame per eye")
    rec.add_argument("--out", help="Output folder (default: %%LOCALAPPDATA%%/EyeTrack/recordings/<timestamp>)")
    rec.add_argument("--detector", choices=DETECTORS, help=f"Detector for the feature log (default {DEFAULT_DETECTOR})")
    lab = commands.add_parser("label", help="Label pupil boundaries by clicking")
    lab.add_argument("folder")
    lab.add_argument("--zoom", type=int, choices=(1, 2, 3))
    ben = commands.add_parser("bench", help="Score v9 and pure on the labelled frames")
    ben.add_argument("folder")
    ben.add_argument("--library", default=os.environ.get("EYETRACK_LIBRARY"))
    ben.add_argument("--pure-threshold", type=float)
    rem = commands.add_parser("delete", help="Delete a recording made by this tool")
    rem.add_argument("folder")
    rem.add_argument("--yes", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "record":
            if not args.library:
                parser.error("--library or EYETRACK_LIBRARY is required")
            out = check_output_dir(args.out or default_output())
            platform = {"win32": "windows", "darwin": "macos"}.get(sys.platform)
            profile = load_camera_profile(args.profile)
            if any(config.platform != platform for config in profile):
                parser.error("Camera profile belongs to a different operating system")
            sdk = Sdk(args.library)
            opener, eyes = _hardware_opener(sdk, profile)
            print(f"Recording both eye cameras for {args.seconds:g} s into {out}", flush=True)
            try:
                manifest = record(out, sdk=sdk, eyes=eyes, open_capture=opener, seconds=args.seconds,
                                  every=args.every, detector=args.detector)
            except BaseException:
                if (out / MANIFEST).exists():
                    print(REMINDER.format(folder=out), file=sys.stderr)
                raise
            print(json.dumps(manifest["stats"]))
            print(f"Saved {len(manifest['frames'])} frames and {FEATURES}.")
            print(REMINDER.format(folder=out))
        elif args.command == "label":
            LabelApp(args.folder, args.zoom).run()
        elif args.command == "bench":
            if not args.library:
                parser.error("--library or EYETRACK_LIBRARY is required")
            print(bench(args.folder, Sdk(args.library), args.pure_threshold)[0])
        else:
            if not args.yes:
                parser.error("delete needs --yes")
            delete_recording(args.folder)
            print(f"Deleted {args.folder}")
    except (OSError, ValueError, RuntimeError) as error:
        print(f"eye_recording: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
