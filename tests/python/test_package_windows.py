import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path, PurePosixPath
from unittest.mock import patch
from zipfile import ZipFile, ZipInfo

from tools_path import TOOLS

import package_windows as builder

QT = importlib.util.find_spec("PySide6")
START_LIKE_THE_PACKAGE = """
import importlib.util, linecache, sys
from importlib.machinery import SourceFileLoader
from pathlib import Path

script, library, plugins = sys.argv[1:]
spec = importlib.util.spec_from_file_location("launcher", script, loader=SourceFileLoader("launcher", script))
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)
launcher.LIBRARY, launcher.QT_PLUGINS = Path(library), Path(plugins)
launcher.check_libraries()
import eyetrack_sdk.shell.app
print(*(name for name, entry in linecache.cache.items() if len(entry) == 4), sep="\\n")
"""


IMPORT_LIKE_THE_PACKAGE = """
import sys

compiled_now = []
def watch(event, details):
    if event == "compile":
        compiled_now.append(details[1])

sys.path[:0] = [sys.argv[1], sys.argv[1] + "/python313.zip"]
sys.addaudithook(watch)
import in_folder, in_library
print(in_folder.VALUE, in_library.VALUE, "compiled again:", bool(compiled_now))
"""


@unittest.skipUnless(sys.platform == "win32" and QT, "The package needs Windows and PySide6")
class EntryScriptTests(unittest.TestCase):
    def test_checking_the_libraries_does_not_keep_engine_source_text_in_memory(self):
        started = subprocess.run(
            [sys.executable, "-c", START_LIKE_THE_PACKAGE, TOOLS / "portable/eyetrack.pyw",
             os.environ["EYETRACK_LIBRARY"], Path(QT.origin).parent / "plugins"],
            env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}, capture_output=True, text=True, check=False)
        self.assertEqual(started.returncode, 0, started.stderr)
        self.assertEqual(started.stdout.split(), [])


class CompiledSourceTests(unittest.TestCase):
    SAVED = 1_800_000_000

    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix="compiled test ")
        self.addCleanup(folder.cleanup)
        self.runtime = Path(folder.name)
        self.write_sources(b"VALUE = 'old'")
        builder.compile_sources(self.runtime, ["in_folder.py", "python313.zip/in_library.py"])

    def write_sources(self, source, kept=()):
        """Always with the same date, so that only the text can tell a replaced source from the shipped one."""
        (self.runtime / "in_folder.py").write_bytes(source)
        os.utime(self.runtime / "in_folder.py", (self.SAVED, self.SAVED))
        with ZipFile(self.runtime / "python313.zip", "w") as library:
            for name, content in [("in_library.py", source), *kept]:
                library.writestr(ZipInfo(name), content)

    def import_both(self):
        run = subprocess.run([sys.executable, "-IBSc", IMPORT_LIKE_THE_PACKAGE, self.runtime],
                             capture_output=True, text=True, check=True)
        return run.stdout.strip()

    def test_python_uses_the_compiled_files(self):
        self.assertEqual(self.import_both(), "old old compiled again: False")

    def test_a_replaced_source_always_wins(self):
        with ZipFile(self.runtime / "python313.zip") as library:
            compiled = library.read("in_library.pyc")
        self.write_sources(b"VALUE = 'new'", kept=[("in_library.pyc", compiled)])
        self.assertEqual(self.import_both(), "new new compiled again: True")

    def test_compiled_files_do_not_name_the_folder_they_were_built_in(self):
        with ZipFile(self.runtime / "python313.zip") as library:
            files = [library.read("in_library.pyc"), *(f.read_bytes() for f in self.runtime.rglob("*.pyc"))]
        self.assertEqual(len(files), 2)
        for content in files:
            self.assertNotIn(self.runtime.name.encode(), content)


class WindowsPackageTests(unittest.TestCase):
    def test_only_required_wheel_files_are_selected(self):
        for name in ("numpy/_core/core.pyd", "numpy.libs/openblas.dll", "cv2/cv2.pyd",
                     "PySide6/plugins/platforms/qwindows.dll", "shiboken6/Shiboken.pyd"):
            self.assertTrue(builder.include_module(PurePosixPath(name)), name)
        for name in ("numpy/tests/test_data.py", "numpy/../personal.py", "/cv2/import.py",
                     "cv2/opencv_videoio_ffmpeg510_64.dll", "PySide6/Qt6WebEngineCore.dll",
                     "cv2/settings.json", "wearers/sam.json", ".local/cameras.windows.json",
                     "numpy/__pycache__/example.pyc", "pip/__init__.py"):
            self.assertFalse(builder.include_module(PurePosixPath(name)), name)

    def test_uncommitted_changes_stop_the_build_because_only_committed_files_ship(self):
        with patch.object(builder.subprocess, "check_output", return_value="?? new_module.py\n"):
            with self.assertRaisesRegex(RuntimeError, "new_module.py"):
                builder.clean_commit()

    def setUp(self):
        work = tempfile.TemporaryDirectory(prefix="portable test ")
        self.addCleanup(work.cleanup)
        self.output = Path(work.name) / "EyeTrack.zip"
        guard = patch.object(builder, "sys", platform="win32", prefix="venv",
                             base_prefix="system", version_info=(3, 13), maxsize=2**63 - 1)
        guard.start()
        self.addCleanup(guard.stop)

    @staticmethod
    def fake_build(work):
        folder = work / "EyeTrack"
        (folder / "runtime").mkdir(parents=True)
        (folder / "EyeTrack.exe").write_bytes(b"mock")
        (folder / "runtime/sdk.dll").write_bytes(b"mock")
        (work / "local.json").write_text("excluded")
        return folder

    def test_checks_a_relocated_copy_before_delivering_only_the_staged_folder(self):
        def check(folder, scratch):
            self.assertFalse(self.output.exists())
            self.assertNotEqual(folder.name, "EyeTrack")
            self.assertEqual((folder / "EyeTrack.exe").read_bytes(), b"mock")
            (folder / "generated.json").touch()

        with patch.object(builder, "assemble", self.fake_build), patch.object(builder, "smoke_test", check):
            builder.package(self.output)
        with ZipFile(self.output) as archive:
            self.assertCountEqual(archive.namelist(), ["EyeTrack.exe", "runtime/sdk.dll"])

    def test_a_failed_self_test_says_what_went_wrong_inside_the_app(self):
        crashed = subprocess.CompletedProcess([], 1, stdout=b"", stderr=b"ModuleNotFoundError: No module named 'cv2'")
        with patch.object(builder.subprocess, "run", return_value=crashed) as run, \
                patch.dict(builder.os.environ, SystemRoot="C:/Windows"):
            with self.assertRaisesRegex(RuntimeError, "No module named 'cv2'"):
                builder.smoke_test(self.output.parent, self.output.parent / "scratch")
        self.assertNotIn("capture_output", run.call_args_list[0].kwargs)

    def test_failed_launch_does_not_leave_a_zip_or_overwrite_one(self):
        with patch.object(builder, "assemble", self.fake_build), \
                patch.object(builder, "smoke_test", side_effect=RuntimeError("launch failed")):
            with self.assertRaisesRegex(RuntimeError, "launch failed"):
                builder.package(self.output)
            self.assertEqual(list(self.output.parent.iterdir()), [])
            self.output.write_bytes(b"previous")
            with self.assertRaisesRegex(ValueError, "never replaced"):
                builder.package(self.output)
            self.assertEqual(self.output.read_bytes(), b"previous")
