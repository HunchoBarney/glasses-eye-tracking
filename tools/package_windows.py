"""Make a private, relocatable Windows x64 ZIP using the existing project venv."""
from __future__ import annotations

import argparse
import base64
import hashlib
from importlib import metadata
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
PORTABLE = ROOT / "tools/portable"
QT_FILES = {
    "PySide6/__init__.py", "PySide6/pyside6.abi3.dll",
    "PySide6/plugins/platforms/qwindows.dll", "PySide6/plugins/platforms/qoffscreen.dll",
    "PySide6/plugins/styles/qmodernwindowsstyle.dll",
    "shiboken6/__init__.py", "shiboken6/Shiboken.pyd", "shiboken6/shiboken6.abi3.dll",
    *(f"PySide6/Qt{version}{module}.{ext}" for module in ("Core", "Gui", "Widgets", "Network")
      for version, ext in (("6", "dll"), ("", "pyd"))),
}


def copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def include_module(path):
    if path.is_absolute() or ".." in path.parts:
        return False
    if path.as_posix() in QT_FILES:
        return True
    if path.parts[0] == "numpy.libs":
        return path.suffix == ".dll"
    return (path.parts[0] in ("numpy", "cv2") and path.suffix in (".py", ".pyd")
            and not {"tests", "_pyinstaller", "__pycache__"}.intersection(path.parts))


def copy_wheels(runtime):
    pins = dict(line.split("==") for filename in ("requirements.txt", "requirements-app.txt")
                for line in (ROOT / filename).read_text().splitlines() if "==" in line)
    qt = pins.pop("PySide6")
    pins.update(PySide6_Essentials=qt, shiboken6=qt)
    missing = QT_FILES.copy()
    for name, version in pins.items():
        dist = metadata.distribution(name)
        if dist.version != version:
            raise RuntimeError(f"Expected {name} {version}, found {dist.version}")
        for item in dist.files or ():
            if item.is_absolute() or ".." in item.parts:
                continue
            if include_module(item):
                target = runtime / "Lib" / item
                missing.discard(item.as_posix())
            elif item.parts[0].endswith(".dist-info") and (
                    item.parts[1] == "licenses" or item.name.startswith("LICENSE")):
                target = runtime / "notices" / name / item.relative_to(item.parts[0])
            else:
                continue
            source = Path(item.locate()).resolve()
            if not source.is_relative_to(Path(sys.prefix).resolve()):
                raise RuntimeError(f"Not installed in the venv: {item}")
            payload = source.read_bytes()
            digest = base64.urlsafe_b64encode(hashlib.sha256(payload).digest()).decode().rstrip("=")
            if not item.hash or item.hash.mode != "sha256" or item.hash.value != digest:
                raise RuntimeError(f"Modified or unverified wheel file: {item}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
    if missing:
        raise RuntimeError(f"Missing Qt components: {sorted(missing)}")
    (runtime / "notices/versions.txt").write_text(
        f"CPython {sys.version.split()[0]}\n" + "".join(f"{k} {v}\n" for k, v in pins.items()),
        encoding="utf-8")


def copy_python(runtime):
    base = Path(sys.base_prefix)
    for name in ("python313.dll", "python3.dll"):
        copy(base / name, runtime / name)
    copy(base / "LICENSE.txt", runtime / "notices/Python/LICENSE.txt")
    for name in ("_asyncio", "_bz2", "_ctypes", "_decimal", "_elementtree", "_hashlib", "_lzma",
                 "_multiprocessing", "_overlapped", "_queue", "_socket", "_uuid", "_wmi",
                 "pyexpat", "select", "unicodedata"):
        copy(base / f"DLLs/{name}.pyd", runtime / f"{name}.pyd")
    for name in ("libcrypto-3.dll", "libffi-8.dll", "zlib1.dll"):
        copy(base / "DLLs" / name, runtime / name)
    lib = base / "Lib"
    with ZipFile(runtime / "python313.zip", "w") as archive:
        for name in sorted(sys.stdlib_module_names - {"idlelib", "ensurepip", "tkinter", "test"}):
            module = lib / f"{name}.py"
            if module.is_file():
                archive.write(module, module.name)
            elif (lib / name / "__init__.py").is_file():
                for file in (lib / name).rglob("*.py"):
                    if "tests" not in file.parts:
                        archive.write(file, file.relative_to(lib))
    (runtime / "python313._pth").write_text("python313.zip\n.\nLib\nbindings/python\n", encoding="ascii")


def make_icon(build):
    from PySide6.QtCore import QRectF, Qt
    from PySide6.QtGui import QColor, QImage, QPainter
    from eyetrack_sdk.shell.widgets import draw_icon

    image = QImage(128, 128, QImage.Format.Format_ARGB32)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor("#202020"))
    painter.drawRoundedRect(QRectF(4, 4, 120, 120), 28, 28)
    draw_icon(painter, "eye", QRectF(14, 14, 100, 100), "#ffffff", 1.25)
    painter.end()
    if not image.save(str(build / "eye.ico")):
        raise RuntimeError("Could not build EyeTrack icon")
    (build / "icon.rc").write_text('1 ICON "eye.ico"\n', encoding="ascii")


def assemble(work):
    from verify import build_plan, discover_cmake

    folder = work / "EyeTrack"
    runtime = folder / "runtime"
    build = work / "build"
    build.mkdir()
    sys.path.insert(0, str(ROOT / "bindings/python"))
    make_icon(build)
    cmake = discover_cmake("Windows")
    generator = build_plan("Windows", "Release").generator
    subprocess.run([cmake, "-S", PORTABLE, "-B", build, *generator], check=True)
    subprocess.run([cmake, "--build", build, "--config", "Release", "--target", "EyeTrack"], check=True)
    subprocess.run([cmake, "--install", build, "--config", "Release", "--prefix", folder], check=True)
    copy_python(runtime)
    copy_wheels(runtime)
    sources = subprocess.check_output(["git", "ls-files", "-z", "--", "bindings/python/eyetrack_sdk/*.py"],
                                      cwd=ROOT).decode("utf-8")
    for name in sources.rstrip("\0").split("\0"):
        copy(ROOT / name, runtime / name)
    copy(PORTABLE / "eyetrack.pyw", runtime / "tools/eyetrack.pyw")
    copy(PORTABLE / "Read Me.txt", folder / "Read Me.txt")
    return folder


def smoke_test(folder, scratch):
    scratch.mkdir()
    env = dict(os.environ, APPDATA=str(scratch), LOCALAPPDATA=str(scratch), TEMP=str(scratch), TMPDIR=str(scratch),
               TMP=str(scratch), PATH=str(Path(os.environ["SystemRoot"]) / "System32"),
               PYTHONPATH=str(scratch), PYTHONHOME=str(scratch), QT_PLUGIN_PATH=str(scratch))
    command = [folder / "EyeTrack.exe", "--self-test"]
    subprocess.run(command, cwd=scratch, env=env, check=True, timeout=30)
    sdk = folder / "runtime/eyetrack_sdk.dll"
    hidden = sdk.rename(scratch / sdk.name)
    try:
        if subprocess.run(command, cwd=scratch, env=env, timeout=30).returncode != 1:
            raise RuntimeError("Missing SDK did not trigger recovery")
    finally:
        hidden.rename(sdk)


def package(output):
    if (sys.platform != "win32" or sys.version_info[:2] != (3, 13)
            or sys.maxsize <= 2**32 or sys.prefix == sys.base_prefix):
        raise RuntimeError("Use the existing Windows x64 Python 3.13 project venv")
    if output.suffix.lower() != ".zip" or output.exists():
        raise ValueError("Choose a new .zip path; existing files are never replaced")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix="EyeTrack build ") as temp:
        work = Path(temp)
        folder = assemble(work)
        archive = work / "EyeTrack.zip"
        with ZipFile(archive, "x", ZIP_DEFLATED) as bundle:
            for item in folder.rglob("*"):
                if item.is_file():
                    bundle.write(item, item.relative_to(folder))
        extracted = work / "Extracted copy"
        with ZipFile(archive) as bundle:
            bundle.extractall(extracted)
        smoke_test(extracted, work / "User")
        archive.rename(output)
    print(f"Verified portable ZIP: {output} ({output.stat().st_size:,} bytes)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    package(parser.parse_args().output.resolve())
