"""Make a private, relocatable Windows x64 ZIP using the existing project venv."""
from __future__ import annotations

import argparse
import base64
import hashlib
import marshal
import os
import shutil
import subprocess
import sys
import tempfile
from importlib import metadata
from importlib.util import MAGIC_NUMBER, cache_from_source, source_hash
from pathlib import Path, PurePath
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import sdk_path

ROOT = Path(__file__).resolve().parents[1]
PORTABLE = ROOT / "tools/portable"

# Everything here is copied by name, so a new Qt or Python version cannot
# quietly add files. A missing name stops the build.
QT_MODULES = ("Core", "Gui", "Widgets", "Network")
QT_FILES = frozenset({
    "PySide6/__init__.py", "PySide6/pyside6.abi3.dll",
    "PySide6/plugins/platforms/qwindows.dll", "PySide6/plugins/platforms/qoffscreen.dll",
    "PySide6/plugins/styles/qmodernwindowsstyle.dll",
    "shiboken6/__init__.py", "shiboken6/Shiboken.pyd", "shiboken6/shiboken6.abi3.dll",
    *(f"PySide6/Qt6{module}.dll" for module in QT_MODULES),
    *(f"PySide6/Qt{module}.pyd" for module in QT_MODULES),
})
PYTHON_DLLS = ("python313.dll", "python3.dll")
PYTHON_EXTENSIONS = ("_asyncio", "_bz2", "_ctypes", "_decimal", "_elementtree", "_hashlib", "_lzma",
                     "_multiprocessing", "_overlapped", "_queue", "_socket", "_uuid", "_wmi",
                     "pyexpat", "select", "unicodedata")
PYTHON_LIBRARIES = ("libcrypto-3.dll", "libffi-8.dll", "zlib1.dll")
PYTHON_LIBRARY = "python313.zip"
UNUSED_STDLIB = {"idlelib", "ensurepip", "tkinter", "test"}
# From PEP 552: before each use, Python compares the hash in a compiled file with the source beside it.
CHECK_SOURCE_HASH = (0b11).to_bytes(4, "little")
SELF_TEST_SECONDS = 30


def copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def clean_commit() -> str:
    """The commit being packaged. Only committed files ship, so nothing may differ from it."""
    changes = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True)
    if changes:
        raise RuntimeError(f"Commit or remove these changes before packaging:\n{changes}")
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def stays_inside(path: PurePath) -> bool:
    return not path.is_absolute() and ".." not in path.parts


def include_module(path: PurePath) -> bool:
    """Whether the app needs this wheel file at run time."""
    if not stays_inside(path):
        return False
    if path.as_posix() in QT_FILES:
        return True
    package = path.parts[0]
    if package == "numpy.libs":
        return path.suffix == ".dll"
    return (package in ("numpy", "cv2") and path.suffix in (".py", ".pyd")
            and not {"tests", "_pyinstaller", "__pycache__"}.intersection(path.parts))


def is_licence(path: PurePath) -> bool:
    return (stays_inside(path) and path.parts[0].endswith(".dist-info")
            and (path.parts[1] == "licenses" or path.name.startswith("LICENSE")))


def verified_payload(item: metadata.PackagePath) -> bytes:
    """The file's bytes, only if they are still what the wheel installed."""
    source = Path(item.locate()).resolve()
    if not source.is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError(f"Not installed in the venv: {item}")
    payload = source.read_bytes()
    digest = base64.urlsafe_b64encode(hashlib.sha256(payload).digest()).decode().rstrip("=")
    if not item.hash or (item.hash.mode, item.hash.value) != ("sha256", digest):
        raise RuntimeError(f"Modified or unverified wheel file: {item}")
    return payload


def pinned_wheels() -> dict[str, str]:
    lines = [line for name in ("requirements.txt", "requirements-app.txt")
             for line in (ROOT / name).read_text().splitlines()]
    pins = dict(line.split("==") for line in lines if "==" in line)
    qt = pins.pop("PySide6")  # A bundle; these two are the parts the app loads.
    return {**pins, "PySide6_Essentials": qt, "shiboken6": qt}


def copy_wheels(runtime: Path, wheels: dict[str, str]) -> None:
    copied = set()
    for name, version in wheels.items():
        wheel = metadata.distribution(name)
        if wheel.version != version:
            raise RuntimeError(f"Expected {name} {version}, found {wheel.version}")
        for item in wheel.files or ():
            if include_module(item):
                target = runtime / "Lib" / item
            elif is_licence(item):
                target = runtime / "notices" / name / item.relative_to(item.parts[0])
            else:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(verified_payload(item))
            copied.add(item.as_posix())
    if not QT_FILES <= copied:
        raise RuntimeError(f"Missing Qt components: {sorted(QT_FILES - copied)}")


def copy_python(runtime: Path) -> None:
    base = Path(sys.base_prefix)
    for name in PYTHON_DLLS:
        copy(base / name, runtime / name)
    for name in (*(f"{name}.pyd" for name in PYTHON_EXTENSIONS), *PYTHON_LIBRARIES):
        copy(base / "DLLs" / name, runtime / name)
    copy(base / "LICENSE.txt", runtime / "notices/Python/LICENSE.txt")
    zip_stdlib(base / "Lib", runtime / PYTHON_LIBRARY)
    (runtime / "python313._pth").write_text(f"{PYTHON_LIBRARY}\n.\nLib\nbindings/python\n", encoding="ascii")


def zip_stdlib(lib: Path, target: Path) -> None:
    with ZipFile(target, "w") as archive:
        for name in sorted(sys.stdlib_module_names - UNUSED_STDLIB):
            if (lib / f"{name}.py").is_file():
                archive.write(lib / f"{name}.py", f"{name}.py")
            elif (lib / name / "__init__.py").is_file():
                for file in (lib / name).rglob("*.py"):
                    if "tests" not in file.parts:
                        archive.write(file, file.relative_to(lib))


def copy_app(folder: Path) -> None:
    runtime = folder / "runtime"
    modules = subprocess.check_output(["git", "ls-files", "-z", "--", "bindings/python/eyetrack_sdk/*.py"],
                                      cwd=ROOT, encoding="utf-8")
    for name in modules.rstrip("\0").split("\0"):
        copy(ROOT / name, runtime / name)
    copy(PORTABLE / "eyetrack.pyw", runtime / "tools/eyetrack.pyw")
    copy(PORTABLE / "Read Me.txt", folder / "Read Me.txt")


def compiled(source: bytes, name: str) -> bytes:
    """What Python would write to a .pyc file. If the source is replaced later, Python ignores this and reads that."""
    code = compile(source, name, "exec", dont_inherit=True)
    return MAGIC_NUMBER + CHECK_SOURCE_HASH + source_hash(source) + marshal.dumps(code)


def compile_sources(runtime: Path, names: list[str]) -> None:
    """Add a compiled file for each source, so that EyeTrack need not compile them at every start."""
    with ZipFile(runtime / PYTHON_LIBRARY, "a") as library:
        for name in names:
            source = runtime / name
            if source.is_file():
                target = Path(cache_from_source(source))
                target.parent.mkdir(exist_ok=True)
                target.write_bytes(compiled(source.read_bytes(), name))
            else:
                member = library.getinfo(name.removeprefix(f"{PYTHON_LIBRARY}/"))
                library.writestr(ZipInfo(f"{member.filename}c", member.date_time), compiled(library.read(member), name))


def make_icon(build: Path) -> None:
    from eyetrack_sdk.shell.widgets import app_image

    if not app_image().save(str(build / "eye.ico")):
        raise RuntimeError("Could not build EyeTrack icon")
    (build / "icon.rc").write_text('1 ICON "eye.ico"\n', encoding="ascii")


def build_native(build: Path, folder: Path) -> None:
    """Compile the camera library and EyeTrack.exe, and install both into the folder."""
    from verify import build_plan, discover_cmake

    cmake = discover_cmake("Windows")
    subprocess.run([cmake, "-S", PORTABLE, "-B", build, *build_plan("Windows", "Release").generator], check=True)
    subprocess.run([cmake, "--build", build, "--config", "Release", "--target", "EyeTrack"], check=True)
    subprocess.run([cmake, "--install", build, "--config", "Release", "--prefix", folder], check=True)


def assemble(work: Path) -> Path:
    commit = clean_commit()
    folder, build = work / "EyeTrack", work / "build"
    runtime = folder / "runtime"
    build.mkdir()
    make_icon(build)
    build_native(build, folder)
    copy_python(runtime)
    wheels = pinned_wheels()
    copy_wheels(runtime, wheels)
    copy_app(folder)
    versions = {"EyeTrack": commit, "CPython": sys.version.split()[0], **wheels}
    (runtime / "notices/versions.txt").write_text(
        "".join(f"{name} {version}\n" for name, version in versions.items()), encoding="utf-8")
    compile_sources(runtime, loaded_sources(folder, work / "First start"))
    return folder


def self_test(folder: Path, scratch: Path, **options: Any) -> subprocess.CompletedProcess[bytes]:
    """Start the packaged app on simulated eyes, with nothing of this PC's setup."""
    scratch.mkdir(exist_ok=True)
    isolated = dict.fromkeys(("APPDATA", "LOCALAPPDATA", "TEMP", "TMP", "TMPDIR", "PYTHONPATH", "PYTHONHOME",
                              "QT_PLUGIN_PATH"), str(scratch))
    env = {**os.environ, **isolated, "PATH": str(Path(os.environ["SystemRoot"]) / "System32")}
    return subprocess.run([folder / "EyeTrack.exe", "--self-test"], cwd=scratch, env=env,
                          timeout=SELF_TEST_SECONDS, check=False, **options)


def loaded_sources(folder: Path, scratch: Path) -> list[str]:
    """The Python files the app loads, as its self-test lists them."""
    test = self_test(folder, scratch, capture_output=True)
    if test.returncode != 0:
        raise RuntimeError(f"The packaged app did not pass its self-test:\n{test.stderr.decode(errors='replace')}")
    return test.stdout.decode().splitlines()


def smoke_test(folder: Path, scratch: Path) -> None:
    """Start the app from a new place, then without its library."""
    # No output is captured here: like a double-clicked app, it must work without any.
    if self_test(folder, scratch).returncode != 0:
        loaded_sources(folder, scratch)  # Fails again, and says why.
        raise RuntimeError("The packaged app passes its self-test only while its output is captured")
    library = folder / "runtime/eyetrack_sdk.dll"
    hidden = library.rename(scratch / library.name)
    try:
        if self_test(folder, scratch).returncode != 1:
            raise RuntimeError("Missing SDK did not trigger recovery")
    finally:
        hidden.rename(library)


def package(output: Path) -> None:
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
    parser.add_argument("output", type=Path, help="A new .zip path")
    package(parser.parse_args().output.resolve())
