"""Build the C++ library, run every test, then build a small program against the installed package."""
from __future__ import annotations

import argparse
import importlib
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class BuildPlan:
    preset: str
    generator: tuple[str, ...]
    configuration: str


def build_plan(system: str, configuration: str, compiler: str = "auto") -> BuildPlan:
    if configuration not in ("Debug", "Release"):
        raise ValueError("Unsupported build configuration")
    if compiler not in ("auto", "msvc", "clangcl"):
        raise ValueError("Unsupported compiler selection")
    if system == "Windows":
        clang = compiler == "clangcl"
        return BuildPlan(
            "windows-clangcl" if clang else "windows-msvc",
            ("-G", "Visual Studio 17 2022", "-A", "x64") + (("-T", "ClangCL") if clang else ()),
            configuration,
        )
    if system not in ("Darwin", "Linux") or compiler != "auto":
        raise ValueError("This compiler/platform combination is not supported")
    return BuildPlan(f"posix-{configuration.lower()}", ("-G", "Unix Makefiles"), configuration)


def discover_cmake(system: str) -> Path:
    executable = shutil.which("cmake")
    if executable:
        return Path(executable).resolve()
    program_files = os.environ.get("ProgramFiles(x86)")
    if system == "Windows" and program_files:
        vswhere = Path(program_files) / "Microsoft Visual Studio/Installer/vswhere.exe"
        if vswhere.is_file():
            result = subprocess.run(
                [str(vswhere), "-latest", "-products", "*", "-requires",
                 "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-find",
                 "Common7/IDE/CommonExtensions/Microsoft/CMake/CMake/bin/cmake.exe"],
                capture_output=True, text=True, check=True,
            )
            for value in result.stdout.splitlines():
                candidate = Path(value.strip())
                if candidate.is_file():
                    return candidate.resolve()
    raise RuntimeError("CMake was not found. Provide an existing CMake installation; nothing was installed.")


def check_dependencies(system: str) -> None:
    # Without Qt the interface tests skip themselves, so Windows would pass unchecked.
    modules = ("numpy", "cv2", "PySide6.QtWidgets") if system == "Windows" else ("numpy", "cv2")
    try:
        for module in modules:
            importlib.import_module(module)
    except (ImportError, OSError) as error:
        command = (r".venv\Scripts\python -m pip install -r requirements-app.txt" if system == "Windows"
                   else ".venv/bin/python -m pip install -r requirements.txt")
        raise RuntimeError(f"{sys.executable} could not import {module}: {error}. "
                           f"Create a Python 3.13 project venv, run {command}, "
                           "then run verification with that venv's Python.") from error


def verify(root: Path, plan: BuildPlan, cmake: Path, system: str) -> None:
    ctest = cmake.with_name("ctest.exe" if system == "Windows" else "ctest")
    if not ctest.is_file():
        raise RuntimeError("CTest was not found next to CMake")

    def run(executable: Path, *arguments: str) -> None:
        subprocess.run([str(executable), *arguments], cwd=root, check=True)

    build = root / ".build" / plan.preset
    stage = build / f"stage-{plan.configuration}"
    consumer = build / f"consumer-{plan.configuration}"
    run(cmake, "--preset", plan.preset, f"-DPython3_EXECUTABLE={Path(sys.executable).as_posix()}")
    run(cmake, "--build", str(build), "--config", plan.configuration, "--parallel")
    run(ctest, "--test-dir", str(build), "-C", plan.configuration,
        "--output-on-failure", "--no-tests=error")
    run(cmake, "--install", str(build), "--config", plan.configuration, "--prefix", str(stage))
    run(cmake, "-S", str(root / "tests/package_consumer"), "-B", str(consumer),
        *plan.generator, f"-Deyetrack_DIR={(stage / 'lib/cmake/eyetrack').as_posix()}",
        *(() if system == "Windows" else (f"-DCMAKE_BUILD_TYPE={plan.configuration}",)))
    run(cmake, "--build", str(consumer), "--config", plan.configuration, "--parallel")
    run(ctest, "--test-dir", str(consumer), "-C", plan.configuration,
        "--output-on-failure", "--no-tests=error")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configuration", choices=("Debug", "Release"), default="Release")
    parser.add_argument("--compiler", choices=("auto", "msvc", "clangcl"), default="auto")
    args = parser.parse_args()
    system = platform.system()
    try:
        plan = build_plan(system, args.configuration, args.compiler)
        check_dependencies(system)
        cmake = discover_cmake(system)
        print(f"Verification host: {system} {platform.machine()}, Python {platform.python_version()}", flush=True)
        verify(Path(__file__).resolve().parents[1], plan, cmake, system)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Verification failed: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
