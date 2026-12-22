import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


path = Path(__file__).resolve().parents[2] / "tools/verify.py"
spec = importlib.util.spec_from_file_location("eyetrack_verify_tools", path)
verifier = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = verifier
spec.loader.exec_module(verifier)


class PortableVerificationTests(unittest.TestCase):
    def test_windows_compiler_plans(self):
        self.assertEqual(verifier.build_plan("Windows", "Debug").preset, "windows-msvc")
        clang = verifier.build_plan("Windows", "Release", "clangcl")
        self.assertEqual(clang.preset, "windows-clangcl")
        self.assertEqual(clang.generator[-2:], ("-T", "ClangCL"))

    def test_macos_uses_native_architecture_and_configuration(self):
        for configuration in ("Debug", "Release"):
            plan = verifier.build_plan("Darwin", configuration)
            self.assertEqual(plan.preset, f"posix-{configuration.lower()}")
            self.assertNotIn("-A", plan.generator)
            self.assertNotIn("x64", plan.generator)

    def test_unsupported_plans_fail(self):
        for system, configuration, compiler in (
            ("Darwin", "Debug", "msvc"), ("Windows", "Fast", "auto"),
            ("Unknown", "Debug", "auto"), ("Linux", "Debug", "untrusted"),
        ):
            with self.subTest(system=system), self.assertRaises(ValueError):
                verifier.build_plan(system, configuration, compiler)
        for configuration, compiler in (("Debug", "auto"), ("Release", "clangcl")):
            with self.subTest(memory_check=configuration), self.assertRaises(ValueError):
                verifier.build_plan("Windows", configuration, compiler, memory_check=True)

    def test_argv_preserves_spaces_and_selects_installed_package(self):
        for system in ("Windows", "Darwin"):
            with self.subTest(system=system), tempfile.TemporaryDirectory(prefix="sdk build test ") as folder:
                root = Path(folder)
                cmake = root / ("cmake.exe" if system == "Windows" else "cmake")
                cmake.touch()
                cmake.with_name("ctest.exe" if system == "Windows" else "ctest").touch()
                with patch.object(verifier.subprocess, "run") as run:
                    verifier.verify(root, verifier.build_plan(system, "Release"), cmake, system)
                self.assertEqual(run.call_count, 7)
                configure_consumer = run.call_args_list[4].args[0]
                self.assertIn(str(root / "tests/package_consumer"), configure_consumer)
                self.assertTrue(any(argument.startswith("-Deyetrack_DIR=")
                                    for argument in configure_consumer))
                self.assertEqual("-DCMAKE_BUILD_TYPE=Release" in configure_consumer, system != "Windows")
                self.assertTrue(all(call.kwargs["check"] for call in run.call_args_list))

    def test_memory_check_has_its_own_build_and_stops_after_the_native_tests(self):
        for system in ("Windows", "Darwin"):
            with self.subTest(system=system), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                cmake = root / "cmake"
                cmake.with_name("ctest.exe" if system == "Windows" else "ctest").touch()
                plan = verifier.build_plan(system, "Release", memory_check=True)
                with patch.object(verifier.subprocess, "run") as run:
                    verifier.verify(root, plan, cmake, system)
                configure, build, test = (call.args[0] for call in run.call_args_list)
                self.assertIn("-DEYETRACK_MEMORY_CHECK=ON", configure)
                folder = str(root / ".build" / f"{plan.preset}-memory-check")
                for command in (configure, build, test):
                    self.assertIn(folder, command)
                self.assertTrue(all(call.kwargs["check"] for call in run.call_args_list))

    def test_missing_tools_do_not_trigger_installation(self):
        with patch.object(verifier.shutil, "which", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "nothing was installed"):
                verifier.discover_cmake("Darwin")

    def test_missing_dependencies_report_the_project_venv_before_building(self):
        with patch.object(verifier.importlib, "import_module", side_effect=[object(), ImportError("missing")]):
            with self.assertRaisesRegex(RuntimeError, r"cv2.*\.venv.*requirements-app.txt"):
                verifier.check_dependencies("Windows")

    def test_windows_needs_qt_or_the_interface_tests_would_be_skipped_unnoticed(self):
        def without_qt(module):
            if module.startswith("PySide6"):
                raise ImportError("missing")

        with patch.object(verifier.importlib, "import_module", side_effect=without_qt):
            with self.assertRaisesRegex(RuntimeError, "PySide6.*requirements-app.txt"):
                verifier.check_dependencies("Windows")
            verifier.check_dependencies("Darwin")


if __name__ == "__main__":
    unittest.main()
