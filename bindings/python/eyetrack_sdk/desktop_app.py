"""Desktop host: native markers, one local UI server, and an owned browser window."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import webbrowser

from .app_controller import AppController
from .desktop import CornerFiducials, DesktopMarker, GazeDotMarker, configure_dpi, displays
from .local_ui import LocalUiServer
from .presentation import ReferencePresenter


class BrowserWindow:
    def __init__(self, url):
        self.process = None
        self._profile = None
        candidates = []
        if sys.platform == "win32":
            for base in (os.environ.get("PROGRAMFILES(X86)"), os.environ.get("PROGRAMFILES")):
                if base:
                    candidates.extend(Path(base) / relative for relative in (
                        "Microsoft/Edge/Application/msedge.exe", "Google/Chrome/Application/chrome.exe"))
        elif sys.platform == "darwin":
            candidates.append(Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"))
        else:
            candidates.extend(Path(path) for name in ("chromium", "chromium-browser", "google-chrome")
                              if (path := shutil.which(name)))
        executable = next((path for path in candidates if path.is_file()), None)
        self._exe_name = None
        if executable:
            self._profile = tempfile.TemporaryDirectory(prefix="eyetrack-ui-", ignore_cleanup_errors=True)
            self._exe_name = executable.name
            try:
                self.process = subprocess.Popen([
                    str(executable), f"--app={url}", f"--user-data-dir={self._profile.name}",
                    "--no-first-run", "--no-default-browser-check", "--disable-background-mode",
                    "--disable-extensions", "--disable-sync", "--window-size=1120,800",
                ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except OSError:
                self._profile.cleanup()
                self._profile = None
        if self.process is None and not webbrowser.open(url):
            raise RuntimeError("Could not open the local desktop controls in an installed browser")

    def _terminate_instance(self):
        """Chromium may hand the real window to a separate browser process and
        exit its own launcher; the instance is identified by our unique profile."""
        if self._profile is None or self._exe_name is None or sys.platform != "win32":
            return
        script = (
            f"Get-CimInstance Win32_Process -Filter \"name='{self._exe_name}'\" | "
            f"Where-Object {{ $_.CommandLine -like '*{self._profile.name}*' }} | "
            "ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }")
        try:
            subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except (OSError, subprocess.SubprocessError):
            pass

    def close(self):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
        self._terminate_instance()
        if self._profile is not None:
            self._profile.cleanup()


class DesktopApp:
    def __init__(self, runtime_factory, *, all_screens=False, auto_close_seconds=None,
                 open_browser=True, uncalibrated_dot=False, camera_settings=None, calibration_store=None):
        import tkinter as tk

        configure_dpi()
        self.root = tk.Tk()
        self.root.withdraw()
        self.root.title("EyeTrack - Desktop host")
        self.root.report_callback_exception = self._callback_error
        self.browser = self.server = None
        self.target_marker = self.dot_marker = self.fiducials = None
        self.ui_error = None
        self._closing = False
        self._last_displays = 0.0
        self.controller = None
        try:
            marker_error = None
            try:
                self.target_marker = DesktopMarker(self.root, size=128)
                self.dot_marker = GazeDotMarker(self.root)
                self.fiducials = CornerFiducials(self.root)
            except (OSError, RuntimeError, ValueError) as error:
                marker_error = str(error)
                for marker in (self.target_marker, self.dot_marker, self.fiducials):
                    if marker:
                        marker.close()
                self.target_marker = self.dot_marker = self.fiducials = None
            reference = ReferencePresenter(self.root, self.target_marker) if self.target_marker else None
            self.controller = AppController(runtime_factory, reference=reference,
                                            dot_marker=self.dot_marker, fiducials=self.fiducials,
                                            all_screens=all_screens, camera_settings=camera_settings,
                                            calibration_store=calibration_store)
            self.controller.overlay_error = marker_error
            self.controller.update_displays(displays(self.root))
            self.controller.start()
            if uncalibrated_dot:
                self.controller.output_mode = "right_motion"
                self.controller.output_enabled = True
            self.server = LocalUiServer(self.controller)
            self.server.start()
            if open_browser:
                self.browser = BrowserWindow(self.server.launch_url)
            if auto_close_seconds is not None:
                self.root.after(round(auto_close_seconds * 1000), self.request_close)
            self.root.after(0, self._tick)
        except BaseException:
            self.close()
            raise

    def _callback_error(self, exception_type, value, traceback):
        self.ui_error = f"{exception_type.__name__}: {value}"
        try:
            self.request_close()
        finally:
            # A failed tick has not scheduled its successor. Leave mainloop so
            # run() can join the runtime and close the server/browser in finally.
            self.root.quit()

    def request_close(self):
        if self._closing:
            return
        self._closing = True
        if self.controller is not None:
            self.controller.wants_quit = True
            self.controller.stop()

    def _tick(self):
        if self.server is not None:
            if self.server.client_never_connected:
                self.ui_error = ("The controls window did not connect. "
                                 "Check that a browser window opened, then relaunch EyeTrack.")
                self.request_close()
            elif self.server.client_closed or self.server.client_stale:
                self.request_close()
        if time.monotonic() - self._last_displays >= 2:
            self._last_displays = time.monotonic()
            try:
                self.controller.update_displays(displays(self.root))
            except OSError:
                # Monitor hot-plug, dock, or GPU reset can transiently fail
                # enumeration; keep the last known layout instead of exiting.
                pass
        self.controller.tick()
        if self.controller.wants_quit and self.controller.stopped:
            self.root.quit()
            return
        self.root.after(16, self._tick)

    def close(self):
        if self.controller is not None:
            self.controller.close()
        if self.server is not None:
            self.server.close()
            self.server = None
        if self.browser is not None:
            self.browser.close()
            self.browser = None
        for name in ("target_marker", "dot_marker", "fiducials"):
            marker = getattr(self, name)
            if marker:
                marker.close()
                setattr(self, name, None)
        self.root.destroy()

    def run(self):
        try:
            self.root.mainloop()
        except KeyboardInterrupt:
            pass
        finally:
            final = json.loads(self.controller.state_bytes())
            self.close()
            print(json.dumps({
                "interface": "desktop", "ui_error": self.ui_error,
                "overlay_error": final.get("overlay_error"),
                "camera_error": final.get("connection", {}).get("error"),
                "calibration_stage": final.get("calibration", {}).get("stage"),
                "performance": final.get("cameras"), "footage_saved": False,
            }), flush=True)
        if self.ui_error:
            raise RuntimeError(self.ui_error)
