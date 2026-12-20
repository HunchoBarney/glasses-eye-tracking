# EyeTrack

## Windows: install or update the tray app

Use 64-bit Python 3.13 and Visual Studio 2022 Build Tools with **Desktop development with C++**, the Windows SDK and CMake 3.25 or newer. In PowerShell, from this checkout:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-app.txt
.\.venv\Scripts\python tools\verify.py --configuration Release
.\EyeTrack.bat
```

For an update, quit EyeTrack from the tray before replacing its DLL. Skip the first command if the project venv already exists. Repeat the install and verification steps after updating the checkout. Do not copy an older DLL into a new checkout. Verification builds `.build/windows-msvc/Release/eyetrack_sdk.dll`, tests the SDK without live cameras, stages the C package under `.build/`, and tests an installed consumer. It does not install software globally. Debug builds use `eyetrack_sdkd.dll`.

If `python` cannot import `cv2` or `PySide6`, check that you used this checkout’s `.venv`, not the system interpreter. To inspect a build without opening any camera:

```powershell
$env:PYTHONPATH = "$PWD\bindings\python"
.\.venv\Scripts\python -m eyetrack_sdk --library .build\windows-msvc\Release\eyetrack_sdk.dll
```

The tray app uses a saved wearer profile. A visible dot is not proof of valid gaze or accuracy. See [DESIGN.md](DESIGN.md) for tracking limitations. Camera diagnostics require an explicit profile; keep camera IDs and recordings private. The separate labelled recording tool is for approved sessions only, outside repositories and synced folders.

### Try small turns and nods (Windows preview)

With a working dot and the confirmed three-camera glasses, open **Settings → Cameras → Align screen**. Sit as you did for the screen fit. The scene camera needs all four dark edges of your main monitor against a lighter background. Follow the dot on the temporary panel. This checks your existing fit; it does not replace it. Later activations check just the center.

The scene camera is off at startup. This preview is for one session, the main monitor and the visual dot only. Jump and Fix offset are disabled. A dashed dot with a large halo is a hold, not current gaze. After losing sight of the display use **Align again**; **Turn off** restores normal head-still tracking. Check fit separately if the glasses slip or a camera arm moves.

Run `.\.venv\Scripts\python tools\head_motion_bench.py` for a repeatable software-only test (no cameras or screenshots).
