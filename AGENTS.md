# EyeTrack: rules and facts for people and agents

EyeTrack is a Windows tray app that shows where the wearer is looking, using small USB cameras on 3D-printed glasses. It is software only: do not plan around new lights, moved cameras or stickers on the screen. A C++ library captures images and finds pupils. A Python package turns pupils into a screen position and draws the dot with Qt.

- [README.md](README.md): install, build and use.
- [DESIGN.md](DESIGN.md): how it works and why.
- [docs/history.md](docs/history.md): past versions, measurements and dead ends. Read it before you retry an old idea.

Keep this file to rules and facts that are true today. Put dated results in `docs/history.md` and test counts in the pull request.

## Hard rules

**Cameras and privacy**

- Never guess which camera sees which eye. Not from the port, the interface ID, the name, the order in the list, or because only one is left. Replugging can give a different eye the same ID. Only the wearer decides, by looking at live pictures.
- After any replug, the wearer confirms the sides again before gaze counts.
- Never open the OBSBOT. It is a normal USB camera and does appear in Windows' device list. Both the app and the C++ library block it; keep both blocks.
- Never save a camera image or video without the owner's consent for that one session. Past consent does not carry over.
- The only approved recorder is `tools/eye_recording`. Recordings stay on this PC, outside every repository and synced folder, and are deleted after use.
- Never commit camera IDs, wearer files, recordings or secrets. `.local/` and `.build/` are ignored for this reason.
- Do not open real cameras unless the task says so. Tests and benches use simulated glasses. `accuracy_test.py`, `capture_check.py` and `eye_recording record` in `tools/` do open real ones.

**Calibration**

- Do not rush the wearer. An earlier version moved on too fast to follow. Every dot gets a full settle, a full collection and a visible "Captured" pause. Nothing ends a dot early.
- Collection starts only after the dot has actually been painted on screen.
- Checks use different dots from training and never change the fit. No gaze is valid until the checks pass.
- One fit per wearer, saved and reused. Do not add a routine recalibration, and never retrain silently from unlabelled gaze.
- A saved fit is worked out again from its dots each time. When a formula or `bend_table.py` changes, mark new fits in the file, as `pictures` does, and leave old ones as they were.

**Gaze and the dot**

- The dot never disappears while the glasses are worn. Show doubt with its style.
- A visible dot is not proof of current gaze. A held dot, stale data, or two eyes that disagree must never become a valid gaze sample or move the pointer.
- Freshness counts from when the eye image arrived, never from when a result was published or drawn.
- Simulated data is always labelled and is never a fallback for missing cameras.

**Dependencies and licences**

- Approved: NumPy, OpenCV and PySide6, at the versions pinned in `requirements*.txt`. Ask before adding anything else.
- Ruff and mypy, pinned in `requirements-dev.txt`, only check the code. The app never imports them and the ZIP never contains them.
- Install them only into the project's `.venv`, never globally. The C++ library uses only the operating system.
- PySide6 is LGPL: keep it unmodified and as separate, replaceable files.
- No Pupil Labs code is used. `pupil-detectors` is LGPL-3.0 in its source although PyPI says MIT, so ask first. The released `pye3d` 0.3.2 is "All Rights Reserved", so it cannot be used.
- The LPW eye dataset is non-commercial (CC BY-NC-SA). Keep it outside the repository.
- The portable ZIP is for private use. Redistribution has not been cleared; see [tools/portable/README.md](tools/portable/README.md).

## Where things are

| Path | What it holds |
|---|---|
| `include/eyetrack/` | The public C interface |
| `src/` | C++: capture on Windows and macOS, pupil detection, fitting |
| `bindings/python/eyetrack_sdk/` | Python: tracking, calibration, saved fits, dot motion. No Qt here |
| `bindings/python/eyetrack_sdk/shell/` | The tray app's windows and drawing |
| `tests/` | C++ and Python tests |
| `tools/` | Build check, packaging, accuracy test, camera diagnostics and benches |

The wearer's data is in `%APPDATA%\EyeTrack`: `settings.json`, the camera profile `cameras.json`, and one file per person in `wearers\`. Errors go to `errors.log`, and the older ones to `errors.log.1`. All of these hold numbers and text only. Never log images, gaze points or a wearer's name. If there is no `cameras.json`, a source checkout falls back to `.local/cameras.windows.json`. Old files must keep loading.

## Build and test

```powershell
.\.venv\Scripts\python tools\verify.py --configuration Release
```

This builds the library, runs every C++ and Python test, installs the C package under `.build/` and builds a small program against it. It installs nothing on the system. CI runs the same command in Debug and Release on Windows, Apple Silicon and Intel Macs. On Windows, `--compiler clangcl` builds with Clang instead, as a second opinion on the C++.

After changing Python, also run `.\.venv\Scripts\python tools\check_code.py`: Ruff and mypy read the code without running it, with the settings in `pyproject.toml`. CI does this on Windows. A one-line ignore names its rule and says why.

After changing C++, also run `.\.venv\Scripts\python tools\verify.py --memory-check`: it runs the C++ and C tests with AddressSanitizer and fails on any memory error. CI does this on Windows.

To run one Python test file after a build:

```powershell
$env:PYTHONPATH = "$PWD\bindings\python"
$env:EYETRACK_LIBRARY = "$PWD\.build\windows-msvc\Release\eyetrack_sdk.dll"
.\.venv\Scripts\python -m unittest discover -s tests\python -p test_tracking.py
```

- Rebuild after changing C++ or updating the checkout. The app refuses a library whose detector or interface version does not match.
- Tests must not touch the real desktop. Use Qt's offscreen mode, a temporary data folder, and fakes for the pointer, shortcuts and Start with Windows.
- Qt tests are skipped where PySide6 is missing, which includes the Mac CI jobs.
- A tool starts with `import sdk_path` and a test of a tool with `import tools_path`; both then find what they need from any folder. A tool that is a folder does the same in its `__main__.py`, and `eyetrack.pyw` finds the package itself. Do not edit the import path anywhere else.
- Files in `tests/python` without `test_` in their name hold the set-up that tests share: `app_rig.py` starts the tray app on simulated glasses, `controller_rig.py` a controller with made-up eyes, `session_rig.py` a screen fit alone.
- App and controller tests run on a clock from `clocks.py` that stands still until the test moves it. Never sleep or wait for real time in them: the app refuses gaze older than 100 ms, so a busy PC would fail the test.
- A bug fix starts with a test that fails without it.

## Facts that surprise people

**The glasses**

- The frame has no lenses. The scene camera is fixed above the bridge; the wearer sees it called the front camera. Each eye camera sits on an adjustable arm below the eye and looks up, so expect tilted pupils, lashes and lower lids.
- Touching an arm or shifting the glasses changes the fit. If both eyes shift together, the software cannot always tell.
- Left and right always mean the wearer's own eyes.
- Mounting on this rig: right eye upright, left eye and scene camera turned 180 degrees. Raw images stay as captured and are turned only when used.

**Camera modes**

- Wide (`detail`) is 640x480 at 30 Hz and is the default. Fast (`fast`) is 320x240 at 120 Hz.
- Fast is a crop, not a smaller copy. The pupil can leave the picture on large eye movements. A fit made in one mode does not apply to the other.
- 120 delivered images per second is not proof of 120 separate exposures.

**Screens**

- A fit covers either the main screen or all screens. Changing the layout, camera, mounting or mode calls for the matching saved fit or a new one. Moving EyeTrack's own windows does not.
- With several screens, some positions fall in the gaps between them. Always convert through the shared display functions.

**The bend of a five-dot fit**

- `tools/screen_bend learn` makes `bend_table.py`. Never edit it by hand.
- Eye pictures are not mirrored: when the wearer looks right, the pupil moves left.

**Head movement**

- Normal tracking assumes a still head. The optional head-movement preview uses the scene camera, lasts one session, covers the main screen and keeps pointer actions off.

**Time and threads**

- Camera drivers' own timestamps are on a different clock from arrival times. Never subtract one from the other.
- Each camera has its own reader thread. Those threads must finish before the camera handles close, and a new session starts only after the old one has closed.
- On Windows, a 1 ms Python wait really takes about 15 ms. Wait for the next image instead of polling.

**Pupil detectors**

- `v9` (C++) is the default. `pure` (Python with OpenCV) is optional: it did better on simulated images of this rig and slightly worse on a public set of real eye videos.
- When you compare detectors, report wrong-place finds next to correct finds. A missed pupil is better than a wrong one.

## Say only what was measured

- Report simulation, real cameras, worn glasses and the installed app separately.
- Passing tests, smooth motion and frame rate are not gaze accuracy. Accuracy on a real wearer has not been established.
- Mac code builds and passes its tests in CI. No Mac camera has been tried, and the tray app is for Windows.
- Report screen error in pixels. Give degrees only from `tools/accuracy_test.py`, which knows the screen's size and distance. Do not claim research grade or equality with another tracker without measuring it.
