# EyeTrack

EyeTrack shows where you are looking. It runs in the Windows tray, uses the small cameras on a pair of 3D-printed glasses, and draws a dot on the screen. Pictures from the cameras stay in memory and are never saved by the app.

Was EyeTrack sent to you as a ZIP? You do not need this page. Extract it and open **EyeTrack**.

## Install from source

You need 64-bit Python 3.13 and Visual Studio 2022 Build Tools with **Desktop development with C++**. Keep its Windows SDK and CMake options selected. In PowerShell, from this folder:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-app.txt
.\.venv\Scripts\python tools\verify.py --configuration Release
.\EyeTrack.bat
```

The third line builds the camera library and runs all the tests with simulated glasses. It takes a few minutes and installs nothing outside this folder.

**To update:** quit EyeTrack from the tray, get the new source, then run the last three lines again.

**If you change the Python code**, install the two code checkers once and run them. Every pull request runs the same check:

```powershell
.\.venv\Scripts\python -m pip install -r requirements-dev.txt
.\.venv\Scripts\python tools\check_code.py
```

## First use

1. Put the glasses on, plug them in and press **Start**.
2. Close your left eye and pick the picture that shows it closed. If you can't wink, cover the camera under your left eye.
3. Follow the dots until setup closes.

EyeTrack remembers you. Next time it starts tracking without asking anything. It asks for the eye picture again after you unplug the eye cameras, and offers a short check if the glasses seem to have moved.

| Shortcut | What it does |
|---|---|
| Ctrl+Alt+G | Show or hide the dot |
| Ctrl+Alt+J | Jump the pointer to where you look |
| Ctrl+Alt+Space | Correct a dot that sits slightly off: look at the mouse pointer, hold still and press |
| Ctrl+Alt+P | Pause, which closes the cameras, or resume |

A visible dot does not prove that it is accurate. A dashed ring means EyeTrack cannot see your eyes right now, or thinks the glasses have moved, and is holding the last position. If the dashed ring is grey, a camera has stopped or the dot cannot be drawn. The tray says which it is and what to do.

### Small head movements (preview)

Normal tracking expects your head to stay still. To try small turns and nods, right-click the eye near the clock and choose **Head movement preview…**, then **Start preview**, and follow the dots. The front camera needs to see all four dark edges of your main monitor. The preview lasts until you turn it off or quit, and pointer actions are off while it runs.

## If something goes wrong

- **The library is not built, or does not match:** run the `verify.py` line again. Do not copy a DLL from another folder.
- **Python cannot import `cv2` or `PySide6`:** use this folder's `.venv`, not the Python installed on the system.
- **No glasses found:** close other apps that use cameras, and check desktop app access under Windows Settings, Privacy & security, Camera.
- **Anything else:** look in `errors.log` in `%APPDATA%\EyeTrack`. It keeps the details of recent errors, never pictures. File paths and camera IDs are taken out.

## More

- [DESIGN.md](DESIGN.md): how it works, with a diagram.
- [AGENTS.md](AGENTS.md): rules for anyone changing the code.
- [tools/portable/README.md](tools/portable/README.md): making the ZIP.
- [docs/history.md](docs/history.md): earlier versions and measurements.
