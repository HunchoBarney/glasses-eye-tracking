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

## How accurate is it for you?

Set EyeTrack up first, quit it from the tray and double-click **Accuracy test.bat**. Wear the glasses and look at 16 dots for about a minute. The result says how far off the gaze was, in degrees and in pixels, and how often there was none.

- **Distance:** sit as you did in setup, hold the start of a tape measure at the middle of the screen and pull it straight to the outer corner of one eye. Read it there. 1 cm wrong at 60 cm makes the degrees about 2% wrong; the pixels stay right.
- **Kind of run:** test right after setup, after a while, after taking the glasses off and on, and with small head movements. The runs are listed side by side.
- **What is counted:** no eye rests exactly on a dot, so even a perfect tracker would not show 0. Near the edges, trust the gaze more than the dot, which never leaves the screen.

The test never changes your screen fit. It saves numbers only, in `%LOCALAPPDATA%\EyeTrack\accuracy`: each result, and the place and size of your pupils in every picture, so that a run can be worked out again without you. To delete them, delete that folder.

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
