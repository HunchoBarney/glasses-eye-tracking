# The portable Windows app

One ZIP that runs EyeTrack without Python, an installer, admin rights or a download. **It is for private use only.** Redistribution has not been cleared; see the end of this page.

People who receive the ZIP need only [Read Me](Read%20Me.txt), which travels inside it. This page is for whoever builds it.

## Build it

You need Windows x64, a clean checkout of the reviewed `main` commit, the project's Python 3.13 `.venv` with `requirements-app.txt`, Git, and Visual Studio 2022 with the C++ tools and the Windows SDK. Nothing is installed or downloaded.

```powershell
.\.venv\Scripts\python.exe -B tools\package_windows.py .build\EyeTrack.zip
```

- Choose a new, short, local path. An existing file is never replaced.
- Uncommitted or untracked files stop the build, because only committed files ship. The commit is written to `runtime/notices/versions.txt`.
- Build a new ZIP each time. Do not commit or upload one.

## What is inside

| Path | What it is |
|---|---|
| `EyeTrack.exe` | A small launcher ([launcher.cpp](launcher.cpp)) that starts the Python beside it |
| `Read Me.txt` | Help for the person using it |
| `runtime/` | Python, Qt, OpenCV, NumPy, the camera library and EyeTrack itself |
| `runtime/notices/` | Licences found in the parts, and every version |

The Python and Qt files are on fixed lists in [package_windows.py](../package_windows.py). Every file taken from an installed wheel must still match the checksum it was installed with.

Beside each Python file the app can load is a compiled copy (`.pyc`), so that EyeTrack does not compile them at every start. The builder finds these files by running the self-test. A compiled copy holds the hash of its source, and Python compares the two each time it loads one: replace a source file, such as one of PySide6's, and yours is used. EyeTrack itself never writes into its folder.

The app is portable, the wearer's data is not. Setup and fits stay in `%APPDATA%\EyeTrack` on each PC. The packaged app does not read a checkout's `.local` camera file.

## What the build checks

Before the ZIP appears, the builder extracts it to a new folder and runs `EyeTrack.exe --self-test` with temporary data, simulated eyes, no visible window and only Windows' own folder on `PATH`. The app must load all of its parts and open setup and Settings. Then the camera library is taken away, and the app must report a failed start.

This does not test a camera, tracking or a normal desktop session. Before giving someone a build, try it on a clean Windows 11 PC without developer tools:

1. Extract it, open it and go through first setup.
2. Quit and open it again. The saved wearer must return.
3. Move the folder and open it from there. Turn Start with Windows off before moving and on again after.
4. Delete a file from `runtime` and check that the message explains what to do.

Windows N may need the Media Feature Pack. The ZIP is unsigned, so Windows or a company policy may block it. Do not turn protection off.

## Redistribution is not cleared

The notices in the ZIP are not a complete licence kit. Before anyone outside this project gets a copy:

- **Microsoft:** confirm the right to ship the Visual Studio runtime files, and the exact list. No Windows system files are copied.
- **Python, NumPy with OpenBLAS, and OpenCV:** check the notices for the exact versions. OpenCV's FFmpeg video plugin is not included.
- **Qt, PySide6 and Shiboken:** confirm the terms for each part. Use either commercial rights or the open-source duties: licence texts, matching source, and the user's right to replace the libraries. They ship as separate, replaceable files. The commercial notice inside the wheel is not enough.
- **EyeTrack itself:** confirm its own rights, code signing, security updates and how it behaves on a clean PC.

No Pupil Labs code is included.
