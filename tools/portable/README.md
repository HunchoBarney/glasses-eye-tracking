# EyeTrack for Windows — private portable build

**Using the app:** Right-click the trusted EyeTrack ZIP, choose **Extract All**, then double-click **EyeTrack** (eye icon) in the extracted folder. Keep `runtime` beside it. No command prompt, installer, admin rights or Internet connection required. [Read Me](Read%20Me.txt) travels with the app.

Target: Windows 11 x64 with Media Foundation, compatible USB camera drivers, desktop camera permission and a writable user profile. Windows N may need its Media Feature Pack. An unsigned build may be blocked by Windows or organization policy; don't turn off protection. This is a portable **app**, not portable user data. It uses the usual `%APPDATA%\EyeTrack` profiles. It doesn't import a developer checkout's `.local` camera file. Quit older running versions first; if using Start with Windows, turn it off before moving and back on from the new location.

## Maintainer only

On a clean checkout of the reviewed `main` commit, use the existing Windows x64 CPython 3.13 project venv with `requirements-app.txt`, Git, Visual Studio 2022 C++ tools including x64 CRT redist and Windows SDK, and CMake 3.25+. From the repo root, choose a **new**, private local ZIP path:

```powershell
.\.venv\Scripts\python.exe -B tools\package_windows.py .build\EyeTrack.zip
```

The builder compiles a new Release SDK and windowless launcher together, stages selected runtime files from the local Python installation, verified wheel records and tracked SDK modules, and tests a temporary extraction before putting the ZIP at the requested path. Use a short local output path with room for two extracted copies and a build. The builder refuses to run with uncommitted or untracked files, because it packages only what is committed, and it writes the commit into `runtime/notices/versions.txt`. Don't commit, upload or reuse an older build. No package installs or downloads. The normal source launcher and verification workflow remain separate.

The built-in check runs `EyeTrack.exe --self-test` in an isolated folder with only System32 on PATH, temporary app data, Qt offscreen and simulated eyes. It loads the SDK and Windows platform DLL, runs OpenCV and shows setup, then checks a missing SDK is rejected. It doesn't validate an actual Windows session, cameras or tracking. Before release, check on a clean, supported Windows machine without developer tools or installed VC runtimes; test extraction, first setup, saved-wearer return, a blocked/broken copy and moving the folder.

## Redistribution is not cleared

For private local evaluation only. `runtime/notices` includes CPython's license, installed wheel notices and component versions. These are **not** a complete distribution license kit.

- Verify Visual Studio redistribution rights and the exact app-local CRT list. No Windows system DLLs are copied. Check CPython, bundled libraries, NumPy/OpenBLAS, OpenCV and third-party notices for the exact versions. The OpenCV videoio FFmpeg plugin is not bundled.
- Qt Core, Gui, Widgets, Network, platform/style plugins, PySide6 Essentials and Shiboken are separate, replaceable files. Confirm the applicable Qt terms for each component, third-party notices, and either commercial rights or the open-source obligations (including license texts, corresponding source and users' rights to replace/debug the libraries). The installed Qt wheel's commercial notice alone isn't sufficient.
- Confirm application rights, security updates, code signing and clean-PC compatibility before wider use. No Pupil Labs packages are bundled.
