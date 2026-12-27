# How EyeTrack works

EyeTrack turns pictures of two eyes into a dot on the screen. This page explains the idea and the reasons behind it. For installing and using the app, see [README.md](README.md). For rules, see [AGENTS.md](AGENTS.md).

## From camera to dot

```mermaid
flowchart TD
    R[Right eye camera] --> RP[Find and follow the pupil]
    L[Left eye camera] --> LP[Find and follow the pupil]
    RP --> M[Turn each pupil position<br/>into a point on the screen]
    LP --> M
    F[(Saved screen fit)] --> M
    M --> C{Fresh, and<br/>do the eyes agree?}
    C -->|yes| G[Valid gaze sample]
    C -->|no| I[Invalid sample, with a reason]
    G --> P[Pointer actions]
    M --> D[Dot: where to draw it<br/>and how sure to look]
    D --> S[Dot on screen]
    W[Front camera<br/>optional preview] -.-> H[Correct for small<br/>head movements]
    H -.-> M
```

1. **Capture.** The C++ library reads each eye camera on its own thread and keeps only the newest picture. A slow reader skips pictures instead of falling behind.
2. **Find the pupil.** The first search covers the whole picture. After that it looks near the last position and measures the pupil again in every new picture. If the pupil is not visible, the result says so; it never repeats the old position.
3. **Map to the screen.** The saved screen fit gives each eye its own formula from pupil position to screen position.
4. **Check.** A sample is valid only if it is recent and, when both eyes are visible, they point to nearly the same place. One visible eye is enough.
5. **Show.** The dot is drawn separately from the sample. It can stay on screen, with a different look, while the sample is invalid.

## How the pupil is found

The C++ library measures the pupil in one picture. [detector.hpp](src/pupil/detector.hpp) lists its stages and says where their numbers come from:

1. Find the reflections. A picture without contrast is left out.
2. Collect dark patches of many sizes, and keep the eight most promising.
3. Fit an ellipse to the outline of each patch. Parts of the outline that run along an eyelid or a band of glare do not count.
4. Trace the edge around each ellipse, fit it again, and give it a quality from 0 to 1. A pupil that is mostly hidden is reported as missing, because a wrong position is worse than none.

`PupilTracker` follows one eye from picture to picture:

| State | What happens in the next picture |
|---|---|
| No pupil yet, or lost | Search. The searched area grows from the last position to the whole picture |
| Found once | Measure it again at the same place. Only then does it count |
| Tracking | Measure it near the last position. If it moved further, look for a pupil of the same size |

A pupil that is missed while tracking may still be picked up at the old place for 100 ms. The result says it is missing meanwhile.

## Three different things

People mix these up, so the code and the app keep them apart:

- **The pupil was found** in the camera picture.
- **The screen fit was checked** against dots it had not seen.
- **The dot is visible.** This alone does not mean the gaze is current or accurate.

## The screen fit

The wearer looks at a series of dots. Some dots build the formula and different dots check it. If the checks fail, no fit is saved.

One screen takes ten dots and roughly 40 seconds:

| Dots | Purpose |
|---:|---|
| 5 | Build the formula |
| 1 | The first dot again, to notice if the glasses moved |
| 4 | Check the result |

Every dot has the same rhythm: 1.2 seconds to settle, 1.2 seconds to collect, 0.6 seconds of "Captured". Collection starts only once the dot is really on screen. If the pupils cannot be followed, the dot waits longer or is shown again; it never moves on early. The pace is deliberately calm, because a faster version was hard to follow.

Fitting all screens takes more dots, because a formula built from five cannot describe two displays.

With one screen, each eye's formula has two parts:

1. **A straight one**, worked out from the five dots alone. It is a little off between the dots and past them, because an eye that turns in front of a tilted camera does not move its pupil in proportion.
2. **A bend** on top of it. Five dots are too few to measure that, but its shape follows from what all eyes have in common. Seven facts from the dots look it up in a table: how far the pupil moves across and down, the angle between those moves, and how the dots miss a straight line. They stay the same when a picture is turned or mirrored.

[tools/screen_bend](tools/screen_bend/__main__.py) made the table from simulated eyes. The bend is left out when it could do harm:

- On a screen that looks small, the bend is small too, and ordinary errors on the dots would outweigh it. It fades as the pupils move less.
- When the facts are unlike those of the simulated eyes, for example after a badly measured dot, it fades to nothing. Both eyes always use the same share, because their errors partly cancel and bending one alone would undo that.

The check dots only test the result. They never change it or choose between the two. A bent formula answers for exactly the same pupils as a straight one, so nothing is guessed further past the screen's edge than before.

A fit saved by an older version keeps the straight formulas it was checked with, until the next setup. A new fit also works in older versions, which use its straight part.

The fit is saved with what it depends on: which camera is which eye, how each is mounted, the camera mode and the screens. When the same setup comes back, the fit is used at once with nothing to do. Windows sometimes gives a screen another name, for example after a restart or a new cable. The fit is still used then, but only if every screen has the same place and size and is known to be the same monitor model. If Windows cannot say which model it is, EyeTrack asks for a new fit, because the same number of pixels on a larger monitor would put the dot in the wrong place. If both eyes keep disagreeing, the glasses have probably moved. The fit is then marked as doubtful and gives no valid gaze until it passes a check, which is shorter when the shift is small.

## The dot

The dot must not vanish while the glasses are on, so it changes its look instead:

| Situation | What the wearer sees |
|---|---|
| Both eyes tracked | A ring with a soft halo. A wider halo means less certainty |
| One eye tracked | The same ring with a slightly wider halo |
| The eyes disagree | The halo grows with the disagreement |
| A blink | No change |
| Eyes lost | The ring turns dashed and stays put while the halo grows |
| The fit is doubtful | The ring is dashed and waits, with the widest halo, until the fit is checked. While the eyes still disagree, it follows them as a guess |
| Looking past the screen | The dot waits at the nearest edge, fainter, with a small pointer outwards |
| Camera problem, or the dot cannot be redrawn | A grey dashed ring at the last position |
| Glasses off | The dot fades out, and returns when an eye is seen. Eyes shut for more than 2 s can look the same |

Smoothing keeps the dot still while the eye rests and lets it follow at once when the eye really moves. A big jump needs a second picture to confirm it, so one bad measurement does not throw the dot across the screen.

Pointer actions are stricter than the dot. They need a fresh valid sample from a trusted fit, and they stay off during a held dot, a doubtful fit or the head-movement preview.

## Head movement preview

Normal tracking assumes the head stays where it was during the fit. The optional preview allows small turns and nods on the main screen.

- At the start, a temporary panel with four printed codes shows the front camera where the screen is. The wearer looks at a few dots to confirm the existing fit still holds.
- After that, EyeTrack follows the four outer edges of the monitor. It ignores what is on the screen. One hidden edge can be bridged briefly; losing more than that asks the wearer to line up again.
- Each eye picture is matched to a front-camera picture taken at almost the same time. The gaze point is then moved by however much the screen appears to have moved.

It is a flat approximation, not a 3D model of the head. It works best near the original seat. If both eye cameras slip together, it cannot tell that from an eye movement, which is one reason pointer actions stay off.

## Which camera is which eye

Windows identifies a USB connection, not a physical camera. After replugging, the same ID can belong to the other eye. EyeTrack therefore asks the wearer to close the left eye and pick the picture that shows it closed. It asks again after an eye camera is reconnected.

## Two camera modes

| | Wide | Fast |
|---|---|---|
| Picture | 640x480 | 320x240 |
| Rate | 30 per second | 120 per second |
| View | The whole eye area | A crop; the pupil can leave it |

Wide is the default because a pupil that is out of view cannot be tracked at any rate. At 30 pictures per second, very fast eye movements are only seen every 33 ms, and no smoothing can bring back what happened in between.

## When something fails

The code that finds a fault gives it a fixed code, such as "camera busy", and the tray chooses the words and the one action that helps. The app never searches its own messages to learn what happened.

A file that Windows will not open for a moment does not count as a missing one. EyeTrack waits for it instead of saving the defaults over the wearer's settings. It also keeps trying to write a fit that could not be saved.

Unexpected errors also go to a small log on this PC, `errors.log`. It holds no pictures, and file paths and camera IDs are removed before anything is written.

## Look and wording

The app follows the look of the Nothing Headphone (1) page in Nothing's own app: black or off-white surfaces, stacked rounded groups, one red signal colour and a dot-matrix wordmark. Dark is the default; Light and System are in General. All drawings are original. Colour is never the only sign of a problem, and every message says what to do next.

## Who does what in the engine

The engine is the part of the Python package without windows. Each part has one job:

| Part | Job |
|---|---|
| `TrackingRuntime` | Runs the threads: one reads each eye camera, one turns pupils into gaze |
| `CalibrationSession` | Takes one screen fit through its phases: building, checking, then live or failed |
| `FitDots` | Shows one dot after another, and waits until the eyes rest on it |
| `Hold` | The pictures collected on one dot, and whether they are good enough |
| `LiveGaze` | One gaze point from each new pair of pupils, or the reason there is none |
| `CameraSession` | Opens the cameras, reconnects them and closes them without blocking the app |
| `ScreenFit` | Takes the wearer's fit through its states: looking for a saved one, none, in use, in doubt or following dots. Decides what goes to disk |
| `BentMap` | One eye's formula from a five-dot fit: the straight map and its bend |
| `CalibrationStore` | One wearer's file of fits. It keeps where the pupils were on each dot, and the formulas are worked out again from that |
| `DotPresenter` | Where the gaze dot is and how it looks, from what each eye sees |
| `DotMotion` | Lets the dot rest, follow the eyes or jump with them |
| `DesktopOutput` | Draws the fit dots and the gaze dot, and decides whether the pointer may act |
| `HeadPreview` | Starts the head-movement preview on the fit in use, checks the screen for it and ends it |
| `AppController` | Holds these parts for the windows, carries out the wearer's actions and publishes the state |

One lock guards everything the threads share. [shared_tracking.py](bindings/python/eyetrack_sdk/shared_tracking.py) lists what that is and who may change it. Nothing may wait for a disk, a camera or a window while holding it, because the eyes would not be followed meanwhile.

## Who does what in the tray app

The tray app is everything in `shell/`, plus the steps of setup and the words of the tray. The windows ask `AppController` and the parts it holds. They never use the runtime itself or take its lock. [app_state.py](bindings/python/eyetrack_sdk/app_state.py) describes the state it publishes for them.

| Part | Job |
|---|---|
| `TrayApp` | Puts the parts together, ticks them, runs the commands and opens the windows |
| `SetupFlow` | Holds the state of setup and decides which step comes next. Nothing else changes that state, and it knows no windows |
| `SetupHost` | What setup may ask of the app: cameras, eye sides, pictures and the dots |
| `SetupWindow`, `SettingsWindow` | Turn the pages. Each page is a class of its own |
| `tray_status` | Turns the situation into one message and at most one fix |
| `Wearers` | Who is selected, and the person being added until their fit passes |
| `Cameras`, `CameraMode` | The saved pair and its sessions, and the way back to the mode a fit was made in |
| `Reconnect` | Gets the eye cameras back after a fault, without the wearer |
| `Preferences`, `Shortcuts` | Put a changed setting to work at once |
| `ScreenFitRun`, `HeadMovement`, `PointerActions` | Run the dots, the preview and the pointer actions |
| `Notices`, `Readings` | The messages above the tray, and the numbers in Settings |

## The accuracy test

`tools/accuracy_test.py` measures how far off the gaze is on the worn glasses. It opens the cameras, finds the saved fit and works out the dot with the app's own parts, so it measures what the app really exports and draws.

- **Other dots.** None of its 16 dots makes or checks a fit. They have the rhythm of setup.
- **No second try.** Setup shows a dot again when the eyes were lost. The test does not, because leaving out bad moments would flatter the result. Time without gaze is reported beside the error.
- **The fit is only read.** Eyes that disagree would make the app doubt the fit and write that down. The test goes on, and says that the app would have stopped.
- **No gaze dot.** The wearer would look at it instead of at the test dot. It is worked out but not shown.
- **Runs can be replayed.** Each saved run holds the pupil found in every eye picture, when each dot was painted and measured, and the fit with its training rows. Another formula can be tried on them without the wearer. `Replay` in `tools/accuracy/results.py` lists the values and their units.
- **Degrees.** Each error is the angle between two lines from the eyes, which are taken to be straight in front of the middle of the screen. The screen's size comes from the monitor's own record. If that is missing or cannot be right, the wearer measures it.

## What is not proven

- Accuracy on a real wearer has not been measured. Simulation shows how the software behaves, not how well it sees. `Accuracy test.bat` measures it: see below.
- The time from an eye movement to the dot is unknown. Arrival time is measured; exposure time is not.
- Camera capture has not been tried on a Mac, and the tray app is for Windows.

Earlier versions, camera measurements and the published work behind these choices are in [docs/history.md](docs/history.md).
