# History

What was tried, measured and learned. Nothing here is a rule; the current rules are in [AGENTS.md](../AGENTS.md).

The raw working notes this was cut from are in git: `git show db8a4d7:AGENTS.md`. Dates are as written at the time. Every number below came from one PC and one pair of glasses, or from simulation where it says so. None of them is a measurement of gaze accuracy.

## How the app got here

| When | What changed |
|---|---|
| Early Nov 2026 | C interface, Python bindings, Windows capture, a first pupil detector and a Tk test window |
| 12 Nov | Detector 7 and a tracker that survives short losses |
| 15 Nov | Detector 8 for glare, explicit camera sides, Wide and Fast modes, a browser control page |
| 19 Nov | Detector 9 and saved fits per wearer. The project moved to git |
| 20 Nov | The gaze dot stops disappearing. A tray app replaces the browser page and `live.py`. A second detector, `pure`, is added as an option |
| 20 Dec | Safer pointer actions, recovery of doubtful fits, the portable ZIP, the head-movement preview, the current look, main-screen fits |
| 21 to 22 Dec | The code is rewritten into small named parts. The unused marker code, the 3D eye model and the Tk windows in `desktop.py` and `gaze_dot.py` are deleted, and a local error log is added |

### Designs that were dropped

- **The browser control page and its local web server.** The tray app replaced them.
- **`live.py` and the Tk control window.** Replaced by the browser page, then by the tray app. Old notes about its `--eye-mode`, `--uncalibrated-dot` and `--all-screens` options no longer apply.
- **Uncalibrated "gaze".** Averaging the two pupil positions was once published as a valid sample. It is not gaze and was removed.
- **Head tracking with blinking markers on the screen.** The tray app uses a temporary panel for the first alignment and the screen's own edges after that.
- **A 3D eye model as the source of gaze.** It kept adapting during calibration, so the thing being fitted moved under the fit. Calibration uses pupil position in the image. The model also lacked measured lenses and corneal refraction.
- **Finding the screen by matching screenshots** (GLAS-12, never merged). It failed on plain content and lagged behind scrolling.

## Calibration

- **Pacing.** The first version could advance after 440 ms with Space or 960 ms by itself. The wearer said it was too fast. Each dot now has 1.2 s to settle, 1.2 s of collection and a 0.6 s "Captured" pause.
- **Averages hide jitter.** A target could pass because its median was right while single samples were scattered. The checks now measure the scatter as well.
- **Two screens need the longer fit.** The short fit has three terms per eye and axis, which cannot describe two displays: it failed the training check every time.
- **The first dot is shown again mid-way.** If it lands somewhere else, the glasses moved, and the fit stops early instead of failing at the end.
- **Marker position mattered.** Markers in the corners kept leaving the scene camera's view whenever the head turned to follow a dot.
- **Sources.** Tobii's settle-then-collect sequence and Pupil Labs' advice on separate check targets informed this. No vendor code or model was used.

## Pupil detectors

| Version | Problem it fixed |
|---|---|
| 1 to 2 | Darkest-blob centre was pulled by reflections; replaced by fitting an ellipse to the edge |
| 3 | Shading pulled the search off-centre |
| 4 | A very small pupil in the full picture was mistaken for a flat image. Added refinement from the previous ellipse |
| 5 to 6 | Refinement rejected frames that had just been detected, because its search was always wide |
| 7 | The iris and pupil were merged into one large blob, and the real pupil was then rejected for its size |
| 8 | Bright bands of glare hid the pupil or moved its centre by 10 to 11 px |
| 9 | Sensor noise in one dark pixel rejected real pupils; lids and glare were fitted as if they were pupil edge |

- **`pure` against `v9`, 20 Nov.** Counts are correct / wrong place.

  | Test | `v9` | `pure` |
  |---|---:|---:|
  | Simulated images of this rig, held out | 473 / 16 | 508 / 4 |
  | LPW, real eyes | 3643 / 552 | 3598 / 607 |

  `v9` stayed the default because LPW is the only real footage of the two. Searching a full 640x480 frame took 17 ms with `v9` and 8 ms with `pure`; following a found pupil took about 2 ms with either. `v9` has been made faster since.
- **When both eyes go dark at the same moment, look at the glasses first.** One bad run was the glasses being moved, not the tracker.
- **Do not tune on the wrong pictures.** Two early checks turned out to show a room, not eyes. Their results were thrown away.
- A blink and a jump to a similar dark spot look the same to a single camera. The tracker waits for a second frame, which limits this but does not remove it.

## Cameras

- **Sides were swapped after a replug** (15 Nov). The ID had not changed, but the eye had. This is why the wearer confirms the sides. One eye camera reports a serial number of `SN0001`; the other only reports where it is plugged in.
- **Fast is a crop.** The pupil measured about 90 px across in both modes, so Fast shows less of the eye. In one check the pupil was cut off by the top edge of the picture.
- **Measured delivery, both eyes together:**

  | Mode | Right | Left | Gaps between images |
  |---|---:|---:|---|
  | 640x480 at 30 | 29.27 Hz | 29.26 Hz | median about 32 ms |
  | 320x240 at 120 | 122.80 Hz | 122.96 Hz | bursty, median about 14.5 ms |

  Both eyes refused 640x480 at 60 and 120, and uncompressed 320x240 at 120.
- **Waiting costs time.** `Event.wait(0.001)` took about 15 ms and held the pipeline near 65 Hz. Waiting for the camera's own "new frame" signal removed the limit.
- **The lens question.** On 15 Nov the notes said the eye cameras looked through prescription lenses. The owner's CAD model (20 Nov) shows a frame with no lens, so glare from a lens is not a main concern. The glare fixes stayed.

## The dot

- **Never disappearing, in simulation:** visible 100% of worn time against 91.3% before. Jitter while looking at one place fell from 12.6 to 5.2 px. Lag while following a moving target rose from 42 to 46 ms.
- A fully closed eye can look like no eye at all, so the dot may fade after 2 s with eyes shut. It returns at the first pupil.

## Published work behind the choices

- **Calibration:** [Tobii Pro SDK calibration](https://www.developer.tobiipro.com/commonconcepts/calibration.html), [Tobii calibration validation](https://developer.tobiipro.com/tobiiprosdk/addons.html), [Pupil Core best practices](https://docs.pupil-labs.com/core/best-practices/).
- **Picture rate:** [Andersson, Nyström and Holmqvist (2010)](https://doi.org/10.16910/jemr.3.3.6) on sampling error, and [Leube, Rifai and Wahl (2017)](https://pmc.ncbi.nlm.nih.gov/articles/PMC7141092/), where a 120 Hz tracker found more fast eye movements than a 60 Hz one.
- **The eye sensor:** the [GC0308 data sheet](http://whycan.com/files/members/3/GC0308_Datasheet.pdf) lists 640x480 at up to 30 pictures per second, which matches what the cameras accepted.
- **Glare:** [ElSe](https://arxiv.org/abs/1511.06575) on filtering edges before choosing an ellipse.
- **Camera identity:** Microsoft's [instance ID rules](https://learn.microsoft.com/en-us/windows-hardware/drivers/install/instance-ids).

## Consent already used

These were one-time permissions. All of the files were deleted.

- One still per eye, to see the pupils.
- Four stills, to compare the two camera modes.
- Six stills and two pictures of the app's own window, to see why tracking dropped.

An approved labelled recording was planned for the detector comparison. It had not been made when this was written.

## Reading other people's code

- [JEOresearch/EyeTracker](https://github.com/JEOresearch/EyeTracker) (MIT) was read for ideas; nothing was copied. Its scripts open cameras by number and write video files, so never run them on this rig.
- PyPI's licence field was wrong for both Pupil Labs packages. Read the licence file inside the source package.
- `pure` was written from the published PuRe and PuReST papers.
