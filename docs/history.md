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
- **How much each number in `v9` matters** (22 Dec). Each of 94 numbers was made a fifth smaller and a quarter larger, one at a time. The test pictures were 655 from LPW, 300 simulated ones of this rig and 320 from the older simulation. As it is, `v9` finds 856 pupils in them and picks a wrong place 104 times.

  27 of the numbers changed nothing at all, and another 44 moved the correct finds by fewer than 10. These moved them most:

  | Number | Change | Correct | Wrong place | Why |
  |---|---|---:|---:|---|
  | `iris_ring` | smaller | -733 | -83 | The ring lies inside the pupil |
  | `rim_ring` | larger | -532 | +3 | The ring lies outside the pupil |
  | `minimum_final_fraction` | larger | -158 | -54 | Good fits are refused |
  | `minimum_trial_fraction` | larger | -131 | -44 | Good fits are refused |
  | `minimum_seen_sectors` | larger | -108 | +4 | Partly covered pupils are refused |
  | `supporting`, in pixels | smaller | -40 | -16 | Fewer edge points count |
  | `patch_range` | smaller | -37 | -3 | Real pupils look too bright |
  | `maximum_blocked_sectors` | smaller | -27 | -5 | Partly covered pupils are refused |
  | `patch_range` | larger | +24 | +6 | More of a bright pupil counts, and more that is not one |

  On simulated videos, a larger `full_contrast` or `minimum_quality` also made the tracker miss 110 of the 432 pictures it gets right.

  No change found clearly more pupils without more wrong places, so every number stayed.
- **A lucky oversight in `v9`** (22 Dec). A dark patch that turns up again at other thresholds may keep its first copy and one better one. After the better one has been replaced once, a third copy can still join, which nobody intended. Closing that gap was tried and dropped, because fewer pupils were found (correct / wrong place):

  | Test | As it is | Gap closed |
  |---|---:|---:|
  | LPW, 6,544 pictures | 4556 / 691 | 4393 / 697 |
  | Simulated images of this rig | 237 / 11 | 226 / 13 |
  | Older simulated images | 153 / 23 | 152 / 23 |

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

## The screen fit

- **A bend for the five-dot fit** (23 Dec, simulated only). Straight maps were the largest single cause of error in a simulated setup with a still head. A bend learned from 6,000 simulated wearers was added. Scored on 400 new wearers for each screen, with errors on the dots as large as on real eyes in public videos. Degrees off over the whole screen, straight / bent:

  | Screen | Middle wearer | 19 of 20 stay below | Middle wearer, screen edges | Head sways 3 mm during setup |
  |---|---:|---:|---:|---:|
  | 14-inch laptop | 0.47 / 0.28 | 0.65 / 0.42 | 0.64 / 0.36 | 0.72 / 0.62 |
  | 24 inch | 0.87 / 0.29 | 1.24 / 0.43 | 1.21 / 0.38 | 1.02 / 0.59 |
  | 27 inch | 0.96 / 0.28 | 1.31 / 0.44 | 1.33 / 0.39 | 1.10 / 0.57 |
  | 32 inch | 1.09 / 0.31 | 1.57 / 0.48 | 1.49 / 0.43 | 1.20 / 0.56 |
  | 34-inch ultrawide | 1.43 / 0.49 | 1.92 / 1.30 | 1.90 / 0.71 | 1.51 / 0.83 |

  With a still head nobody was worse off. With a swaying head 3 of the 400 on the laptop were, by up to 0.06 degrees.
- **What the bend does not help** (same wearers, 27 inch, middle wearer):

  | Glasses slipped by | Straight | Bent | Bent, after a short check moved the fit |
  |---|---:|---:|---:|
  | 0.3 mm down | 1.48 | 1.08 | 0.31 |
  | 1.2 mm down | 4.32 | 4.19 | 0.67 |
  | 0.6 mm to the side | 3.38 | 3.48 | 0.32 |
  | 1.2 mm to the side | 6.48 | 6.97 | 0.38 |

  On other simulated wearers a perfect map was 7.0 degrees off for the last row, so this is the slip itself. The straight map's own error hid part of it.
- **Two mistakes that the simulator hid** (23 Dec). It first drew the eye pictures mirrored, and it scored them mirrored too, so everything looked right. With pictures facing the real way, that table was 3.1 degrees off where straight maps were 0.85. The left eye was also once treated as if its nose were on the right eye's side. The bend now uses only facts that do not depend on how a picture is turned, and tests cover both.

## The dot

- **Never disappearing, in simulation:** visible 100% of worn time against 91.3% before. Jitter while looking at one place fell from 12.6 to 5.2 px. Lag while following a moving target rose from 42 to 46 ms.
- **What its motion numbers change** (22 Dec, simulated gaze, 4 seeds at 30 pictures per second). Each of the dot's motion numbers was made a fifth smaller and a quarter larger, one at a time:

  | Movement | Now | With any one number changed |
  |---|---:|---:|
  | Looking at one place, low noise | 1.6 px off | 1.2 to 1.8 px |
  | Looking at one place, high noise | 11.1 px off | 10.0 to 12.4 px |
  | Following a moving target | 9.9 ms behind | 7.9 to 12.3 ms |
  | Following a slow target | 35 ms behind | 28 to 42 ms |

  Most gains had a price: a calmer dot follows later. The few that had none were too small to act on without a wearer, so nothing was changed.
- **Shut eyes can hide the dot, and that stays** (22 Dec, simulated). Nobody sees the dot with both eyes shut, and it returns at the first pupil. A fix would keep it on the screen more often after the glasses come off, which the wearer does see. The dot fades when both cameras have shown no eye for 2 s. A picture without a pupil counts as an eye when it matches the view learned before by 0.6 or more. Parts that changed as the eye moved count less, but only about the last second of movement is remembered. So the match depends on what the wearer did just before:

  | Before the eyes shut | Match of a shut eye, median (lowest) |
  |---|---:|
  | Looked all around, 15 degrees each way | 0.74 (0.25) |
  | The same, then 3 s at one place | 0.47 (0.17) |
  | The same, then 20 s at one place | 0.35 (0.13) |
  | Looked around 4 degrees each way | 0.46 (0.07) |

  These are 24 drawn eyes of six kinds. Heavy lashes match worst. This is why earlier notes disagreed: 0.37 to 0.47 in one, 0.77 to 0.85 after much looking around in another.
- **What a fix would cost** (same drawn eyes, and 17,280 made-up views off the face). None was made:

  | Rule | Shut eyes that both cameras lose | Views off the face taken for an eye, by one camera |
  |---|---:|---:|
  | Now | 53 of 72 | 0.1% |
  | Limit 0.3 | 8 of 72 | 5.4% |
  | Movement remembered 100 times longer | 34 of 72 | 0.1% |
  | Both | 2 of 72 | 5.5% |

  Two cameras were stood in for by two drawings of the same kind of eye. A view taken for an eye leaves the dot on the screen after the glasses are taken off.
- **Open eyes almost never hide the dot** (23 Dec, simulated). Drawn eyes of eight kinds went through the real detector, tracker and glasses-off rule, 15 pictures per second from each of two cameras, after a steady look and after looking around. The kinds include dark irises, heavy lashes, low light and squinting.

  | What the wearer then does | Dot hidden |
  |---|---:|
  | Keeps looking, squints, half-closes the lids or looks 25 degrees down, for 5 s | 0 of 128 |
  | Looks 35 degrees down, for 5 or 15 s | 0 of 64 |
  | Looks 45 degrees down, for 5 or 15 s | 1 of 64 |
  | Leaves only a slit open, for 5 or 15 s | 1 of 64 |

  In both hidden cases the lids covered at least three quarters of the pupil's outline. Drawn again at the cameras' real 30 pictures per second, the first hid the dot again and the second did not. The pupil itself was often missed in the harder cases. What kept the dot was the view, which still matched. No real wearer has been measured.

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
