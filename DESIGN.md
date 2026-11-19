# Live eye-tracking controls

## Desktop interface

The desktop interface replaces the old Tk control panel with an Apple-inspired
local browser app. It preserves the SDK, capture adapters, detector, calibration
FSM, and native marker contracts. No software was installed or Apple assets copied.
Existing Edge/Chrome, Python Playwright/Chromium, and Pillow are available for
development checks; Qt/PySide/PyQt/webview are absent. No image-generation
integration is configured. Judge the visual result from rendered app screenshots.

The interface uses native system typography, off-white surfaces, a restrained blue
accent, a compact sidebar, large eye views, and progressive disclosure. Setup,
Live view, and Diagnostics are separate views. Never draw fake macOS window
buttons on Windows. Show connection, pupil detection, checked mapping, and actual
dot output as separate states. No fabricated eye images, confidence percentages,
accuracy scores, or connected-device claims in production.

Implemented boundaries:

- `runtime.py` owns `TrackingRuntime` and its small capture helpers;
  `live.py` retains the CLI and compatibility export. Keep the lock around every session mutation/read,
  native capture ownership, join-before-close, latest-frame mailbox, and generation
  rejection. Reconnect constructs a new runtime only after the previous one closes.
- A presenter owns native reference/dot windows on the Tk thread. Preserve
  movement-before-ack, acknowledged captured feedback, and stale-token rejection.
  Browser polling/animation must never acknowledge a calibration target.
- An app controller owns display choice, output settings, truthful readiness,
  connection lifecycle, and command serialization. HTTP threads send bounded
  commands through a queue; they never call Tk or mutate the FSM directly.
- A standard-library loopback transport serves whitelisted static assets and
  authenticated status/frame/command endpoints. Bind only `127.0.0.1`; require an
  unpredictable session token for every data/control endpoint, check origin/host,
  reject oversized/unknown commands, and avoid file serving or directory listing.
  A runtime generation identifies every state/command/frame so old requests cannot
  affect a reconnected session. Sensitive responses use `Cache-Control: no-store`.
- `web/`: plain HTML/CSS/JavaScript with no frontend framework or downloaded fonts.
  Decode/render the latest preview only, never queue images. Each preview response
  bundles pixels, ellipse, ROI, dimensions, orientation-derived geometry, sequence,
  generation, and age from one immutable preview tuple. Preserve stale-marker
  removal and reject stale-frame ROI correction requests.

The browser opens as an app window using the installed browser; native Tk is used
only for the transparent desktop markers. Closing/quitting the app must release
the cameras and its owned resources. Hidden/minimized controls must not pause
native calibration timing or fabricate a fresh dot. No recording or image files
are produced by the runtime.

UI actions: start/stop/reconnect cameras; select display; choose 5/9 points and
automatic/manual pacing; start/pause/resume/cancel/collect calibration; correct an
eye's pupil proposal from its displayed frame; toggle the desktop dot; select
explicitly labelled eye-motion preview; inspect diagnostics. Preserve keyboard
navigation, visible focus, reduced motion, legible light/dark themes, and a useful
small-laptop layout. Keep screen calibration gated by actual fresh binocular
readiness, not just a connected-camera badge.

An independent read-only audit confirmed the highest-risk seams: runtime locking,
join-before-reopen, immutable same-frame preview metadata, stale click rejection,
Tk-thread-only marker calls, and marker-driven acknowledgement. Preserve or port
all existing calibration/worker/presenter regressions; test the actual new
controller/transport and browser interactions rather than retaining obsolete UI
tests as evidence for the replacement.

The browser renders controls and images; it does not own tracking time, gaze
validity or reference presentation. It runs an owned app window with a temporary
profile. No full-desktop backing window is created.

Verification of this implementation:

- Independent tests: 202 Python tests, with previous UI regressions ported to
  the replacement. They caught stale-reset previews, incorrect connected states,
  monitor-gap visibility, non-atomic settings and two shutdown/reconnect races.
- MSVC Debug and Release: 36 CTest entries and installed C consumer passed.
- Browser + Tk with explicitly synthetic input: automatic/manual pacing, cancel,
  pause/resume, reload, validation-to-dot, stale-eye suppression, stop/start
  invalidation, light/dark themes and a 900×640 viewport passed. The 5+4 sequence
  with pause/reload took 34.05 seconds; no JavaScript errors.
- Real-camera smoke: both eyes around 29 Hz, both browser preview streams active,
  no camera/UI errors, world unopened, zero pre-calibration dot output. Closing
  the browser released cameras and removed its temporary profile. No pupil lock
  occurred during this check; it is not accuracy evidence.

## Audit and decisions

- The previous all-screen window covered the desktop. Replace it with normal
  compact controls, an 88×88 dot, and a more readable 128×128 calibration marker.
  On Windows the markers are click-through, do not activate, and use absolute
  display coordinates. Negative monitor origins and gaps are handled explicitly.
- Averaging pupil-image coordinates was incorrectly emitted as valid,
  calibration-free screen gaze. Motion preview is now UI-only, selectable per
  eye, with its own visible label and freshness checks. It never enters the
  SDK gaze stream.
- The old calibration always used 9 training and 5 validation points, double
  counted progress, could retry indefinitely, and could change its 3D feature
  basis during acquisition. The screen workflow now uses fixed pupil-coordinate
  features. The adapting 3D model remains an independent diagnostic.
- Quick setup uses 5 training points with a three-term affine mapping and 4
  disjoint checks. Detailed setup retains the native 9-point quadratic mapping
  and 5 checks. The quick mode is an engineering option, not a claim of Tobii
  performance on these cameras. Both retain the existing quality, freshness,
  binocular disagreement, held-out discrepancy, and scatter gates.
- Collection starts only after the UI acknowledges the stationary target.
  The reference moves over 350 ms, then shrinks during a full 1.2-second settle.
  Acquisition lasts 1.2 seconds with no sample-count early exit. A successful
  target stays in place for a 600 ms "Captured" cue, timed from its UI
  acknowledgement. Only the reference marker is animated; gaze is not smoothed.
  The sequence begins with a 2.4-second countdown and introduces the independent
  checks separately for 1.8 seconds. Targets follow the perimeter instead of
  repeatedly jumping between opposite corners.
- "Relaxed auto" progresses automatically. "Press Space" waits for the participant
  at each target. Space/Capture cannot bypass presentation or minimum settling.
  Keyboard repeats cannot start subsequent points. Pause/Resume preserves
  completed points, including a point paused during its confirmation cue.
  Tracking loss waits, then pauses. Three failed acquisition attempts pause on
  that point. Independent checks are never used to refit.
- Accepted holds need at least 12 new binocular pairs spanning at least 800 ms
  and supported input within 100 ms of the capture deadline. A short burst followed
  by stale/missing input cannot complete a hold. Training-fit failures stay visible
  with a reason instead of being silently reset to the alignment screen.
- Moving the controls does not change the calibrated screen. Selecting another
  display or changing display geometry invalidates its mapping. A checked mapping
  applies to the selected display; motion preview can span the desktop.
- Pupil acquisition runs off the UI thread. 3D fitting is limited to 6 Hz while
  current ellipses still produce current-frame predictions. Previews stay bounded
  at 30 Hz, and status updates at 5 Hz. No held or predicted gaze dot.

## Published sources reviewed

1. [Tobii Pro SDK: calibration](https://www.developer.tobiipro.com/commonconcepts/calibration.html)
   describes a settling/shrinking marker, typical 2/5/9-point layouts, and
   recollecting points with poor data. Its point counts assume Tobii's underlying
   tracker; they cannot be used with our quadratic fit unchanged.
2. [Tobii: calibration validation](https://developer.tobiipro.com/tobiiprosdk/addons.html)
   separates new validation stimuli from model fitting and reports accuracy and
   precision relative to expected fixation positions.
3. [Pupil Core: best practices](https://docs.pupil-labs.com/core/best-practices/)
   recommends robust pupil detection before calibration, representative viewing
   geometry, disjoint validation targets, and checks for headset slippage.
   [Screen-marker choreography](https://docs.pupil-labs.com/core/software/pupil-capture/#choreographies)
   explicitly supports adjusting marker size and sample duration when participants
   have trouble following the markers. Our durations above are an adaptation for
   this rig and the user's pacing feedback, not a claim of identical vendor timing.
4. [Pupil Labs: pye3d](https://docs.pupil-labs.com/core/developer/pye3d/)
   describes distinct eye-model time scales and explicit corneal-refraction
   correction. Our experimental model does not yet implement that complete system.
5. [Neon: data streams](https://docs.pupil-labs.com/neon/data-collection/data-streams/)
   and [calibration-free operation](https://pupil-labs.com/blog/calibration-free-eye-tracking)
   describe trained gaze estimation in scene-camera coordinates. This does not
   provide a drop-in, calibration-free desktop estimator for arbitrary GC0308
   mounting geometry.

Only published descriptions inform these changes. No proprietary binaries,
model weights, vendor code, or new dependencies were installed or copied.

## Camera identity and sampling rate — 2026-11-15

Windows interface IDs can encode a USB connection rather than a unique physical
camera. Matching an old ID, or assigning the only remaining camera, does not
establish eye laterality. On this rig one eye's USB parent reports `SN0001`; the
other has a location-derived parent. Neither the camera name nor the order of
enumeration is used to assign an eye. See Microsoft's
[instance-ID contract](https://learn.microsoft.com/en-us/windows-hardware/drivers/install/instance-ids).

The desktop now provides explicit camera selection, Swap eyes, and confirmation
from fresh previews. Left/right mean the wearer's eyes. Changing a source keeps
the mounting orientation attached to its eye role, moves known intrinsics with
their sensor, and clears calibration. Unknown replacement sensors have no assumed
intrinsics. Reconnect reloads the saved profile and joins old workers before
opening new handles; source selection is restricted to configured hardware
families so unrelated webcams are never substituted.

`camera_settings.py` stores confirmation beside the profile in a bounded settings
JSON. It binds confirmation to the profile contents and both eyes' Windows PnP
last-arrival timestamps, queried through Configuration Manager. A replug at the
same interface ID therefore still requires another check. The runtime checks for
connection changes every 500 ms and before calibration/confirmation, clears the
map on a change, and blocks calibrated output until the sides are confirmed.
Previews remain available for checking the assignment. Unknown arrival metadata
requires confirmation in each new app camera session. Browser reload and changing
capture mode alone do not invalidate a confirmed, unchanged connection.

Sampling-rate decisions use these sources:

- [Andersson, Nyström & Holmqvist (2010)](https://doi.org/10.16910/jemr.3.3.6)
  model the temporal uncertainty caused by sampling frequency. The required rate
  depends on the event and effect size; low-rate data are not universally useless.
- [Leube, Rifai & Wahl (2017)](https://pmc.ncbi.nlm.nih.gov/articles/PMC7141092/)
  compared mobile 60/120 Hz trackers with a 1000 Hz reference during reading.
  The 120 Hz tracker detected more saccades and estimated their duration better.
  That supports preferring a genuinely usable high-rate eye stream for fast
  movements; it does not validate our cameras or algorithms.
- [Tobii's sampling-frequency guidance](https://connect.tobii.com/s/article/eye-tracker-sampling-frequency?language=en_US)
  distinguishes latency and duration uncertainty. At 30 Hz an interval is 33.3 ms;
  at 120 Hz it is 8.3 ms. A display animation cannot recover missing eye samples.
- [Neon's documented streams](https://docs.pupil-labs.com/neon/data-collection/data-streams/)
  use hardware-synchronized 200 Hz eye cameras and a separate 30 Hz scene camera.
  The scene rate is not the expected rate for eye movement measurements.
- The [GC0308 sensor datasheet](http://whycan.com/files/members/3/GC0308_Datasheet.pdf)
  specifies VGA at up to 30 fps at 24 MHz. A
  [GC0308 module datasheet](https://www.iadiy.com/image/catalog/IADIY/products/camera-module/camera-modules-datasheet/small-usb-camera-module-CM03M120M5S.pdf)
  documents 320×240 monochrome at 120 fps. Module-specific formats and coverage
  must still be measured on the actual rig.

Actual Windows SDK checks on both configured eyes, six seconds per mode with
independent capture readers, no footage saved:

| Requested MJPEG mode | Right host delivery | Left host delivery | Receipt-gap observations |
| --- | --- | --- | --- |
| 640×480 / 30 fps | 29.27 Hz | 29.26 Hz | Median ~32 ms; 95th percentile ~48 ms |
| 320×240 / 120 fps | 122.80 Hz | 122.96 Hz | Bursty; median ~14.5 ms despite ~8.1 ms mean |

Both runs had zero SDK skips/errors and zero exactly identical adjacent buffers.
This does **not** prove unique exposures, synchronization, exposure duration, or
photon-to-gaze latency. Both eyes rejected 640×480 MJPEG at 60/120 fps and 320×240
YUYV at 120 fps. These tests do not establish every available camera mode.

An additional eight-second Fast runtime check, including the world stream,
reported ~122/123 processed frames/s in its final rolling window, with 42/27
consumer skips over the run and no camera error. The Windows connection stamps
were available and the unconfirmed-assignment calibration gate rejected setup as
intended. Processing throughput is not a count of validated gaze samples.

Setup exposes Wide and Fast capture choices and saves the selection. Diagnostics
separates negotiated resolution/rate, host capture delivery, processing, and input
age. Wide remains the default because earlier worn-eye checks found that Fast
crops the view and can lose the pupil at large eye rotations. Fast is appropriate
only when the mounted pupil stays visible through the needed gaze range.
Interpolation is not a substitute for measured samples. For dependable high-rate
research, verify coverage, timing, held-out gaze error, noise, and data loss; a
different eye sensor/lens may be necessary to obtain high rate with wide coverage.

Verification for this change: 238 Python tests and 386 subtests passed. A real
loopback browser check with explicitly SIMULATED images exercised confirmation,
reload, swap, mode restart, diagnostics, and explicit reassignments at 1120×800
light and 900×640 dark layouts, with zero JavaScript errors. No camera imagery
was saved. This is Windows software/capture verification, not wearer accuracy or
macOS verification.

## Prescription lenses and intermittent detection — 2026-11-15

The wearer confirmed that both eye cameras look **through** their prescription
lenses. This adds reflections and refraction to the camera path. The preferred
mount puts the eye-camera sightline on the eye side of the lenses (or around
their edge), so it reaches the pupil without crossing a prescription lens.
The wearer's forward vision still passes through their corrective lenses.
Changing camera placement requires another screen calibration.

Sources informing this work:

- [Pupil Labs developer guidance on glasses](https://github.com/pupil-labs/pupil/issues/724)
  recommends keeping corrective lenses out of the eye-camera view, and notes
  that reflections covering the pupil are a problem.
- [ElSe: Ellipse Selection](https://arxiv.org/abs/1511.06575) discusses real-world
  illumination, glasses reflections and filtering edges before ellipse selection.
  No implementation or dataset was copied.
- [Gaze Tracking System for User Wearing Glasses](https://pmc.ncbi.nlm.nih.gov/articles/PMC3958289/)
  uses controlled illuminator selection to reduce glasses reflections. This
  illustrates why illumination geometry matters; this rig does not have that
  paper's multi-illuminator hardware.

Detector **8** fixes two reproduced partial-glare failures:

- The old mask skipped every reflection touching the ROI border or exceeding
  2% of its area. It now also excludes saturated connected regions (threshold
  at least 240/255, at most 20% of the ROI), including long bands. Ordinary
  broad bright backgrounds retain their existing protection against masking.
- Contrast uses paired measurements on unmasked inner/outer arcs, with at least
  12 pairs required. A bright reflection is no longer treated as the pupil's
  interior brightness. Edge search samples uniformly in ellipse coordinates,
  matching the angular coverage gate. Image-space rays previously over-sampled
  the short axis: a tested partially obscured oval produced only 54 points and
  failed before fitting despite sufficient boundary in ellipse coordinates.

The 56-point gate, ellipse support/coverage thresholds, contrast threshold,
residual/quality checks, displacement checks and two-frame reacquisition remain.
No previous coordinate substitutes for a missing current pupil. Priors from
detector 7 are rejected. These changes cover partial, mostly saturated reflections;
they do not recover an edge hidden by a large/diffuse reflection or a lens frame.

Before the change, a synthetic bright band caused missing features in all six
orientations; shifted bands could return a valid center displaced by 10–11 pixels.
Regressions now check center/radius fidelity, rejection of misleading reflection
edges, unchanged source pixels, tracker continuity through a partial band, and
invalidity when the pupil disappears entirely. The live samples collected have
not established a reduction in the wearer's cutouts. The physical sightline
correction still needs to be checked on the worn rig.

The UI now separates frame-processing rate from the fraction of frames with
detected pupils over the last two seconds. This bounded
diagnostic expires with stalled input and includes blink losses. It is detection
availability, not confidence or gaze accuracy. Intermittent detection shows
practical visibility/reflection guidance; no calibration acceptance gate is relaxed.

Verification: 243 Python tests passed through the native verification gate.
MSVC Release and Debug each passed 36/36 CTest entries and the installed C consumer.
Synthetic browser checks passed detection percentages, low-support guidance,
recovery copy and light/dark laptop layouts with zero JavaScript errors.
No camera imagery was saved; macOS was not built or run.

## Visual and interaction system

Soft off-white surfaces, system typography, a restrained blue primary action,
parallel eye views and explicit keyboard focus. Dark mode follows the operating
system. Setup, enlarged live views and technical diagnostics have separate
navigation. The dot control stays beside the primary eye views. Normal window
controls remain native to the platform. Escape cancels calibration; manual
capture uses Space or Capture point. Correct lock supports pointer selection
and arrow keys/Enter. Quit EyeTrack and normal close release cameras.
Small windows retain calibration and dot controls without horizontal overflow.
Decorative transitions respect reduced motion; measured coordinates are never
interpolated into invented gaze samples.

## Validation limits

Synthetic workflow checks establish software behavior, not wearer accuracy.
Camera placement, measured intrinsics, refraction, head movement, and independent
accuracy measurements remain open. Window overlays are implemented and checked
on Windows; macOS retains the portable console but desktop overlays are explicitly
unavailable until a native implementation and Mac verification exist.
