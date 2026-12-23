# Spike: locate the screen in the world camera without markers

Feasibility spike for GLAS-12. It isn't product code and isn't wired into the SDK.
The question: can a downscaled screenshot of the live desktop be matched against the
world-camera frame (features plus a RANSAC homography) to locate the screen every day?

No camera is opened. Frames are simulated:

- `capture_desktop.py` grabs each monitor with GDI. Write the screenshots outside the repo and delete them afterwards.
- `make_content.py` renders synthetic hard content with headless Chrome: a mostly white document, a dark IDE (at 2560x1440 and 1920x1080), plus tall bodies used for scrolling.
- `sim.py` warps a monitor's image into a 1920x1080, 90° HFOV pinhole frame (the HFOV is an assumption). The render covers 50-80 cm, ±30° yaw, ±20° pitch and ±5° roll. It includes RGB-subpixel moiré (rendered at 2x and area-downsampled), off-axis contrast loss, screen glare, a textured room and desk, auto exposure with clipping, vignetting, lens blur, 0-14 px motion blur, a Bayer mosaic with shot and read noise, JPEG q55-85, and a hand or mug occluder. Optional residual radial distortion is available.
- `match.py` holds the ORB, AKAZE and SIFT locators (ratio test, USAC_MAGSAC, geometric plausibility gate) and an ECC (direct, intensity) refinement.
- `bench.py` runs the modes accuracy, ablation, lag, propagate (frame-to-frame tracking between fixes), distortion and timing. `aggregate.py` turns the JSONL output into Markdown tables.
- `figures.py` draws outlines of the true screen (green), the estimate (magenta) and the inliers (yellow). It accepts synthetic content only.

```
py -3.13 -m venv .venv
.venv/Scripts/python -m pip install opencv-python-headless==4.14.0.94 numpy
set W=%USERPROFILE%/.capy/work/screen-match
.venv/Scripts/python spikes/screen_match/capture_desktop.py %W%/shots a
.venv/Scripts/python spikes/screen_match/make_content.py %W%
.venv/Scripts/python spikes/screen_match/bench.py %W% accuracy --frames 60 --workers 18
.venv/Scripts/python spikes/screen_match/aggregate.py %W%/results/accuracy_hfov90.jsonl accuracy
```

The bench is pinned to OpenCV 4.14: opencv-python-headless 5.x no longer ships AKAZE in the main package.
Results and the recommendation are in the Captain drive at reports/GLAS-12.md.
