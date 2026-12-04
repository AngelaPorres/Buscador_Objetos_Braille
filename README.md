# Buscador de Objetos Braille: a voice-guided object finder

A classical computer vision system that helps a blind or low-vision person find a small object in a room: a wallet,
the keys, a bottle or a glasses case. A fixed phone camera watches the room, the person identifies with **braille
cards**, chooses the object with another card and is guided to it by voice with the game of **"hot or cold"**.

Final project of *Computer Vision I* (3rd year of Mathematical Engineering, ICAI, Universidad Pontificia Comillas,
2026) by **Ángela Porres Cobb** and **Miriam Mingo Revuelta**.

**Demo video:** [Video_Proyecto_AngelaPorres_MiriamMingo.mp4](https://1drv.ms/v/c/861dfbd251225503/IQBS-EEGo9VLS4xupB8FsH0YAX_cu0pMqjOrHExkmVvGdF0?e=AEMlDB)

## How it works

1. **Password.** The person shows the camera four braille cards, one after another: **G, U, I, A**. The voice says
   "Correcto" after each right letter. A wrong letter, or more than 15 s without a new one, resets the sequence.
2. **Object choice.** The person shows the card of the object to look for: **C** wallet, **L** keys, **B** bottle or
   **E** glasses case.
3. **Search.** The person wears a fluorescent yellow vest and walks. The system tracks the vest, finds the colour
   label stuck on the object and measures the distance between them in metres. The voice says *Frío*, *Templado*,
   *Caliente* or *¡Te quemas!* (cold, warm, hot, burning).
4. **Found.** When the person picks the object up and lifts it, the voice says *¡Lo has encontrado!* and another
   object card can be shown.

The voice speaks Spanish, the language of the users of the demo; the code is in English.

Why "hot or cold"? With a single camera we cannot tell which way the person is facing, so "turn left" or "turn right"
could be confusing. How close you are does not depend on that.


## System architecture

Everything runs in a single loop at the camera rate (≈ 30 FPS): read the frame, undistort it and pass it through a
state machine (password → object choice → search → object choice …). The tracker only runs once the password is
right, and the voice plays in the background so the video never freezes.

| Module | File | How it works |
|---|---|---|
| Camera | `camera.py` | Reads the MJPEG stream of the DroidCam app (iPhone) over Wi-Fi with `cv2.VideoCapture`, at 1280×720. |
| Calibration | `calibration.ipynb`, `undistortion.py` | Offline, with 56 photos of a chessboard of 8×6 inner corners and 25 mm squares: `findChessboardCorners` → `cornerSubPix` → `calibrateCamera` (RMS = 1.88 px). K is adapted to the video resolution and the undistortion maps are built once (`initUndistortRectifyMap`); each frame only needs `remap`. |
| Braille cards | `braille.py`, `generate_cards.py` | Each card is an A4 sheet: black frame, a thicker bottom band (tells which side is down) and a 2×3 grid where every active dot is a black square. |
| Card detector | `card_detector.py` | Grey → Gaussian blur → Canny → contours of the raw and the dilated edges → `approxPolyDP`: convex quadrilaterals → `warpPerspective` to a front view → Otsu → checks (contrast, black frame, band at the bottom, or rotate 180°) → read the 6 cells by slicing → braille dictionary. |
| Password decoder | `sequence_decoder.py` | A letter counts after 8 consecutive frames. Stores up to 4 letters; a wrong letter or a 15 s timeout forgets the sequence; the same card is not counted twice. |
| Person tracker | `person_tracker.py` | HSV mask of the vest → opening 5×5 + closing 15×15 → biggest blob → bounding box. A constant-velocity Kalman filter (`cv2.KalmanFilter`) smooths the position and predicts it while the vest is hidden; measurements more than 200 px from the prediction are ignored; the track is reset after 0.5 s without the vest. |
| Object labels | `object_detector.py` | Each object carries a 6 cm matte colour square. HSV mask → opening + closing 3×3 → contour with an area of 60–8000 px², not elongated and with 4 corners. The place of the object is the median of the first 15 detections. |
| HSV tuner | `hsv_tuner.py`, `color_mask.py` | Trackbars (as in Lab 1) to tune every colour in the room. The ranges are saved in `colors.json` (red wraps around H = 0). |
| Hot/cold guide | `guide.py` | Pinhole model with the calibrated K: Z = fx·S/s and X = (u − cx)·Z/fx, with S = 6 cm for the label and the vest size (0.5 × 0.6 m) for the person. Distance on the floor plane, median of 8 frames. Levels relative to the furthest distance of the search, with hysteresis. "Found" only when the label is seen out of its place (picked up), not when it is just hidden. |
| Voice | `speaker.py` | Every phrase is recorded once to WAV with pyttsx3 at start-up and then played with `winsound` asynchronously (a direct pyttsx3 call blocks for ≈ 2 s). |
| Main program | `main.py` | Full flow, drawings (boxes, FPS, status, subtitles), video recording with `cv2.VideoWriter` and saving of the processing steps. |

### Image transformations

Braille card detection on a frame of the demo recording (the same steps that `test_card_detector.py` saves in
`docs/pipeline/` with `s`): undistorted frame, Canny edges, 4-corner contours and decoded letter; then the front view
of the card and its 6 cells after Otsu.

<p align="center">
  <img src="docs/pipeline/00_original.png" width="24%" alt="Undistorted frame">
  <img src="docs/pipeline/03_edges.png" width="24%" alt="Canny edges">
  <img src="docs/pipeline/04_candidates.png" width="24%" alt="4-corner contours">
  <img src="docs/pipeline/07_result.png" width="24%" alt="Decoded letter">
</p>
<p align="center">
  <img src="docs/pipeline/05_warped.png" width="15%" alt="Front view (warpPerspective)">
  <img src="docs/pipeline/06_card_binary.png" width="15%" alt="Otsu and the 6 cells">
</p>

During a search, `main.py` saves the person and object steps with `s` in `docs/pipeline_search/`: undistorted
frame, HSV, vest mask, opening, closing, label mask, cleaned label mask and result.

## Repository structure

```
├── calibration.ipynb        # offline camera calibration (the photos in data/ are not uploaded)
├── calibration.npz          # K, distortion coefficients and RMS
├── colors.json              # HSV ranges: vest, wallet, keys, bottle, glasses_case
├── requirements.txt         # Python packages
├── cards/                   # braille cards ready to print (G, U, I, A, C, L, B, E)
├── docs/                    # chessboard to print and pipeline images
└── src/
    ├── main.py              # full program
    ├── camera.py            # camera address + simple viewer with FPS
    ├── undistortion.py
    ├── braille.py, generate_cards.py, card_detector.py, sequence_decoder.py
    ├── color_mask.py, hsv_tuner.py, object_detector.py, person_tracker.py
    ├── guide.py, speaker.py
    └── test_*.py            # live test of each module
```

## Installation

Tested on Windows 11 with Python 3.9 and OpenCV 4.8. The voice uses `winsound` and the Windows speech voices, so
`main.py` needs Windows with a Spanish voice installed (for example, Microsoft Helena).

```bash
conda create -n voi-lab python=3.9
conda activate voi-lab
pip install -r requirements.txt
```

Use **pyttsx3 2.90**: with 2.99 only the first phrase is spoken. The calibration notebook also needs
`pip install notebook matplotlib pillow pillow-heif`.

### Camera

1. Install **DroidCam** on the phone and connect the phone and the laptop to the same network. University networks
   often block the traffic between devices; the phone's hotspot works.
2. Write the address shown in the app in `CAMERA_URL` (`src/camera.py`), for example `http://172.20.10.1:4747/video`.
   Close the DroidCam Windows client if it is open (otherwise the app says "Busy").
3. Check it with `python src/camera.py` (`d` turns the undistortion on and off).

### Cards, labels and vest

- Print `cards/card_*.png` fitted to an A4 sheet (or create them again with `python src/generate_cards.py`).
- Print a 6 cm square of each colour on matte paper and stick it on the side of the object that faces the camera:
  **red → wallet, purple → keys, blue → bottle, green → glasses case**. The guide uses the 6 cm to measure distances,
  so keep that size.
- The person wears a fluorescent yellow vest. Nothing else big and yellow should be in the room, and nobody should
  wear clothes with the colours of the labels.

### Colours

The HSV ranges depend on the light, so tune them in the room where you will use the system:

```bash
python src/hsv_tuner.py
```

Click on an object to centre the ranges on its colour, adjust the trackbars and press `1` vest, `2` wallet, `3` keys,
`4` bottle or `5` glasses case to save the range.

## Usage

```bash
python src/main.py
```

| Key | Action |
|---|---|
| `v` | Start / stop recording (saved in `videos/` at 30 FPS, with the FPS on the frames) |
| `s` | Save every processing step of the current frame in `docs/pipeline_search/` |
| `c` `l` `b` `e` | Start a search without the card (after the password) |
| `r` | Cancel the search |
| `p` | Lock the system again (asks for the password) |
| `q` | Quit |

On screen: green box = vest measured in this frame, yellow box = vest hidden (Kalman prediction), red dot = person,
white box = object label, white circle = its place, line person–object in the colour of the last hint, FPS, status
line and the last spoken phrase.

Each module can also be tested on its own:

| Script | What it tests |
|---|---|
| `test_card_detector.py` | Card detection and decoding (`s` saves the steps in `docs/pipeline/`) |
| `test_decoder.py` | Password sequence (`r` resets it) |
| `test_objects.py` | Label detection of the four objects |
| `test_tracker.py` | Vest tracker with the Kalman filter (`r` resets it) |
| `test_guide.py` | Hot/cold guide with voice (`r` starts again) |

## Results

- **Calibration:** corners found in 56/56 photos; RMS reprojection error of 1.88 px (≈ 0.6 px at the video
  resolution).
- **Speed:** ≈ 30 FPS with the whole system, which is the limit of the camera (median of 30.3 FPS in 60 frames of
  the demo recordings; 95 % above 25 FPS). The undistortion does not lower it.
- **Card detector (synthetic test):** 192/192 cards read; ≈ 96 % with cards only 100 px high (≈ 2.2 m away); 0 false
  positives in 200 images without cards; ≈ 19 ms per frame.
- **Label detector (synthetic test):** 94–96 % with labels of 16–70 px; ≈ 3.3 ms per object.
- **Tracker (synthetic test):** median error of 1 px; keeps the position with the vest hidden for 10 frames.
- **Real demo** (1 December 2026, a university corridor, blindfolded user, ≈ 27 min of recordings): 19 searches
  ended with "¡Lo has encontrado!", with the four objects.

## Limitations and future work

- Distances come from the apparent size of the vest and of the label, so depth is the least precise part. A floor
  homography or a camera placed high up would improve it.
- A label closer than ≈ 0.7 m to the camera is too big (more than 8000 px²) and is discarded.
- The person must wear the vest. Background subtraction (MOG2) or a person detector could remove that need, and SIFT
  or a trained detector could find objects without labels.
- A second guide mode with "left" and "right", from the direction in which the person walks.

## Authors and use of AI

Ángela Porres Cobb and Miriam Mingo Revuelta. We used the AI assistant Claude to 
look up OpenCV functions and draft the documentation. We reviewed,
understood and adapted everything.

## References

- Z. Zhang, "A flexible new technique for camera calibration", *IEEE TPAMI*, 22(11), 2000.
- J. Canny, "A computational approach to edge detection", *IEEE TPAMI*, 8(6), 1986.
- R. E. Kalman, "A new approach to linear filtering and prediction problems", *J. Basic Eng.*, 82(1), 1960.
- R. Hartley and A. Zisserman, *Multiple View Geometry in Computer Vision*, 2nd ed., Cambridge University Press, 2004.
- [OpenCV 4.8 documentation](https://docs.opencv.org/4.8.0/) · [pyttsx3](https://pyttsx3.readthedocs.io)
