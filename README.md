# Buscador de Objetos Braille — Voice-Guided Object Finder

A classical computer vision project designed to help people who are blind or have low vision locate everyday objects using a fixed phone camera and spoken instructions.

The system identifies the user through **Braille cards**, lets them choose an object, tracks their position using a **fluorescent yellow vest**, and guides them with a **“hot or cold”** voice interface. It also detects when the object has been picked up.

**Computer Vision I · 3rd year, Mathematical Engineering and Artificial Intelligence (iMAT) · Universidad Pontificia Comillas (ICAI), 2026/27**  
**Authors:** Ángela Porres Cobb and Miriam Mingo Revuelta

**[Watch the demo video](https://1drv.ms/v/c/861dfbd251225503/IQBS-EEGo9VLS4xupB8FsH0YAX_cu0pMqjOrHExkmVvGdF0?e=AEMlDB)**

## How it works

1. **Enter the password.** The user shows four Braille cards in order: **G → U → I → A**. Each correct letter is confirmed by voice. An incorrect letter or a delay of more than 15 seconds resets the sequence.
2. **Choose an object.** A second card selects what to find: **C** (wallet), **L** (keys), **B** (bottle), or **E** (glasses case). The application confirms the selected object aloud.
3. **Follow the instructions.** The camera tracks the yellow vest and detects the object's coloured label. Using approximate distance estimates, the application says **“Frío”, “Templado”, “Caliente”** or **“¡Te quemas!”** as the user approaches the object.
4. **Pick it up.** When the label is detected moving away from its original location, the application announces **“¡Lo has encontrado!”**. The user can then select another object.

The voice prompts are in **Spanish**, while the source code and this README are in English.

The *hot or cold* interface avoids relying on the direction the person is facing, which cannot be determined reliably from this camera setup.

## System architecture

The application processes the camera feed at approximately **30 frames per second (FPS)**. Each frame is corrected for lens distortion and then processed according to the current state:

**Password → Object selection → Search → Object selection**

The security module must validate the Braille password before the search starts. During a search, the person tracker, object detector and voice guide work together. Audio playback is asynchronous so that speech does not pause the video.

| Module | Main files | What it does |
|---|---|---|
| Camera and calibration | `camera.py`, `calibration.ipynb`, `undistortion.py` | Captures the iPhone's DroidCam video stream, uses an offline camera calibration and corrects lens distortion without recalculating the correction maps on every frame. |
| Braille card recognition | `braille.py`, `generate_cards.py`, `card_detector.py` | Locates high-contrast cards using image processing, corrects their perspective and reads the six Braille positions. |
| Password decoder | `sequence_decoder.py` | Checks that each letter is stable for eight consecutive frames, remembers up to four letters and handles mistakes, repeated cards and timeouts. |
| Person tracker | `person_tracker.py` | Detects the yellow vest using HSV colour segmentation and morphological operations, draws a bounding box and uses a Kalman filter to smooth motion and predict short occlusions. |
| Object detector | `object_detector.py`, `color_mask.py` | Recognises four objects through coloured square labels, filters detections by shape and size, and stores each selected object's initial location. |
| Distance and voice guidance | `guide.py`, `speaker.py` | Estimates the distance using the calibrated camera model and known marker dimensions, selects the *hot or cold* level, and plays voice prompts without stopping the video. |
| Colour adjustment | `hsv_tuner.py`, `colors.json` | Provides interactive HSV sliders to adapt colour detection to the lighting conditions. |
| Main application | `main.py` | Manages the complete workflow, on-screen indicators, FPS display, recording and intermediate image captures. |

### Image-processing pipeline

**Braille recognition:** grayscale → Gaussian blur → Canny edges → contours → perspective correction → Otsu threshold → six-cell reading → decoded letter.

<p align="center">
  <img src="docs/pipeline/00_original.png" width="24%" alt="Undistorted camera frame">
  <img src="docs/pipeline/03_edges.png" width="24%" alt="Canny edge detection">
  <img src="docs/pipeline/04_candidates.png" width="24%" alt="Four-corner card candidates">
  <img src="docs/pipeline/07_result.png" width="24%" alt="Recognised Braille letter">
</p>
<p align="center">
  <img src="docs/pipeline/05_warped.png" width="20%" alt="Perspective-corrected card">
  <img src="docs/pipeline/06_card_binary.png" width="20%" alt="Thresholded card and Braille cells">
</p>

**Object search:** BGR → HSV → vest and object colour masks → morphological opening/closing → contours and bounding boxes → approximate distance → voice feedback.

The program can save intermediate processing images by pressing `s` during execution.

## Features beyond the required modules

The course required camera calibration, a visual-pattern security system, sequence decoding, object/person tracking and real-time video output. We extended this basic pipeline with:

- **Four-object detection:** colour- and shape-based identification of a wallet, keys, a bottle and a glasses case.
- **Braille-based object selection:** the user can choose the target with another card, rather than needing keyboard input.
- **Voice-guided search:** approximate metric distance estimates drive the *hot or cold* instructions, with smoothing and hysteresis to reduce rapid changes.
- **Pick-up confirmation:** the system checks whether the selected label has moved from its saved location instead of treating temporary occlusion as success.
- **Occlusion handling:** a Kalman filter predicts the person's position when the vest briefly disappears from view.
- **Interactive HSV tuner:** colour thresholds can be adjusted for the room and saved without modifying the source code.
- **Non-blocking speech:** pre-generated voice messages play asynchronously so the camera feed keeps running.

## Repository structure

```text
├── calibration.ipynb       # Offline camera calibration
├── calibration.npz         # Saved camera matrix and distortion coefficients
├── colors.json             # Saved HSV thresholds
├── requirements.txt        # Python dependencies
├── cards/                  # Printable Braille cards
├── docs/                   # Calibration pattern and pipeline images
└── src/
    ├── main.py             # Full application
    ├── camera.py           # Video capture
    ├── undistortion.py     # Lens correction
    ├── braille.py
    ├── generate_cards.py
    ├── card_detector.py
    ├── sequence_decoder.py
    ├── color_mask.py
    ├── hsv_tuner.py
    ├── object_detector.py
    ├── person_tracker.py
    ├── guide.py
    ├── speaker.py
    └── test_*.py           # Individual module tests
```

The calibration photographs are not included in the repository.

## Installation

**Tested environment:** Windows 11, Python 3.9 and OpenCV 4.8. The voice output uses `winsound` and requires a Spanish voice installed in Windows.

From the project directory:

```bash
conda create -n vision-braille python=3.9
conda activate vision-braille
pip install -r requirements.txt
```

For voice generation, the tested version is **`pyttsx3==2.90`**. Version 2.99 caused problems with repeated speech during development. For the calibration notebook, additional packages may be required: `notebook`, `matplotlib`, `pillow` and `pillow-heif`.

### 1. Connect the camera

1. Install **DroidCam** on the phone and connect the phone and computer to the same network. A personal hotspot can be used if the network isolates devices.
2. Edit `CAMERA_URL` in `src/camera.py` to match the address provided by DroidCam (for example, `http://172.20.10.1:4747/video`).
3. Check that the feed is working:

```bash
python src/camera.py
```

The calibration parameters were obtained with the **rear 1× camera of the iPhone**. A different camera or capture configuration may require recalibration.

### 2. Prepare the cards, labels and vest

- Print the Braille cards in `cards/` on A4 sheets (or generate them again with `python src/generate_cards.py`). The cards include a dark frame, a thicker bottom edge and a 2×3 Braille grid.
- Attach a **matte 6 × 6 cm coloured square** to each object, facing the camera: **red = wallet; purple = keys; blue = bottle; green = glasses case**. The known label size is used in the distance estimate.
- Wear a **fluorescent yellow vest**. Avoid large yellow objects and items with colours similar to the labels in the camera's field of view.

### 3. Adjust the colours

HSV thresholds depend on the environment and lighting. Use the tuner before running a new setup:

```bash
python src/hsv_tuner.py
```

Adjust the colour ranges with the sliders and save them in `colors.json`. In the tuner, keys `1`–`5` correspond to vest, wallet, keys, bottle and glasses case, respectively.

## Running the application

```bash
python src/main.py
```

Show the **G, U, I, A** cards in order, choose an object with its Braille card and follow the spoken instructions.

| Key | Action |
|---|---|
| `c`, `l`, `b`, `e` | Select an object without a card after unlocking |
| `r` | Cancel the current search |
| `p` | Lock the system and require the password again |
| `s` | Save the processing stages of the current frame |
| `v` | Start or stop video recording |
| `q` | Quit |

On-screen feedback includes the detected person (green box), a Kalman prediction if the vest is temporarily hidden (yellow box), the selected label and stored object location, the current voice hint, and the FPS counter.

### Individual module tests

| Script | Purpose |
|---|---|
| `test_card_detector.py` | Detect and decode Braille cards |
| `test_decoder.py` | Test the password sequence and reset logic |
| `test_objects.py` | Detect the four coloured labels |
| `test_tracker.py` | Test vest tracking and Kalman prediction |
| `test_guide.py` | Test distance-based guidance and voice output |

Run any of these scripts with `python src/<script_name>.py`.

## Results

The modules were tested individually and together using the phone camera. The complete system was also tested in a university corridor with a blindfolded participant wearing the fluorescent vest.

| Test | Result |
|---|---|
| Camera calibration | Chessboard corners detected in **56/56 photographs**; reprojection RMS **1.88 px** at photo resolution |
| Password system | Correctly accepts **GUIA** and resets after an incorrect letter or timeout |
| Person and object detection | Tracks the vest and recognises the coloured labels associated with all four objects |
| Full-system tests | Approximately **27 minutes** of recorded testing and **19 completed searches** |
| Final demo | All **four objects found**, each within **15–23 seconds** of starting the search |
| Performance | Median **30.4 FPS**, minimum **26 FPS**; **98%** of analysed frames reached at least **28 FPS** |

The demo contains five recordings with voice: one showing the security system and four demonstrating object searches. The on-screen FPS value is included in the recordings.

## Limitations and future work

- **Approximate distance estimates:** depth is inferred from the apparent size of the vest and the labels, so bending down or reaching for an object can temporarily affect the guidance. A camera mounted higher or a floor-plane homography could improve accuracy.
- **Visibility and lighting:** labels must face the camera and colours must be distinguishable from the background. Very close labels can exceed the detector's configured maximum area and be missed.
- **Vest dependency:** the current tracker requires a fluorescent yellow vest. Background subtraction or person detection could remove this requirement.
- **Object markers:** the current version recognises colour labels rather than unrestricted objects. Feature-based recognition (e.g. SIFT) or a trained detector could support marker-free search.
- **Directions:** a future version could add left/right instructions based on the user's movement direction.

This is a **controlled-environment prototype**, not a replacement for a mobility aid or an independent navigation system.

## Authors and AI assistance

Developed by **Ángela Porres Cobb** and **Miriam Mingo Revuelta** as a Computer Vision I project at **Universidad Pontificia Comillas (ICAI)**.

AI assistants were used to consult OpenCV functionality and help draft and revise documentation. We reviewed, understood and adapted the resulting material.

## References

- Universidad Pontificia Comillas (ICAI). *Computer Vision I: Laboratory Sessions 1–5 and Final Project Instructions*, 2026/27.
- [OpenCV 4.8.0 Documentation](https://docs.opencv.org/4.8.0/).
- [ONCE — Aprender braille](https://www.once.es/servicios-sociales/braille/aprender-braille).
- [pyttsx3 2.90 on PyPI](https://pypi.org/project/pyttsx3/2.90/).
