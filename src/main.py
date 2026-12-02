"""Voice-guided object finder for people with low vision: the full program.

1. Show the password cards G, U, I, A, one after another.
2. Show the card of the object to look for: C (wallet), L (keys), B (bottle) or E (glasses case).
3. Walk with the vest on: the voice says how close you are (cold, warm, hot, burning).
4. Pick the object up and lift it: "found". Then show another object card to look for something else.

On screen: green box = vest measured in this frame, yellow box = vest hidden (Kalman prediction),
red dot = position of the person (Kalman), white box = label of the object, white circle = its place.

Keys: 'v' starts / stops recording a video (saved in videos/), 's' saves every step of the image
processing (saved in docs/pipeline_search/), 'r' cancels the search, 'p' locks the program again
(asks for the password), 'q' quits.
Once the password is right, c, l, b and e also start a search (in case a card is not read).
"""
import os
import time

import cv2
import numpy as np

from camera import CAMERA_URL
from card_detector import detect_card
from color_mask import hsv_mask, load_colors
from guide import HotColdGuide, ObjectLocator, all_phrases, phrase
from object_detector import OBJECTS, clean_mask, find_label
from person_tracker import CLOSE_KERNEL, OPEN_KERNEL, PersonTracker
from sequence_decoder import LetterStabilizer, SequenceDecoder
from speaker import Speaker
from undistortion import build_undistort_maps, load_calibration, scale_camera_matrix, undistort_frame

# What the voice says outside the search (the users of the demo speak Spanish)
MESSAGES = {
    "welcome": "Hola. Enseña las tarjetas de la contraseña, una detrás de otra.",
    "accepted": "Correcto",
    "wrong": "Esa letra no es. Empieza otra vez.",
    "timeout": "Has tardado mucho. Empieza otra vez.",
    "granted": "Contraseña correcta. Enseña la tarjeta del objeto que quieres buscar.",
    "next": "Si quieres buscar otra cosa, enseña su tarjeta.",
    "cancel": "Búsqueda cancelada. Enseña la tarjeta de un objeto.",
}

# Output folders, in the project root (one folder above src/)
PROJECT_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
VIDEO_FOLDER = os.path.join(PROJECT_FOLDER, "videos")
STEPS_FOLDER = os.path.join(PROJECT_FOLDER, "docs", "pipeline_search")

# Recording: the video is written at a fixed rate in real time (frames are repeated or skipped
# when the program is slower or faster), so it plays at the right speed
VIDEO_FPS = 30

# Colour (BGR) of the line person-object after each hint
HINT_COLORS = {"cold": (255, 128, 0), "warm": (0, 255, 255), "hot": (0, 128, 255), "burning": (0, 0, 255),
               "found": (0, 255, 0), "lost": (128, 128, 128)}
KEYS = {ord(letter.lower()): name for letter, name in OBJECTS.items()}  # c, l, b, e
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (0, 0, 255)
GREEN = (0, 255, 0)
YELLOW = (0, 255, 255)
GREY = (128, 128, 128)
FONT = cv2.FONT_HERSHEY_SIMPLEX

# cv2.putText only draws ASCII letters: 'Frío' -> 'Frio', '¡Te quemas!' -> 'Te quemas!'
ASCII = str.maketrans("áéíóúÁÉÍÓÚñÑ", "aeiouAEIOUnN", "¡¿")


def put_text(frame, text, origin, color=WHITE, scale=0.8):
    """Text with a black outline, readable on any background."""
    cv2.putText(frame, text, origin, FONT, scale, BLACK, 5)
    cv2.putText(frame, text, origin, FONT, scale, color, 2)


def draw_box(frame, box, color, text):
    """Bounding box (x, y, w, h) with its name above it."""
    x, y, w, h = box
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    put_text(frame, text, (x, max(y - 8, 15)), color, 0.6)


def save_steps(raw, undistorted, hsv, colors, target, result):
    """Save every transformation of the image, in order (for the report)."""
    os.makedirs(STEPS_FOLDER, exist_ok=True)
    steps = {"00_raw": raw, "01_undistorted": undistorted, "02_hsv": hsv}

    # Person: vest colour mask -> opening (erosion + dilation) -> closing (dilation + erosion)
    vest = hsv_mask(hsv, colors["vest"]["lower"], colors["vest"]["upper"])
    steps["03_vest_mask"] = vest
    vest = cv2.dilate(cv2.erode(vest, OPEN_KERNEL), OPEN_KERNEL)
    steps["04_vest_opened"] = vest
    steps["05_vest_closed"] = cv2.erode(cv2.dilate(vest, CLOSE_KERNEL), CLOSE_KERNEL)

    # Object (only while searching): label colour mask -> cleaned with opening and closing
    if target is not None:
        label = hsv_mask(hsv, colors[target]["lower"], colors[target]["upper"])
        steps["06_label_mask"] = label
        steps["07_label_cleaned"] = clean_mask(label)

    steps["08_result"] = result
    for name, img in steps.items():
        cv2.imwrite(os.path.join(STEPS_FOLDER, f"{name}.png"), img)
    print("Steps saved in", os.path.abspath(STEPS_FOLDER))


def main():
    colors = load_colors()
    missing = [name for name in ["vest", *OBJECTS.values()] if name not in colors]
    if missing:
        print("Not in colors.json yet (run hsv_tuner.py):", ", ".join(missing))
        if "vest" in missing:
            return

    K, dist, _ = load_calibration()
    cap = cv2.VideoCapture(CAMERA_URL)
    if not cap.isOpened():
        print(f"Could not open the camera at {CAMERA_URL}")
        return

    speaker = Speaker(all_phrases() + list(MESSAGES.values()))  # records every phrase once
    queue = []               # phrases waiting for the voice to be free
    last_said = ""           # last phrase said (shown at the bottom, like subtitles)
    decoder = SequenceDecoder()
    stabilizer = LetterStabilizer()
    tracker = PersonTracker(colors["vest"])
    guide = None             # created with the first frame, when the resolution is known
    locator = ObjectLocator()
    state = "password"       # "password" -> "choose" -> "search" -> "choose" ...
    target = None
    last_found = None
    last_hint = None
    last_box = None          # last vest box measured (its size is needed when the vest is hidden)
    map1 = map2 = None
    out = None               # cv2.VideoWriter while recording
    record_start = frames_written = 0
    prev_time = time.perf_counter()
    fps = 0.0

    def tell(key):
        """Say a message as soon as the voice is free (newer messages replace the waiting ones)."""
        queue.clear()
        queue.append(MESSAGES[key])

    def start_search(name):
        nonlocal state, target, locator, last_hint, stabilizer
        state, target, locator, last_hint = "search", name, ObjectLocator(), None
        stabilizer = LetterStabilizer()
        guide.reset()
        queue.clear()
        queue.append(phrase("start", name))
        print("Target:", name)

    def choose_again(message):
        nonlocal state, target, stabilizer
        state, target, stabilizer = "choose", None, LetterStabilizer()
        tell(message)

    tell("welcome")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Could not read a frame")
            break
        raw = frame

        # Undistort (maps built only once, with the first frame)
        if map1 is None:
            height, width = frame.shape[:2]
            map1, map2 = build_undistort_maps(K, dist, width, height)
            guide = HotColdGuide(scale_camera_matrix(K, width, height))
        frame = undistort_frame(frame, map1, map2)
        undistorted = frame.copy()   # without drawings (for 's')
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        now = time.monotonic()

        # The tracker only runs once the password is right
        if state != "password":
            tracker.update(hsv)
            if tracker.box is not None:
                last_box = tracker.box
        person = tracker.position

        corners = None
        label = None
        if state == "password":
            # 1) Password: the braille cards G, U, I, A in order
            letter, corners, _ = detect_card(frame)
            event = decoder.update(letter, now)
            if event is not None:
                print("Password:", event, "".join(decoder.sequence))
                tell(event)
                if event == "granted":
                    state, stabilizer = "choose", LetterStabilizer()
        elif state == "choose":
            # 2) Object card: C, L, B or E (other letters, like the last one of the password, are ignored)
            letter, corners, _ = detect_card(frame)
            confirmed = stabilizer.update(letter)
            if confirmed in OBJECTS and OBJECTS[confirmed] in colors:
                start_search(OBJECTS[confirmed])
        else:
            # 3) Search: locate the object and give a hint when the voice is free
            _, label = find_label(hsv, colors[target])
            locator.update(label)
            event = guide.update(person, last_box, locator, now, can_speak=not queue and not speaker.busy(now))
            if event is not None:
                last_hint = event
                queue.append(phrase(event, target))
                print("Hint:", event, f"(distance {guide.distance or 0:.2f} m)")
            if guide.found:
                # 4) Found: tell the person they can look for something else
                last_found = target
                queue.append(MESSAGES["next"])
                state, target, stabilizer = "choose", None, LetterStabilizer()

        # Voice: the next waiting phrase, when the current one has finished
        if queue and not speaker.busy(now):
            last_said = queue.pop(0)
            speaker.say(last_said, now)

        # Drawing: card outline, tracker bounding box and object label
        if corners is not None:
            cv2.polylines(frame, [corners.astype(np.int32)], True, GREEN, 3)
        if tracker.box is not None:
            draw_box(frame, tracker.box, GREEN, "Person")
        elif person is not None and last_box is not None:
            # Vest hidden: box of its last size around the Kalman prediction
            w, h = last_box[2], last_box[3]
            draw_box(frame, (person[0] - w // 2, person[1] - h // 2, w, h), YELLOW, "Person (Kalman)")
        if person is not None:
            cv2.circle(frame, person, 8, RED, -1)
        if label is not None:
            draw_box(frame, label["box"], WHITE, "Object")
        if state == "search" and locator.position is not None:
            # Place of the object: white circle (grey when it is not in its place)
            cv2.circle(frame, locator.position, 14, GREY if locator.away else WHITE, 2)
            if person is not None:
                cv2.line(frame, person, locator.position, HINT_COLORS.get(last_hint, WHITE), 2)

        # FPS (smoothed so the number does not jump around)
        perf_now = time.perf_counter()
        fps = 0.9 * fps + 0.1 / (perf_now - prev_time)
        prev_time = perf_now

        if state == "password":
            missing_letters = len(decoder.password) - len(decoder.sequence)
            status = "Password: " + " ".join(decoder.sequence + ["_"] * missing_letters)
            if decoder.sequence:
                status += f" | {decoder.time_left(now):.0f} s left for the next card"
        elif state == "choose":
            found = f"Found the {last_found}! " if last_found else ""
            status = f"{found}Show an object card (C, L, B or E)"
        elif locator.position is None:
            status = f"Looking for the label of the {target}..."
        elif guide.distance is None:
            status = f"Target: {target} | waiting for the person..."
        else:
            place = " | NOT in its place" if locator.away else ""
            status = (f"{target}: {guide.distance:.1f} m | you {guide.person_depth:.1f} m, "
                      f"object {guide.object_depth:.1f} m from camera | {last_hint or '-'}{place}")
        put_text(frame, f"FPS: {fps:.1f}", (10, 30), GREEN)
        put_text(frame, status, (10, 65))
        if last_said:
            put_text(frame, f"Voice: {last_said.translate(ASCII)}", (10, frame.shape[0] - 20), scale=0.7)

        # Recording (the video shows exactly what is on the screen, FPS included)
        if out is not None:
            cv2.circle(frame, (frame.shape[1] - 30, 25), 10, RED, -1)
            put_text(frame, "REC", (frame.shape[1] - 95, 33), RED)
            while frames_written <= (time.perf_counter() - record_start) * VIDEO_FPS:
                out.write(frame)
                frames_written += 1

        cv2.imshow("Object finder", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("v"):
            if out is None:
                # Video writer, like in Lab 5: output folder, codec, frame rate and frame size
                os.makedirs(VIDEO_FOLDER, exist_ok=True)
                videoname = os.path.join(VIDEO_FOLDER, time.strftime("demo_%Y%m%d_%H%M%S.avi"))
                fourcc = cv2.VideoWriter_fourcc(*"XVID")
                frame_size = (frame.shape[1], frame.shape[0])
                out = cv2.VideoWriter(videoname, fourcc, VIDEO_FPS, frame_size)
                record_start, frames_written = time.perf_counter(), 0
                print("Recording to", os.path.abspath(videoname))
            else:
                out.release()
                out = None
                print("Recording saved")
        if key == ord("s"):
            save_steps(raw, undistorted, hsv, colors, target, frame)
        if key == ord("r") and state == "search":
            choose_again("cancel")
        if key == ord("p"):
            # Lock again: forget the password and the person
            decoder.reset()
            tracker.reset()
            state, target, last_box = "password", None, None
            tell("welcome")
        if key in KEYS and state != "password" and KEYS[key] in colors:
            start_search(KEYS[key])

    if out is not None:
        out.release()
    speaker.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()