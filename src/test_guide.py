"""Live test of the hot/cold guide with voice.

Put on the vest, show an object card (C, L, B or E) or press c, l, b or e, and walk:
every second the voice says how close you are (cold, warm, hot, burning). Pick the object up
to hear "found".
Red dot = person, white circle = place of the object (grey when the object is not in its place).
The second line shows the distance person-object and how far each one is from the camera (in
metres): if "you" is wrong, adjust VEST_WIDTH and VEST_HEIGHT in guide.py. 'r' starts again, 'q' quits.
"""
import time

import cv2
import numpy as np

from camera import CAMERA_URL
from card_detector import detect_card
from color_mask import load_colors
from guide import HotColdGuide, ObjectLocator, all_phrases, phrase
from object_detector import OBJECTS, find_label
from person_tracker import PersonTracker
from sequence_decoder import LetterStabilizer
from speaker import Speaker
from undistortion import build_undistort_maps, load_calibration, scale_camera_matrix, undistort_frame

# Colour (BGR) of the line person-object after each hint
HINT_COLORS = {"cold": (255, 128, 0), "warm": (0, 255, 255), "hot": (0, 128, 255), "burning": (0, 0, 255),
               "found": (0, 255, 0), "lost": (128, 128, 128)}
KEYS = {ord(letter.lower()): name for letter, name in OBJECTS.items()}  # c, l, b, e
WHITE = (255, 255, 255)
RED = (0, 0, 255)
GREY = (128, 128, 128)
FONT = cv2.FONT_HERSHEY_SIMPLEX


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

    speaker = Speaker(all_phrases())  # records every phrase once (less than a second)
    tracker = PersonTracker(colors["vest"])
    stabilizer = LetterStabilizer()
    guide = None  # created with the first frame, when the resolution (and so the camera matrix) is known
    locator = ObjectLocator()
    target = None
    last_hint = None
    last_box = None  # last vest box measured (its size is needed when the vest is hidden for a moment)
    map1 = map2 = None
    prev_time = time.perf_counter()
    fps = 0.0

    def start_search(name):
        nonlocal target, locator, last_hint
        target, locator, last_hint = name, ObjectLocator(), None
        guide.reset()
        speaker.say(phrase("start", name), time.monotonic()) 
        print("Target:", name)      

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Could not read a frame")
            break

        # Undistort (maps built only once, with the first frame)
        if map1 is None:
            height, width = frame.shape[:2]
            map1, map2 = build_undistort_maps(K, dist, width, height)
            guide = HotColdGuide(scale_camera_matrix(K, width, height))
        frame = undistort_frame(frame, map1, map2)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        tracker.update(hsv)
        person = tracker.position
        if tracker.box is not None:
            last_box = tracker.box

        if target is None:
            # Waiting for an object card (cards are only searched while there is no target)
            letter, corners, _ = detect_card(frame)
            confirmed = stabilizer.update(letter)
            if confirmed in OBJECTS and OBJECTS[confirmed] in colors:
                start_search(OBJECTS[confirmed])
            if corners is not None:
                cv2.polylines(frame, [corners.astype(np.int32)], True, WHITE, 2)
        else:
            # Searching: locate the object and give a hint when it is time
            _, label = find_label(hsv, colors[target])
            locator.update(label)
            now = time.monotonic()
            event = guide.update(person, last_box, locator, now, can_speak=not speaker.busy(now))
            if event is not None:
                last_hint = event
                speaker.say(phrase(event, target), now)
                print("Hint:", event, f"(distance {guide.distance or 0:.2f} m)")

        # Drawing: person (red), object place (white, grey if the object has left it)
        if person is not None:
            cv2.circle(frame, person, 8, RED, -1)
        if target is not None and locator.position is not None:
            cv2.circle(frame, locator.position, 14, GREY if locator.away else WHITE, 2)
            if person is not None:
                cv2.line(frame, person, locator.position, HINT_COLORS.get(last_hint, WHITE), 2)

        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 / (now - prev_time)
        prev_time = now

        if target is None:
            status = "Show an object card (C, L, B or E)"
        elif guide.found:
            status = f"FOUND: {target}"
        elif locator.position is None:
            status = f"Looking for the label of the {target}..."
        else:
            if guide.distance is None:
                status = f"Target: {target} | waiting for the person..."
            else:
                place = " | NOT in its place" if locator.away else ""
                status = (f"{target}: {guide.distance:.1f} m | you {guide.person_depth:.1f} m, "
                          f"object {guide.object_depth:.1f} m from camera | {last_hint or '-'}{place}")
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), FONT, 0.8, (0, 255, 0), 2)
        cv2.putText(frame, status, (10, 65), FONT, 0.8, WHITE, 2)
        cv2.imshow("Guide", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("r"):
            target, last_hint = None, None
            guide.reset()
        if key in KEYS and KEYS[key] in colors:
            start_search(KEYS[key])

    speaker.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()