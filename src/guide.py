"""Hot/cold guide: tells the person how close they are to the object and notices when they pick it up.

The voice says how close the person is: "Frío", "Templado", "Caliente" or "¡Te quemas!" (a new
level as soon as the voice is free, the same one again every REPEAT_INTERVAL seconds). When the
person picks the object up and lifts it (the label is seen out of its place), it says
"¡Lo has encontrado!". If the label is only hidden (someone in front of it), it waits.

Distances are in metres, with the pinhole camera model and the camera matrix K of the calibration:
something of real size S that looks s pixels big is Z = fx * S / s metres away from the camera,
and its sideways position is X = (u - cx) * Z / fx.
- The label is a 6 cm square, so its size in the image gives where the object is.
- The vest has a known size too, so its size in the image gives where the person is.
The distance person-object is measured on the floor (X and Z): the height does not count, so it
works with the camera at any height.

The levels are relative to the furthest the person has been from the object since the search
started, so the far end of any room is "Frío" even if the distances are not perfectly measured.
Very close distances use fixed limits in metres.
"""
from collections import deque

import numpy as np

# Real sizes (metres)
LABEL_SIZE = 0.06       # side of the colour labels
VEST_WIDTH = 0.5        # width of the vest seen from the front
VEST_HEIGHT = 0.6       # height of the vest (shoulders to waist)

# Hints, from closest to furthest
EVENTS = ["burning", "hot", "warm", "cold"]
BURNING_DISTANCE = 0.6  # m: always "burning" when closer than this
HOT_DISTANCE = 1.2      # m: always at least "hot" when closer than this
HOT_FRACTION = 0.35     # "hot" when closer than this fraction of the furthest distance
WARM_FRACTION = 0.7     # "warm" when closer than this fraction of the furthest distance
MIN_FURTHEST = 2.0      # m: the furthest distance is at least this (if the search starts close by)
HYSTERESIS = 0.1        # metres the distance must go past a limit to change level (no flickering)
REPEAT_INTERVAL = 2.0   # seconds before repeating the same hint (a new one is said as soon as possible)
SMOOTH_FRAMES = 8       # the distance is the median of the last frames (removes jumps of the vest mask)
SIZE_FRAMES = 15        # the vest size is the median of the last half second

# Object
LOCATOR_FRAMES = 15     # detections used to fix where the object is lying
MIN_DETECTIONS = 3      # detections needed before the guide starts
MOVED_DISTANCE = 30     # px: a label seen further than this from its place has been moved
AWAY_FRAMES = 10        # frames in a row without the label in its place = not in its place (grey circle)
MOVED_WINDOW = 30       # frames looked at to decide if the object has been picked up (1 s)
MOVED_FRAMES = 6        # ... frames in that window with the label seen out of its place = picked up

# What the voice says (the users of the demo speak Spanish)
OBJECT_NAMES = {"wallet": "la cartera", "keys": "las llaves",
                "bottle": "la botella", "glasses_case": "el estuche de gafas"}
PRONOUNS = {"wallet": "la", "keys": "las", "bottle": "la", "glasses_case": "lo"}
PHRASES = {
    "start": "Vamos a buscar {object}. Cuando {pronoun} tengas, levánta{pronoun}.",
    "cold": "Frío",
    "warm": "Templado",
    "hot": "Caliente",
    "burning": "¡Te quemas!",
    "found": "¡Lo has encontrado!",
    "lost": "No te veo",
}


def phrase(event, object_name=None):
    """Text to say for an event."""
    return PHRASES[event].format(object=OBJECT_NAMES.get(object_name, ""),
                                 pronoun=PRONOUNS.get(object_name, ""))


def all_phrases():
    """Every text the voice may say (they are recorded when the program starts)."""
    return [phrase("start", name) for name in OBJECT_NAMES] + [PHRASES[e] for e in PHRASES if e != "start"]


class ObjectLocator:
    """Remembers where the object is lying and notices when it leaves its place."""

    def __init__(self):
        self.points = deque(maxlen=LOCATOR_FRAMES)  # first detections of the label (centres)
        self.sizes = deque(maxlen=LOCATOR_FRAMES)   # ... and their sizes in pixels
        self.frames_away = 0   # frames in a row without seeing the label in its place
        self.seen_moved = deque(maxlen=MOVED_WINDOW)  # last frames: was the label seen out of its place?

    @property
    def position(self):
        """Where the object is lying: median of the first detections (None until there are enough)."""
        if len(self.points) < MIN_DETECTIONS:
            return None
        x, y = np.median(np.array(self.points), axis=0)
        return int(x), int(y)

    @property
    def size(self):
        """Size of the label in pixels (median of the first detections)."""
        return float(np.median(self.sizes))

    @property
    def fixed(self):
        """True once the place of the object is known for sure."""
        return len(self.points) == LOCATOR_FRAMES

    @property
    def away(self):
        """True when the label has not been seen in its place for a while (moved or hidden)."""
        return self.frames_away >= AWAY_FRAMES

    @property
    def picked_up(self):
        """True when the label has been seen out of its place several times in the last second."""
        return sum(self.seen_moved) >= MOVED_FRAMES

    def update(self, label):
        if not self.fixed:
            if label is not None:
                self.points.append(label["center"])
                self.sizes.append(max(label["box"][2], label["box"][3]))
            return
        if label is None:
            self.frames_away += 1          # not seen: hidden or in the person's hand
            self.seen_moved.append(False)
            return
        x, y = self.position
        if np.hypot(label["center"][0] - x, label["center"][1] - y) < MOVED_DISTANCE:
            self.frames_away = 0           # still in its place
            self.seen_moved.clear()
        else:
            self.frames_away += 1          # seen somewhere else: it has been moved
            self.seen_moved.append(True)


class HotColdGuide:
    """Gives the hints and says "found" when the object leaves its place."""

    def __init__(self, camera_matrix):
        self.fx, self.cx = camera_matrix[0, 0], camera_matrix[0, 2]
        self.reset()

    def reset(self):
        self.history = deque(maxlen=SMOOTH_FRAMES)  # last distances (metres)
        self.widths = deque(maxlen=SIZE_FRAMES)     # last vest widths (px)
        self.heights = deque(maxlen=SIZE_FRAMES)    # last vest heights (px)
        self.level = None          # index in EVENTS of the current hint
        self.furthest = None       # furthest distance person-object since the search started
        self.last_hint_time = None
        self.last_hint = None      # last hint said
        self.person_seen = False
        self.distance = None       # current smoothed distance in metres (shown on screen)
        self.person_depth = None   # metres from the camera to the person (shown on screen)
        self.object_depth = None   # metres from the camera to the object (shown on screen)
        self.found = False

    def _level(self, distance):
        """Level for a distance, keeping the current one unless the distance is clearly past its limit."""
        limits = [BURNING_DISTANCE,
                  max(HOT_DISTANCE, HOT_FRACTION * self.furthest),
                  max(HOT_DISTANCE + 0.3, WARM_FRACTION * self.furthest),
                  float("inf")]
        new = next(i for i, limit in enumerate(limits) if distance < limit)
        if self.level is None or new == self.level:
            return new
        if new < self.level and distance > limits[self.level - 1] - HYSTERESIS:
            return self.level   # only just closer than the limit: wait
        if new > self.level and distance < limits[self.level] + HYSTERESIS:
            return self.level   # only just further than the limit: wait
        return new

    def update(self, position, box, locator, now, can_speak=True):
        """position: person position (Kalman) or None if lost; box: last measured vest box;
        locator: ObjectLocator of the target; now: time in seconds; can_speak: False while the
        voice is still saying something (then nothing is said: it waits until the voice is free).

        Returns an event (a key of PHRASES) or None.
        """
        if self.found or locator.position is None:
            return None

        # Found: the label has been seen out of its place (the person has picked it up and lifted it).
        # If it is only hidden (someone in front of it) nothing happens
        if locator.picked_up and can_speak:   # waits for the voice to finish a word
            self.found = True
            return "found"

        if box is None:
            return None
        if position is None:
            self.history.clear()
            self.widths.clear()
            self.heights.clear()
            self.distance = None
            if self.person_seen and can_speak:  # say it only once, when the person disappears
                self.person_seen = False
                self.level = self.last_hint_time = self.last_hint = None
                return "lost"
            return None
        self.person_seen = True

        # Where is the person? The size of the vest (median of the last half second, so a shadow
        # joining it for a moment does not count) gives pixels per metre at the person's distance. The biggest
        # of the two estimates is used: turning sideways makes the vest narrower and bending makes
        # it shorter, but not both at once
        self.widths.append(box[2])
        self.heights.append(box[3])
        pixels_per_metre = max(np.median(self.widths) / VEST_WIDTH, np.median(self.heights) / VEST_HEIGHT)
        self.person_depth = self.fx / pixels_per_metre
        person_x = (position[0] - self.cx) / pixels_per_metre

        # Where is the object? Same with the size of its label
        self.object_depth = self.fx * LABEL_SIZE / locator.size
        object_x = (locator.position[0] - self.cx) * self.object_depth / self.fx

        # Distance on the floor, smoothed with the median of the last frames
        self.history.append(np.hypot(person_x - object_x, self.person_depth - self.object_depth))
        self.distance = float(np.median(self.history))
        if len(self.history) < SMOOTH_FRAMES:
            return None
        self.furthest = max(self.furthest or MIN_FURTHEST, self.distance)

        # Hint: a new level as soon as the voice is free; the same level again every REPEAT_INTERVAL
        # seconds, so the person always knows how close they are
        self.level = self._level(self.distance)
        hint = EVENTS[self.level]
        if not can_speak:
            return None
        if hint == self.last_hint and now - self.last_hint_time < REPEAT_INTERVAL:
            return None
        self.last_hint_time, self.last_hint = now, hint
        return hint