import math
import os
import time
import wave

import cv2
import mediapipe as mp
import numpy as np
import sounddevice as sd
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from handtracker import (CAM_INDEX, WIDTH, HEIGHT, BONE, HAND_MODEL, HAND_URL,
                         Hand, dist, ensure_model, hand_scale)

# low to high, these always sound good together
NOTES = ["A2", "C3", "D3", "E3", "G3", "A3", "C4", "D4", "E4", "G4", "A4"]
STRING_COLOR = (120, 200, 255)

SHORTEST = 100       # pixels, anything smaller is not a string
MIN_SPEED = 1.0      # hand lengths per second, slower than this is just a shaky hand
FULL_SPEED = 12.0
MAX_JUMP = 3.0       # hand lengths in one frame, more than this is a tracking mistake
CLEAR_HOLD = 0.5     # seconds to hold a peace sign


class Guitar:
    """Plays the recorded guitar notes, as many at once as needed."""

    def __init__(self):
        self.sounds = [self.load(name) for name in NOTES]
        self.playing = []
        self.stream = sd.OutputStream(samplerate=44100, channels=1,
                                      latency="low", callback=self.fill)
        self.stream.start()

    def load(self, name):
        folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sounds")
        with wave.open(os.path.join(folder, name + ".wav")) as f:
            data = np.frombuffer(f.readframes(f.getnframes()), dtype=np.int16)
        return data.astype(np.float32) / 32768

    def pluck(self, note, volume):
        self.playing.append([self.sounds[note] * volume, 0])

    def fill(self, out, frames, time_info, status):
        out[:] = 0
        for voice in list(self.playing):
            sound, pos = voice
            chunk = sound[pos:pos + frames]
            out[:len(chunk), 0] += chunk
            voice[1] += frames
        # every sound is the same length, so the oldest one always ends first
        while self.playing and self.playing[0][1] >= len(self.playing[0][0]):
            self.playing.pop(0)
        np.tanh(out, out=out)       # keeps loud strums from crackling


class String:
    def __init__(self, a, b, note):
        self.a, self.b, self.note = a, b, note
        self.hit = 0.0
        self.power = 0.0

    def draw(self, frame, now):
        age = now - self.hit
        swing = 22 * self.power * math.exp(-3 * age) * math.sin(age * 45)
        length = dist(self.a, self.b)
        nx = -(self.b[1] - self.a[1]) / length
        ny = (self.b[0] - self.a[0]) / length
        pts = []
        for i in range(25):
            t = i / 24
            off = swing * math.sin(math.pi * t)
            pts.append((self.a[0] + (self.b[0] - self.a[0]) * t + nx * off,
                        self.a[1] + (self.b[1] - self.a[1]) * t + ny * off))
        cv2.polylines(frame, [np.array(pts, dtype=np.int32)], False,
                      STRING_COLOR, 2, cv2.LINE_AA)
        cv2.circle(frame, self.a, 4, BONE, -1, cv2.LINE_AA)
        cv2.circle(frame, self.b, 4, BONE, -1, cv2.LINE_AA)


def side(a, b, p):
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) > 0


def crosses(p0, p1, a, b):
    return side(a, b, p0) != side(a, b, p1) and side(p0, p1, a) != side(p0, p1, b)


def peace_sign(pts):
    """A finger is up when its tip is farther from the wrist than its middle joint."""
    up = [dist(pts[0], pts[tip]) > dist(pts[0], pts[tip - 2]) for tip in (8, 12, 16, 20)]
    return up == [True, True, False, False]


def note_for(length, w):
    """Long strings are low, short strings are high, like a real one."""
    t = (length - SHORTEST) / (0.7 * w - SHORTEST)
    t = min(max(t, 0.0), 1.0)
    return round((1 - t) * (len(NOTES) - 1))


class AirGuitar:
    WINDOW = "Air Guitar"

    def __init__(self, guitar):
        self.guitar = guitar
        self.strings = []
        self.hands = {}
        self.last = {}          # where each index finger was in the last frame
        self.stretch = None     # the string being pulled out right now
        self.peace = {}         # when each hand started its peace sign

    def pluck(self, string, volume, now):
        self.guitar.pluck(string.note, volume)
        string.hit, string.power = now, volume

    def update(self, seen, now, w):
        """seen is {hand name: its 21 points}"""
        pinching = [pts[8] for label, pts in seen.items()
                    if self.hands.setdefault(label, Hand(label)).classify(pts) == "draw"]
        self.peace = {label: self.peace.get(label, now) for label, pts in seen.items()
                      if peace_sign(pts) and not self.hands[label].pinching}

        if len(pinching) == 2:
            self.stretch = pinching
        elif self.stretch and len(seen) != 1:       # one hand missing: wait for it
            a, b = self.stretch
            self.stretch = None
            if dist(a, b) > SHORTEST:
                string = String(a, b, note_for(dist(a, b), w))
                self.strings.append(string)
                self.pluck(string, 0.5, now)

        for label, pts in seen.items():
            tip = pts[8]
            if self.hands[label].pinching or self.stretch:
                self.last.pop(label, None)
                continue
            if label in self.last:
                old, old_t = self.last[label]
                moved = dist(tip, old) / hand_scale(pts)
                speed = moved / max(now - old_t, 1e-3)
                if speed > MIN_SPEED and moved < MAX_JUMP:
                    for s in self.strings:
                        if now - s.hit > 0.1 and crosses(old, tip, s.a, s.b):
                            self.pluck(s, min(max(speed / FULL_SPEED, 0.25), 1.0), now)
                            self.peace.pop(label, None)     # strumming, not a peace sign
            self.last[label] = (tip, now)

        for label in list(self.last):
            if label not in seen:
                del self.last[label]

        if any(now - start > CLEAR_HOLD for start in self.peace.values()):
            self.strings = []

    def draw(self, frame, seen, now):
        for pts in seen.values():
            for i in (4, 8, 12, 16, 20):        # fingertips, index is the one that plays
                cv2.circle(frame, pts[i], 14 if i == 8 else 7, BONE, 2 if i == 8 else 1,
                           cv2.LINE_AA)
        for s in self.strings:
            s.draw(frame, now)
        if self.stretch:
            cv2.line(frame, *self.stretch, STRING_COLOR, 1, cv2.LINE_AA)
        cv2.putText(frame, "pinch both hands, pull apart, let go = new string    "
                           "peace sign = clear    Q quit", (14, frame.shape[0] - 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, BONE, 1, cv2.LINE_AA)

    def run(self):
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(
                model_asset_path=ensure_model(HAND_MODEL, HAND_URL)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.7,
            min_tracking_confidence=0.6,
        )
        cap = cv2.VideoCapture(CAM_INDEX)
        if not cap.isOpened():
            raise SystemExit(f"Could not open camera {CAM_INDEX}. Try another CAM_INDEX.")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

        frame_idx = 0
        with vision.HandLandmarker.create_from_options(options) as tracker:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frame = cv2.flip(frame, 1)
                h, w = frame.shape[:2]
                image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                 data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                frame_idx += 1
                result = tracker.detect_for_video(image, frame_idx * 33)

                seen = {}
                for lm, side_info in zip(result.hand_landmarks, result.handedness):
                    label = side_info[0].category_name
                    if label in seen:
                        label += "2"
                    seen[label] = [(int(p.x * w), int(p.y * h)) for p in lm]

                now = time.time()
                self.update(seen, now, w)
                self.draw(frame, seen, now)
                cv2.imshow(self.WINDOW, frame)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key == ord("c"):
                    self.strings = []

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    AirGuitar(Guitar()).run()
