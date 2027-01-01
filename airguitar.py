import math
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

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
HELP = ("pinch both hands, pull apart, let go = new string    pinch an end = resize    "
        "peace sign = clear    Q quit")

TIPS = 4, 8, 12, 16, 20      # thumb to pinky
SHORTEST = 100       # pixels, anything smaller is not a string
MIN_SPEED = 1.0      # hand lengths per second, slower than this is just a shaky hand
FULL_SPEED = 12.0
MAX_JUMP = 3.0       # hand lengths in one frame, more than this is a tracking mistake
CLEAR_HOLD = 15      # frames to hold a peace sign, about half a second
GRAB = 0.5           # hand lengths, how close a pinch has to be to grab an end
TOGETHER = 0.25      # seconds, two pinches this close mean a new string, not a grab


class Guitar:
    """Plays the recorded guitar notes, as many at once as needed."""

    def __init__(self):
        self.sounds, self.playing = [], []
        for name in NOTES:
            with wave.open(str(Path(__file__).with_name("sounds") / f"{name}.wav")) as f:
                self.sounds.append(np.frombuffer(f.readframes(f.getnframes()), np.int16) / 32768)
        self.stream = sd.OutputStream(44100, channels=1, latency="low", callback=self.fill)
        self.stream.start()

    def pluck(self, note, volume):
        self.playing.append([self.sounds[note] * volume])

    def fill(self, out, frames, time_info, status):
        out[:] = 0
        for voice in list(self.playing):
            chunk, voice[0] = voice[0][:frames], voice[0][frames:]
            out[:len(chunk), 0] += chunk
        # every sound is the same length, so the oldest one always ends first
        while self.playing and not len(self.playing[0][0]):
            self.playing.pop(0)
        np.tanh(out, out=out)       # keeps loud strums from crackling


class String:
    def __init__(self, a, b):
        self.ends, self.hit, self.power = [a, b], 0.0, 0.0

    @property
    def note(self):
        """Long strings are low, short strings are high, like a real one."""
        t = (dist(*self.ends) - SHORTEST) / (0.7 * WIDTH - SHORTEST)
        return round((1 - min(max(t, 0), 1)) * (len(NOTES) - 1))

    def draw(self, frame, now):
        age = now - self.hit
        swing = 22 * self.power * math.exp(-3 * age) * math.sin(age * 45)
        a, b = np.array(self.ends)
        t = np.linspace(0, 1, 25)[:, None]
        sideways = np.array([a[1] - b[1], b[0] - a[0]]) / dist(a, b)
        pts = a + (b - a) * t + sideways * swing * np.sin(np.pi * t)
        cv2.polylines(frame, [pts.astype(np.int32)], False, STRING_COLOR, 2, cv2.LINE_AA)
        for end in self.ends:
            cv2.circle(frame, end, 4, BONE, -1, cv2.LINE_AA)


def side(a, b, p):
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) > 0


def crosses(p0, p1, a, b):
    return side(a, b, p0) != side(a, b, p1) and side(p0, p1, a) != side(p0, p1, b)


def fingers_up(pts):
    """A finger is up when its tip is farther from the wrist than its middle joint."""
    return [tip for tip in TIPS[1:] if dist(pts[0], pts[tip]) > dist(pts[0], pts[tip - 2])]


def name_hands(found, before):
    """Left and right get mixed up when hands are close, so go by where each one last was."""
    def moved(names):
        return sum(dist(pts[9], before[n][9]) if n in before else WIDTH / 3
                   for n, pts in zip(names, found))
    return dict(zip(min((0, 1), (1, 0), key=moved), found))


class AirGuitar:
    def __init__(self, guitar):
        self.guitar = guitar
        self.strings = []
        self.hands = Hand(0), Hand(1)
        self.last = {}          # where each open finger was in the last frame
        self.stretch = None     # both ends of the string being pulled out right now
        self.held = None        # (hand, string, which end, since when) while resizing
        self.peace = 0          # how many frames the peace sign has been up

    def pluck(self, string, volume, now):
        self.guitar.pluck(string.note, volume)
        string.hit, string.power = now, volume

    def grab(self, name, pts, now):
        def gap(end):
            return dist(pts[8], end[0].ends[end[1]])
        end = min(((s, i) for s in self.strings for i in (0, 1)), key=gap, default=None)
        if end and gap(end) < GRAB * hand_scale(pts):
            self.held = name, *end, now

    def update(self, seen, now):
        """seen is {0 or 1: that hand's 21 points}"""
        pinches = []
        for name, pts in seen.items():
            was_pinching = self.hands[name].pinching
            if self.hands[name].classify(pts) == "draw":
                pinches.append(pts[8])
                if was_pinching or self.stretch:
                    continue
                if not self.held:
                    self.grab(name, pts, now)
                elif now - self.held[3] < TOGETHER:
                    self.held = None

        if self.held and self.held[0] in seen:
            name, string, i, since = self.held
            if not self.hands[name].pinching:
                self.held = None
            elif now - since > TOGETHER and dist(seen[name][8], string.ends[1 - i]) > SHORTEST:
                string.ends[i] = seen[name][8]

        if len(pinches) == 2 and not self.held:
            self.stretch = pinches
        elif self.stretch and len(seen) != 1:       # one hand missing: wait for it
            string, self.stretch = String(*self.stretch), None
            if dist(*string.ends) > SHORTEST:
                self.strings.append(string)
                self.pluck(string, 0.5, now)

        up = not pinches and any(fingers_up(pts) == [8, 12] for pts in seen.values())
        self.peace = self.peace + 1 if up else 0

        last, self.last = self.last, {}
        for name, pts in seen.items():
            # while one hand holds a string the other always plays, even if it looks pinched
            busy = name == self.held[0] if self.held else self.hands[name].pinching
            if busy or self.stretch:
                continue
            up = fingers_up(pts)
            # a tucked thumb is hard to spot, but the ring finger is always folded with it
            for tip in up + [4] * (16 in up):
                self.last[name, tip] = pts[tip], now
            for tip in TIPS:
                old, old_t = last.get((name, tip), (pts[tip], now))
                moved = dist(pts[tip], old) / hand_scale(pts)
                speed = moved / max(now - old_t, 1e-3)
                for s in self.strings:
                    if (speed > MIN_SPEED and moved < MAX_JUMP and now - s.hit > 0.1
                            and crosses(old, pts[tip], *s.ends)):
                        self.pluck(s, min(max(speed / FULL_SPEED, 0.25), 1.0), now)
                        self.peace = 0      # strumming, not a peace sign

        if self.peace > CLEAR_HOLD:
            self.strings = []

    def draw(self, frame, seen, now):
        for pts in seen.values():
            for tip in TIPS:
                cv2.circle(frame, pts[tip], 10, BONE, 2, cv2.LINE_AA)
        for s in self.strings:
            s.draw(frame, now)
        if self.stretch:
            cv2.line(frame, *self.stretch, STRING_COLOR, 1, cv2.LINE_AA)
        cv2.putText(frame, HELP, (14, frame.shape[0] - 16),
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
        before = {}

        def look(frame_idx):
            """Reads one camera frame and finds the hands in it."""
            ok, frame = cap.read()
            if not ok:
                return None
            now = time.time()
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            image = mp.Image(image_format=mp.ImageFormat.SRGB,
                             data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            found = tracker.detect_for_video(image, frame_idx * 33).hand_landmarks
            seen = name_hands([[(int(p.x * w), int(p.y * h)) for p in lm] for lm in found], before)
            before.update(seen)
            return frame, seen, now

        # the next frame is read while this one is shown, otherwise the camera skips frames
        with vision.HandLandmarker.create_from_options(options) as tracker, \
                ThreadPoolExecutor(1) as camera:
            frame_idx, key, coming = 1, -1, camera.submit(look, 1)
            while key not in (ord("q"), 27) and (got := coming.result()):
                frame_idx += 1
                coming = camera.submit(look, frame_idx)
                self.update(*got[1:])
                self.draw(got[0], got[1], time.time())
                cv2.imshow("Air Guitar", got[0])
                key = cv2.waitKey(1) & 0xFF
                if key == ord("c"):
                    self.strings = []

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    AirGuitar(Guitar()).run()
