import math
import os
import time
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

CAM_INDEX = 0
WIDTH, HEIGHT = 1280, 720

BASE_WIDTH = 10.0
MIN_WIDTH = 1.5
SPEED_CAP = 1400.0
WIDTH_SMOOTH = 0.65
POS_SMOOTH = 0.45

# gesture thresholds
PINCH_ON = 0.32
PINCH_OFF = 0.48
INDEX_MIN_CURL = 0.72
EXTENDED = 0.85
CURLED = 0.70

ERASER_R = 34
ERASER_ARM = 0.30 
INK_HOLD = 0.40
INK_REPEAT = 0.55


BONE = (240, 240, 240)
FACE_DOT = (205, 205, 205)
FACE_WIRE = (150, 150, 150)
LINE_W = 1
JOINT_R = 2
TIP_R = 3
FACE_MODES = ("dots", "wire", "off")
FACE_DOT_STRIDE = 3
FACE_WIRE_STRIDE = 8

HAND_MODEL = "hand_landmarker.task"
FACE_MODEL = "face_landmarker.task"
HAND_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
FACE_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)

INKS = [
    ("blue",   (255, 120, 0)),
    ("green",  (60, 220, 60)),
    ("pink",   (200, 80, 255)),
    ("amber",  (0, 190, 255)),
    ("white",  (255, 255, 255)),
]
START_INK = {"Right": 0, "Left": 2}

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (9, 10), (10, 11), (11, 12),
    (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]

CHAINS = {
    "thumb":  (1, 2, 3, 4),
    "index":  (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring":   (13, 14, 15, 16),
    "pinky":  (17, 18, 19, 20),
}
def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def hand_scale(pts):
    return max(dist(pts[0], pts[9]), 1e-6)


def curl(pts, chain):
    mcp, pip, dip, tip = chain
    span = dist(pts[mcp], pts[tip])
    path = (dist(pts[mcp], pts[pip])
            + dist(pts[pip], pts[dip])
            + dist(pts[dip], pts[tip]))
    return span / max(path, 1e-6)


def curls(pts):
    return {name: curl(pts, chain) for name, chain in CHAINS.items()}


def palm_center(pts):
    ids = (0, 5, 9, 13, 17)
    return (int(sum(pts[i][0] for i in ids) / len(ids)),
            int(sum(pts[i][1] for i in ids) / len(ids)))


def tessellate(pts, w, h):

    try:
        subdiv = cv2.Subdiv2D((0, 0, w, h))
        inserted = 0
        for x, y in pts:
            if 0 <= x < w and 0 <= y < h:
                subdiv.insert((float(x), float(y)))
                inserted += 1
        if inserted < 3:
            return []
        raw = subdiv.getTriangleList()
    except cv2.error:
        return []

    tris = []
    for t in raw:
        tri = [(int(t[0]), int(t[1])), (int(t[2]), int(t[3])), (int(t[4]), int(t[5]))]
        if all(0 <= x < w and 0 <= y < h for x, y in tri):
            tris.append(np.array(tri, dtype=np.int32))
    return tris


def ink_segment(canvas, p0, p1, w0, w1, color):

    r1 = max(w1 / 2.0, 0.5)
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    length = math.hypot(dx, dy)
    if length < 1e-6:
        cv2.circle(canvas, p1, max(int(round(r1)), 1), color, -1, cv2.LINE_AA)
        return

    r0 = max(w0 / 2.0, 0.5)
    nx, ny = -dy / length, dx / length
    quad = np.array([
        [p0[0] + nx * r0, p0[1] + ny * r0],
        [p1[0] + nx * r1, p1[1] + ny * r1],
        [p1[0] - nx * r1, p1[1] - ny * r1],
        [p0[0] - nx * r0, p0[1] - ny * r0],
    ], dtype=np.int32)
    cv2.fillPoly(canvas, [quad], color, cv2.LINE_AA)
    cv2.circle(canvas, p1, max(int(round(r1)), 1), color, -1, cv2.LINE_AA)


def draw_hand(frame, pts):

    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], BONE, LINE_W, cv2.LINE_AA)
    for i, p in enumerate(pts):
        r = TIP_R if i in (4, 8) else JOINT_R
        cv2.circle(frame, p, r, BONE, -1, cv2.LINE_AA)


def draw_face(frame, landmarks, mode, w, h):
    if mode == "off":
        return
    if mode == "dots":
        for p in landmarks[::FACE_DOT_STRIDE]:
            cv2.circle(frame, (int(p.x * w), int(p.y * h)), 1, FACE_DOT, -1, cv2.LINE_AA)
        return
    pts = [(int(p.x * w), int(p.y * h)) for p in landmarks[::FACE_WIRE_STRIDE]]
    tris = tessellate(pts, w, h)
    if len(tris):
        cv2.polylines(frame, tris, True, FACE_WIRE, 1, cv2.LINE_AA)


def progress_ring(frame, center, radius, pct, color, thickness=2):
    cv2.circle(frame, center, radius, (110, 110, 110), 1, cv2.LINE_AA)
    if pct > 0:
        cv2.ellipse(frame, center, (radius, radius), 0,
                    -90, -90 + 360 * min(pct, 1.0), color, thickness, cv2.LINE_AA)


def merge(frame, canvas):
    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 12, 255, cv2.THRESH_BINARY_INV)
    return cv2.bitwise_or(cv2.bitwise_and(frame, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)),
                          canvas)


class Hand:
    """One hand's pen. Two of these run independently."""

    def __init__(self, label):
        self.label = label
        self.ink = START_INK.get(label, 0)
        self.pinching = False
        self.pen = None
        self.raw_prev = None
        self.width = BASE_WIDTH
        self.last_t = None
        self.palm_since = None
        self.two_since = None
        self.two_fired = 0
        self.state = "idle"

    @property
    def color(self):
        return INKS[self.ink][1]

    def classify(self, pts):
        c = curls(pts)
        gap = dist(pts[4], pts[8]) / hand_scale(pts)

        if self.pinching:
            self.pinching = gap < PINCH_OFF and c["index"] > INDEX_MIN_CURL - 0.05
        else:
            self.pinching = gap < PINCH_ON and c["index"] > INDEX_MIN_CURL
        if self.pinching:
            return "draw"

        four = ("index", "middle", "ring", "pinky")
        if all(c[f] > EXTENDED for f in four) and c["thumb"] > CURLED:
            return "erase"

        if (c["index"] > EXTENDED and c["middle"] > EXTENDED
                and c["ring"] < CURLED and c["pinky"] < CURLED):
            return "ink"

        return "up"

    def lift(self):
        self.pen = None
        self.raw_prev = None
        self.last_t = None

    def reset_holds(self, keep=None):
        if keep != "erase":
            self.palm_since = None
        if keep != "ink":
            self.two_since = None
            self.two_fired = 0

    def draw(self, canvas, frame, pts, now, base_width):
        tip = pts[8]
        if self.pen is None:
            self.pen, self.raw_prev, self.last_t = tip, tip, now
            self.width = base_width
            cv2.circle(canvas, tip, max(int(self.width / 2), 1),
                       self.color, -1, cv2.LINE_AA)
        else:
            dt = max(now - self.last_t, 1e-3)
            speed = dist(tip, self.raw_prev) / dt
            t = min(speed / SPEED_CAP, 1.0)
            target = base_width + (MIN_WIDTH - base_width) * t
            self.width += (1.0 - WIDTH_SMOOTH) * (target - self.width)

            a = 1.0 - POS_SMOOTH
            nxt = (int(self.pen[0] + a * (tip[0] - self.pen[0])),
                   int(self.pen[1] + a * (tip[1] - self.pen[1])))
            ink_segment(canvas, self.pen, nxt, self.width, self.width, self.color)
            self.pen, self.raw_prev, self.last_t = nxt, tip, now

        cv2.circle(frame, tip, max(int(self.width / 2) + 5, 7), BONE, 1, cv2.LINE_AA)
        self.state = f"draw w={self.width:4.1f}"

    def erase(self, canvas, frame, pts, now, radius):
        self.lift()
        center = palm_center(pts)
        self.palm_since = self.palm_since or now
        held = now - self.palm_since
        if held < ERASER_ARM:
            progress_ring(frame, center, radius, held / ERASER_ARM, BONE)
            self.state = "eraser arming"
        else:
            cv2.circle(canvas, center, radius, (0, 0, 0), -1)
            cv2.circle(frame, center, radius, BONE, 2, cv2.LINE_AA)
            self.state = "erasing"

    def next_ink(self, frame, pts, now):
        self.lift()
        self.two_since = self.two_since or now
        held = now - self.two_since

        first = self.two_fired == 0 and held >= INK_HOLD
        again = self.two_fired > 0 and held >= INK_HOLD + self.two_fired * INK_REPEAT
        if first or again:
            self.ink = (self.ink + 1) % len(INKS)
            self.two_fired += 1

        if self.two_fired == 0:
            progress_ring(frame, pts[8], 22, held / INK_HOLD, BONE)
            self.state = "next ink..."
        else:
            cv2.circle(frame, pts[8], 22, BONE, 1, cv2.LINE_AA)
            self.state = f"ink {INKS[self.ink][0]}"

class AirCanvas:
    WINDOW = "Air Canvas v4"

    def __init__(self):
        self.canvas = None
        self.hands = {}
        self.base_width = BASE_WIDTH
        self.eraser_r = ERASER_R
        self.face_mode = FACE_MODES[0]
        self.quit = False
        self.buttons = []

    def layout_buttons(self, w):
        bw, bh, pad = 100, 36, 14
        self.buttons = [
            (w - bw - pad, pad, bw, bh, "QUIT", "quit"),
            (w - 2 * bw - 2 * pad, pad, bw, bh, "CLEAR", "clear"),
        ]

    def draw_buttons(self, frame):
        for x, y, w, h, label, _ in self.buttons:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (30, 30, 30), -1)
            cv2.rectangle(frame, (x, y), (x + w, y + h), BONE, 1)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.putText(frame, label, (x + (w - tw) // 2, y + (h + th) // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, BONE, 1, cv2.LINE_AA)

    def on_mouse(self, event, mx, my, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        for x, y, w, h, _, action in self.buttons:
            if x <= mx <= x + w and y <= my <= y + h:
                if action == "quit":
                    self.quit = True
                elif action == "clear" and self.canvas is not None:
                    self.canvas[:] = 0

    def draw_hud(self, frame, fps):
        h = frame.shape[0]
        x, y, s, gap = 14, 14, 20, 6
        actives = {hand.ink for hand in self.hands.values()}
        for i, (_, color) in enumerate(INKS):
            cx = x + i * (s + gap)
            cv2.rectangle(frame, (cx, y), (cx + s, y + s), color, -1)
            if i in actives:
                cv2.rectangle(frame, (cx - 3, y - 3), (cx + s + 3, y + s + 3), BONE, 1)

        row = y + s + 22
        for hand in self.hands.values():
            cv2.putText(frame, f"{hand.label:<6} {INKS[hand.ink][0]:<6} {hand.state}",
                        (x, row), cv2.FONT_HERSHEY_SIMPLEX, 0.5, BONE, 1, cv2.LINE_AA)
            row += 20

        cv2.putText(frame, f"base {self.base_width:.0f}   eraser {self.eraser_r}   "
                           f"face {self.face_mode}   {fps:4.1f} fps",
                    (14, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, BONE, 1, cv2.LINE_AA)

    def run(self):
        hand_path = ensure_model(HAND_MODEL, HAND_URL)
        face_path = ensure_model(FACE_MODEL, FACE_URL)

        cap = cv2.VideoCapture(CAM_INDEX)
        if not cap.isOpened():
            raise SystemExit(f"Could not open camera {CAM_INDEX}. Try another CAM_INDEX.")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

        hand_opts = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=hand_path),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.7,
            min_tracking_confidence=0.6,
        )
        face_opts = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=face_path),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
        )

        cv2.namedWindow(self.WINDOW)
        cv2.setMouseCallback(self.WINDOW, self.on_mouse)

        frame_idx = 0
        fps, fps_t = 0.0, time.time()

        with vision.HandLandmarker.create_from_options(hand_opts) as hand_lm, \
                vision.FaceLandmarker.create_from_options(face_opts) as face_lm:
            while not self.quit:
                ok, frame = cap.read()
                if not ok:
                    break

                frame = cv2.flip(frame, 1)
                h, w = frame.shape[:2]
                if self.canvas is None:
                    self.canvas = np.zeros_like(frame)
                    self.layout_buttons(w)

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                frame_idx += 1
                ts = frame_idx * 33

                hand_res = hand_lm.detect_for_video(mp_img, ts)
                face_on = self.face_mode != "off"
                face_res = face_lm.detect_for_video(mp_img, ts) if face_on else None

                now = time.time()

                # ---- face: cosmetic only, nothing reads it
                if face_res and face_res.face_landmarks:
                    draw_face(frame, face_res.face_landmarks[0], self.face_mode, w, h)

                # ---- hands: one Hand per handedness label
                seen = []
                for i, lm in enumerate(hand_res.hand_landmarks or []):
                    try:
                        label = hand_res.handedness[i][0].category_name
                    except (IndexError, AttributeError):
                        label = f"hand{i}"
                    if label in seen:                   # guard a duplicated label
                        label = f"{label}2"
                    seen.append(label)

                    hand = self.hands.setdefault(label, Hand(label))
                    pts = [(int(p.x * w), int(p.y * h)) for p in lm]
                    gesture = hand.classify(pts)
                    draw_hand(frame, pts)

                    if gesture == "draw":
                        hand.reset_holds()
                        hand.draw(self.canvas, frame, pts, now, self.base_width)
                    elif gesture == "erase":
                        hand.reset_holds(keep="erase")
                        hand.erase(self.canvas, frame, pts, now, self.eraser_r)
                    elif gesture == "ink":
                        hand.reset_holds(keep="ink")
                        hand.next_ink(frame, pts, now)
                    else:
                        hand.reset_holds()
                        hand.lift()
                        hand.state = "pen up"

                for label, hand in self.hands.items():
                    if label not in seen:
                        hand.lift()
                        hand.pinching = False
                        hand.state = "away"

                out = merge(frame, self.canvas)
                self.draw_buttons(out)
                fps = 0.9 * fps + 0.1 * (1.0 / max(now - fps_t, 1e-6))
                fps_t = now
                self.draw_hud(out, fps)

                cv2.imshow(self.WINDOW, out)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key == ord("c"):
                    self.canvas[:] = 0
                elif key == ord("s"):
                    name = f"air_canvas_{int(time.time())}.png"
                    cv2.imwrite(name, out)
                    print("saved", name)
                elif key == ord("f"):
                    i = FACE_MODES.index(self.face_mode)
                    self.face_mode = FACE_MODES[(i + 1) % len(FACE_MODES)]
                elif key == ord("["):
                    self.base_width = max(MIN_WIDTH + 1, self.base_width - 2)
                elif key == ord("]"):
                    self.base_width = min(80.0, self.base_width + 2)
                elif key == ord("-"):
                    self.eraser_r = max(10, self.eraser_r - 5)
                elif key == ord("="):
                    self.eraser_r = min(150, self.eraser_r + 5)

        cap.release()
        cv2.destroyAllWindows()


def ensure_model(filename, url):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), filename)
    if not os.path.exists(path):
        print(f"Downloading {filename} ...")
        urllib.request.urlretrieve(url, path)
        print("Saved to", path)
    return path
if __name__ == "__main__":
    AirCanvas().run()