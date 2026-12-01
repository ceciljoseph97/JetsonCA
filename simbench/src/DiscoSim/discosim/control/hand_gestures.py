"""Webcam hand-gesture control (MediaPipe hand landmarks -> rule-based gestures -> drive commands).

classify(lm)   21 x 3 landmarks (image coords, x right, y down) -> (gesture, pointing x in [-1, 1])
               gestures: open_palm, fist, point, victory, thumb_up, rock, none
Stabilizer     a discrete gesture fires once after `hold_s` of stable frames; again only after the hand changed or `cooldown_s`
HandGestureController
               background thread: webcam (OpenCV) -> MediaPipe (legacy `solutions.hands` if present, else the Tasks
               HandLandmarker with assets/models/hand_landmarker.task, fetched on first use) -> classify -> events
Needs `pip install mediapipe opencv-python` in the DiscoSim environment. The GUI maps gestures to commands
(configs/gesture_control.json): sit, stand, walk (continuous, steer with the finger), interact, wave, drink, ..."""
from __future__ import annotations
import json
import math
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

GESTURES = ("open_palm", "fist", "point", "victory", "thumb_up", "rock")
COMMANDS = ("none", "sit", "stand", "sit_stand", "walk", "interact", "wave", "drink", "pick_up", "point", "exercise", "fall", "sit_floor")
DEFAULT = {"camera": 0, "mirror": True, "hold_s": 0.35, "cooldown_s": 1.2, "turn_gain": 1.6,
           "map": {"fist": "sit", "open_palm": "stand", "point": "walk", "victory": "wave", "thumb_up": "interact", "rock": "drink"}}
LABEL = {"open_palm": "open palm", "fist": "fist", "point": "point (index)", "victory": "victory (V)", "thumb_up": "thumb up",
         "rock": "rock (index + pinky)", "none": "-"}
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14),
         (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


def load_config(path):
    cfg = json.loads(json.dumps(DEFAULT))
    try:
        d = json.loads(Path(path).read_text()); m = d.pop("map", {}); cfg.update(d); cfg["map"].update(m)
    except Exception:
        pass
    return cfg


def fingers(lm):
    """-> (thumb, index, middle, ring, pinky) extended flags."""
    lm = np.asarray(lm, float)[:, :2]; w = lm[0]; d = lambda i, j: float(np.linalg.norm(lm[i] - lm[j]))
    ext = [d(t, 0) > 1.12 * d(p, 0) and d(t, 0) > 1.25 * d(m, 0) for t, p, m in ((8, 6, 5), (12, 10, 9), (16, 14, 13), (20, 18, 17))]
    palm = d(0, 9)
    thumb = d(4, 17) > 1.05 * d(3, 17) and d(4, 5) > 0.42 * palm and d(4, 9) > 0.55 * palm
    return (thumb, *ext)


def classify(lm):
    if lm is None: return "none", 0.0
    lm = np.asarray(lm, float); th, ix, md, rg, pk = fingers(lm); n = ix + md + rg + pk
    v = lm[8, :2] - lm[5, :2]; px = float(np.clip(v[0] / max(np.linalg.norm(v), 1e-6), -1, 1))
    if n >= 4: return "open_palm", 0.0
    if ix and not md and not rg and not pk: return "point", px
    if ix and md and not rg and not pk: return "victory", 0.0
    if ix and pk and not md and not rg: return "rock", 0.0
    if n == 0:
        palm = float(np.linalg.norm(lm[0, :2] - lm[9, :2]))
        if lm[4, 1] < lm[5:, 1].min() - 0.2 * palm and np.linalg.norm(lm[4, :2] - lm[2, :2]) > 0.45 * palm: return "thumb_up", 0.0
        return "fist", 0.0
    return "none", 0.0


class Stabilizer:
    def __init__(self, hold_s=0.35, cooldown_s=1.2):
        self.hold, self.cool = hold_s, cooldown_s; self.cur = "none"; self.t0 = 0.0; self.fired = False; self.last = {}

    def update(self, g, t):
        """-> gesture name when it fires, else None. 'stable' = same gesture for hold_s."""
        if g != self.cur: self.cur, self.t0, self.fired = g, t, False
        if g == "none" or self.fired or t - self.t0 < self.hold: return None
        if t - self.last.get(g, -1e9) < self.cool: return None
        self.fired = True; self.last[g] = t; return g

    def stable(self, t):
        return self.cur if self.cur != "none" and t - self.t0 >= self.hold else "none"


class _Legacy:
    def __init__(self, mp):
        self.h = mp.solutions.hands.Hands(max_num_hands=1, model_complexity=0, min_detection_confidence=0.6, min_tracking_confidence=0.5)

    def __call__(self, rgb, t_ms):
        r = self.h.process(rgb)
        if not r.multi_hand_landmarks: return None
        return np.array([[p.x, p.y, p.z] for p in r.multi_hand_landmarks[0].landmark])


class _Tasks:
    def __init__(self, mp, model_dir):
        from mediapipe.tasks.python import vision, BaseOptions
        path = Path(model_dir) / "hand_landmarker.task"
        if not path.exists():
            import urllib.request
            path.parent.mkdir(parents=True, exist_ok=True); urllib.request.urlretrieve(MODEL_URL, str(path))
        opt = vision.HandLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(path)), running_mode=vision.RunningMode.VIDEO,
                                           num_hands=1, min_hand_detection_confidence=0.6, min_tracking_confidence=0.5)
        self.mp = mp; self.det = vision.HandLandmarker.create_from_options(opt)

    def __call__(self, rgb, t_ms):
        r = self.det.detect_for_video(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)), int(t_ms))
        if not r.hand_landmarks: return None
        return np.array([[p.x, p.y, p.z] for p in r.hand_landmarks[0]])


class HandGestureController:
    def __init__(self, cfg=None, model_dir="assets/models"):
        self.cfg = dict(DEFAULT, **(cfg or {})); self.model_dir = model_dir
        self.events = deque(maxlen=16); self.lock = threading.Lock(); self.running = False; self.thread = None
        self.state = {"gesture": "none", "stable": "none", "px": 0.0, "fps": 0.0, "hand": False}
        self.preview = None; self.error = None; self.backend = None

    def start(self):
        if self.running: return
        self.running = True; self.error = None; self.thread = threading.Thread(target=self._run, daemon=True, name="hand-gestures")
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread is not None: self.thread.join(timeout=2.0); self.thread = None

    def pop_events(self):
        out = []
        while self.events: out.append(self.events.popleft())
        return out

    def snapshot(self):
        with self.lock: return dict(self.state), (None if self.preview is None else self.preview.copy())

    def _run(self):
        try:
            import cv2
            import mediapipe as mp
        except Exception as ex:
            self.error = f"needs: pip install mediapipe opencv-python  ({ex.__class__.__name__}: {ex})"; self.running = False; return
        try:
            if getattr(getattr(mp, "solutions", None), "hands", None) is not None: det = _Legacy(mp); self.backend = "mediapipe solutions.hands"
            else: det = _Tasks(mp, self.model_dir); self.backend = "mediapipe tasks HandLandmarker"
        except Exception as ex:
            self.error = f"MediaPipe hand model failed: {ex}"; self.running = False; return
        cam = int(self.cfg["camera"])
        cap = cv2.VideoCapture(cam, cv2.CAP_DSHOW) if hasattr(cv2, "CAP_DSHOW") else cv2.VideoCapture(cam)
        if not cap.isOpened(): cap = cv2.VideoCapture(cam)
        if not cap.isOpened(): self.error = f"webcam {cam} could not be opened"; self.running = False; return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        stab = Stabilizer(self.cfg["hold_s"], self.cfg["cooldown_s"]); t_start = time.perf_counter(); fps = 0.0; t_prev = t_start
        try:
            while self.running:
                ok, frame = cap.read()
                if not ok: time.sleep(0.02); continue
                if self.cfg.get("mirror", True): frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB); t = time.perf_counter()
                lm = det(rgb, (t - t_start) * 1000.0)
                g, px = classify(lm); ev = stab.update(g, t)
                if ev: self.events.append(ev)
                fps = 0.9 * fps + 0.1 / max(t - t_prev, 1e-3); t_prev = t
                small = cv2.resize(rgb, (320, 240))
                if lm is not None:
                    P = (np.asarray(lm)[:, :2] * [320, 240]).astype(int)
                    for i, j in EDGES: cv2.line(small, tuple(map(int, P[i])), tuple(map(int, P[j])), (74, 158, 255), 2)
                    for q in P: cv2.circle(small, tuple(map(int, q)), 3, (255, 255, 255), -1)
                with self.lock:
                    self.state = {"gesture": g, "stable": stab.stable(t), "px": px, "fps": fps, "hand": lm is not None}
                    self.preview = small
                dt = time.perf_counter() - t
                if dt < 1 / 30: time.sleep(1 / 30 - dt)
        finally:
            cap.release()
