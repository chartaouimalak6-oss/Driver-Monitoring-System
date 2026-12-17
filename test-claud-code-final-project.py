"""Driver Monitoring System using only a webcam (or a video file).

python dms.py               webcam, desktop window (press q to quit)
python dms.py video.mp4     analyse a recorded video
python dms.py --web         dashboard on http://127.0.0.1:5000
"""
import math
import sys
import threading
import time
from collections import deque

import cv2
import mediapipe as mp
import numpy as np
from ultralytics import YOLO

RIGHT_EYE = [33, 160, 158, 133, 153, 144]   # p1..p6 in Face Mesh
LEFT_EYE = [362, 385, 387, 263, 373, 380]
POSE_IDS = [1, 152, 33, 263, 61, 291]       # nose, chin, eye corners, mouth corners
MODEL_3D = np.array([(0, 0, 0), (0, 330, 65), (-225, -170, 135),
                     (225, -170, 135), (-150, 150, 125), (150, 150, 125)], dtype=float)


def dist(a, b):
    return float(np.linalg.norm(a - b))


def ear(pts, ids):
    p1, p2, p3, p4, p5, p6 = (pts[i] for i in ids)
    return (dist(p2, p6) + dist(p3, p5)) / (2 * dist(p1, p4) + 1e-6)


def head_yaw(pts, w, h):
    image_pts = np.array([pts[i] for i in POSE_IDS], dtype=float)
    cam = np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]], dtype=float)
    ok, rvec, _ = cv2.solvePnP(MODEL_3D, image_pts, cam, np.zeros(4),
                               np.zeros((3, 1)), np.array([[0.0], [0.0], [1500.0]]),
                               useExtrinsicGuess=True)
    if not ok:
        return 0.0
    angles = cv2.RQDecomp3x3(cv2.Rodrigues(rvec)[0])[0]   # (pitch, yaw, roll) degrees
    return angles[1]


class Timer:
    """Seconds during which a condition has been continuously true."""
    def __init__(self):
        self.start = None

    def update(self, condition, now):
        if not condition:
            self.start = None
            return 0.0
        if self.start is None:
            self.start = now
        return now - self.start


class Perclos:
    """Fraction of time the eyes were closed over the last 60 s."""
    def __init__(self, window=60.0):
        self.window = window
        self.samples = deque()      # (time, duration, closed)
        self.last = None

    def update(self, closed, now):
        dt = 0.0 if self.last is None else min(now - self.last, 0.5)
        self.last = now
        self.samples.append((now, dt, closed))
        while self.samples and now - self.samples[0][0] > self.window:
            self.samples.popleft()
        total = sum(d for _, d, _ in self.samples)
        if total < 10:              # not enough history yet
            return 0.0
        return sum(d for _, d, c in self.samples if c) / total


def beep():
    try:
        import winsound
        winsound.Beep(2000, 400)
    except ImportError:
        print("\a", end="", flush=True)


def frames(source=0):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video source: {source}")
    is_file = isinstance(source, str)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30

    mesh = mp.solutions.face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True)
    hands = mp.solutions.hands.Hands(max_num_hands=2)
    yolo = YOLO("yolov8n.pt")       # downloaded automatically the first time

    perclos = Perclos()
    eyes_t, yaw_t, ear_t, mouth_t, risk_t = (Timer() for _ in range(5))
    calib, calib_start = [], None
    threshold, yaw_zero = 0.25, 0.0
    smooth_yaw, yolo_risk, n, last_beep = 0.0, 0, 0, 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if not is_file:
            frame = cv2.flip(frame, 1)
        n += 1
        now = n / fps if is_file else time.monotonic()
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        if n % 5 == 1:              # YOLO is slow: run it 1 frame out of 5
            found = yolo(frame, classes=[63, 67, 73], conf=0.45, verbose=False)[0]
            classes = [int(c) for c in found.boxes.cls]
            yolo_risk = 2 if 67 in classes else (1 if classes else 0)

        face = mesh.process(rgb).multi_face_landmarks
        hand = hands.process(rgb).multi_hand_landmarks

        if not face:
            perclos.last = None
            for t in (eyes_t, yaw_t, ear_t, mouth_t):
                t.start = None
            text, color = "NO FACE", (0, 165, 255)
            cv2.putText(frame, text, (15, 35), 0, 1, color, 2)
            yield frame
            continue

        pts = np.array([(p.x * w, p.y * h) for p in face[0].landmark])
        e = (ear(pts, RIGHT_EYE) + ear(pts, LEFT_EYE)) / 2
        raw_yaw = head_yaw(pts, w, h)

        # Calibration: 3 s looking straight ahead with eyes open
        if calib_start is None:
            calib_start = now
        if now - calib_start < 3:
            calib.append((e, raw_yaw))
            cv2.putText(frame, "CALIBRATING: look ahead", (15, 35), 0, 1, (0, 255, 255), 2)
            yield frame
            continue
        if calib:
            threshold = 0.75 * float(np.median([c[0] for c in calib]))
            yaw_zero = float(np.median([c[1] for c in calib]))
            calib = []

        smooth_yaw = 0.25 * (raw_yaw - yaw_zero) + 0.75 * smooth_yaw
        turned = abs(smooth_yaw) > 30
        closed = e < threshold and not turned     # EAR is unreliable in profile

        closed_s = eyes_t.update(closed, now)
        p = perclos.update(closed, now)
        away_s = yaw_t.update(turned, now)

        near_ear = near_mouth = False
        for one in hand or []:
            tip = np.array((one.landmark[8].x * w, one.landmark[8].y * h))
            near_ear |= min(dist(tip, pts[234]), dist(tip, pts[454])) / h < 0.10
            near_mouth |= dist(tip, pts[13]) / h < 0.12
        hand_ear = ear_t.update(near_ear, now) > 0.8
        hand_mouth = mouth_t.update(near_mouth, now) > 0.7
        risk_s = risk_t.update(yolo_risk == 2, now)

        # Sub-scores, each from 0 to 100
        s_fat = 0.6 * min(p / 0.4, 1) * 100 + 0.4 * min(closed_s / 1.6, 1) * 100
        s_dis = min(abs(smooth_yaw) / 30 * 50 + yolo_risk * 50, 100)
        s_comp = min(100 * hand_ear + 50 * hand_mouth, 100)
        score = 0.40 * s_fat + 0.35 * s_dis + 0.25 * s_comp

        # Decision: critical events override the weighted score
        if closed_s >= 3:
            state, color = "EMERGENCY", (0, 0, 255)
        elif closed_s >= 1.6 or p > 0.4 or risk_s > 3:
            state, color = "ALERT", (0, 0, 255)
        elif score >= 30 or p > 0.15 or away_s > 2 or hand_ear:
            state, color = "WARNING", (0, 165, 255)
        else:
            state, color = "NORMAL", (0, 200, 0)

        if state in ("ALERT", "EMERGENCY") and time.monotonic() - last_beep > 1:
            last_beep = time.monotonic()
            threading.Thread(target=beep, daemon=True).start()

        lines = [f"State: {state}", f"EAR {e:.2f} (limit {threshold:.2f})",
                 f"Closed {closed_s:.1f}s  PERCLOS {p:.0%}",
                 f"Yaw {smooth_yaw:.0f} deg", f"Score {score:.0f}/100"]
        for i, line in enumerate(lines):
            cv2.putText(frame, line, (15, 35 + 30 * i), 0, 0.8, color, 2)
        for i in RIGHT_EYE + LEFT_EYE:
            cv2.circle(frame, (int(pts[i][0]), int(pts[i][1])), 2, (255, 255, 0), -1)
        yield frame
    cap.release()


def run_web(source):
    from flask import Flask, Response
    app = Flask(__name__)

    @app.route("/")
    def index():
        return "<h1>Driver Safety Monitor</h1><img src='/video' width='800'>"

    @app.route("/video")
    def video():
        stream = (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                  + cv2.imencode(".jpg", f)[1].tobytes() + b"\r\n"
                  for f in frames(source))
        return Response(stream, mimetype="multipart/x-mixed-replace; boundary=frame")

    app.run(host="127.0.0.1", port=5000)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--web"]
    src = args[0] if args else 0
    if "--web" in sys.argv:
        run_web(src)
    else:
        for image in frames(src):
            cv2.imshow("DMS", image)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        cv2.destroyAllWindows()