
import cv2
import mediapipe as mp
import numpy as np
import math
import time
import threading

from collections import deque
from flask import Flask, render_template, Response, jsonify
from ultralytics import YOLO


# =====================================================
# 1. FLASK
# =====================================================

app = Flask(__name__)


# =====================================================
# 2. CONFIGURATION
# =====================================================

CALIBRATION_SECONDS = 3.0
YOLO_EVERY_N_FRAMES = 5

WINDOW_SECONDS = 60.0

YAW_THRESHOLD = 30
PITCH_THRESHOLD = 20

# Calibration validation
MIN_CALIBRATION_EAR = 0.12
MIN_CALIBRATION_SAMPLES = 15


# =====================================================
# 3. SHARED DATA
# =====================================================

data_lock = threading.Lock()

latest_frame = None

metrics = {
    "face": False,
    "calibration": "WAITING",
    "calibration_progress": 0,

    "status": "INITIALIZING",
    "risk_score": 0,
    "fatigue_score": 0,
    "distraction_score": 0,
    "behavior_score": 0,

    "ear": 0,
    "ear_threshold": 0,
    "perclos": 0,

    "eye_state": "UNKNOWN",
    "closed_seconds": 0,

    "yaw": 0,
    "pitch": 0,
    "roll": 0,
    "head_direction": "UNKNOWN",

    "phone_detected": False,
    "object_detected": False,

    "hand_near_ear": False,
    "hand_near_mouth": False,

    "message": "Starting DMS..."
}


# =====================================================
# 4. CAMERA
# =====================================================

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Cannot open webcam. Check camera connection.")


# =====================================================
# 5. MEDIAPIPE
# =====================================================

mp_face_mesh = mp.solutions.face_mesh
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_EYE = [362, 385, 387, 263, 373, 380]

POSE_IDS = [1, 152, 33, 263, 61, 291]

MODEL_3D = np.array([
    (0, 0, 0),
    (0, 330, 65),
    (-225, 170, -135),
    (225, 170, -135),
    (-150, -150, -125),
    (150, -150, -125)
], dtype=np.float64)

contour_style = mp_drawing.DrawingSpec(
    color=(0, 255, 0),
    thickness=1,
    circle_radius=1
)


# =====================================================
# 6. YOLO
# =====================================================

print("Loading YOLOv8...")

model = YOLO("yolov8n.pt")

print("YOLO loaded successfully!")


# =====================================================
# 7. HELPER FUNCTIONS
# =====================================================

def distance(p1, p2):
    return math.hypot(
        float(p1[0]) - float(p2[0]),
        float(p1[1]) - float(p2[1])
    )


def calculate_ear(points, ids):

    p1, p2, p3, p4, p5, p6 = (
        points[i] for i in ids
    )

    return (
        distance(p2, p6) + distance(p3, p5)
    ) / (2 * distance(p1, p4) + 1e-6)


def normalize_pitch(angle):

    if angle > 90:
        angle -= 180
    elif angle < -90:
        angle += 180

    return float(angle)


def estimate_head_pose(points, width, height):

    image_points = np.array(
        [points[i] for i in POSE_IDS],
        dtype=np.float64
    )

    focal_length = width

    camera_matrix = np.array([
        [focal_length, 0, width / 2],
        [0, focal_length, height / 2],
        [0, 0, 1]
    ], dtype=np.float64)

    distortion = np.zeros((4, 1))

    success, rvec, tvec = cv2.solvePnP(
        MODEL_3D,
        image_points,
        camera_matrix,
        distortion,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    if not success:
        return None

    rotation_matrix, _ = cv2.Rodrigues(rvec)

    angles = cv2.RQDecomp3x3(rotation_matrix)[0]

    pitch = normalize_pitch(angles[0])
    yaw = float(angles[1])
    roll = float(angles[2])

    return pitch, yaw, roll


# =====================================================
# 8. TIMER
# =====================================================

class Timer:

    def __init__(self):
        self.start = None

    def update(self, condition, now):

        if not condition:
            self.start = None
            return 0.0

        if self.start is None:
            self.start = now

        return now - self.start

    def reset(self):
        self.start = None


# =====================================================
# 9. PERCLOS
# =====================================================

class Perclos:

    def __init__(self, window=60.0):

        self.window = window
        self.samples = deque()
        self.last = None

    def update(self, closed, now):

        dt = (
            0.0 if self.last is None
            else min(now - self.last, 0.5)
        )

        self.last = now

        if dt > 0:
            self.samples.append((now, dt, closed))

        cutoff = now - self.window

        while self.samples and self.samples[0][0] < cutoff:
            self.samples.popleft()

        total = sum(d for _, d, _ in self.samples)

        if total < 10:
            return 0.0

        closed_time = sum(
            d for _, d, c in self.samples if c
        )

        return closed_time / total

    def reset(self):
        self.samples.clear()
        self.last = None


# =====================================================
# 10. SOUND ALARM
# =====================================================

def beep():

    try:
        import winsound
        winsound.Beep(2000, 400)

    except (ImportError, RuntimeError):
        print("\a", end="", flush=True)


# =====================================================
# 11. DMS PROCESSING
# =====================================================

def dms_worker():

    global latest_frame

    frame_count = 0
    previous_time = None

    # Calibration
    calibration_start = None
    calibration_samples = []

    ear_threshold = None
    yaw_zero = 0.0

    smooth_yaw = 0.0
    smooth_pitch = 0.0

    # Timers
    eyes_timer = Timer()
    yaw_timer = Timer()
    ear_timer = Timer()
    mouth_timer = Timer()
    phone_timer = Timer()

    perclos = Perclos()

    last_phone_boxes = []
    yolo_risk = 0

    last_beep = 0.0

    while True:

        success, frame = camera.read()

        if not success:
            time.sleep(0.02)
            continue

        frame = cv2.flip(frame, 1)

        now = time.monotonic()

        dt = (
            0.0 if previous_time is None
            else min(now - previous_time, 0.5)
        )

        previous_time = now
        frame_count += 1

        height, width = frame.shape[:2]

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        # =============================================
        # A. YOLO OBJECT DETECTION
        # =============================================

        if frame_count % YOLO_EVERY_N_FRAMES == 1:

            last_phone_boxes = []
            yolo_risk = 0

            try:

                result = model(
                    frame,
                    classes=[63, 67, 73],
                    conf=0.45,
                    verbose=False
                )[0]

                detected_classes = []

                for box in result.boxes:

                    class_id = int(box.cls[0])
                    class_name = model.names[class_id]

                    detected_classes.append(class_id)

                    x1, y1, x2, y2 = map(
                        int, box.xyxy[0]
                    )

                    confidence = float(box.conf[0])

                    last_phone_boxes.append(
                        (
                            x1, y1, x2, y2,
                            confidence,
                            class_name
                        )
                    )

                # COCO: 67 = cell phone
                # 63 = laptop, 73 = book
                yolo_risk = (
                    2 if 67 in detected_classes
                    else 1 if detected_classes
                    else 0
                )

            except Exception as error:
                print("YOLO error:", error)

        phone_detected = any(
            item[5] == "cell phone"
            for item in last_phone_boxes
        )

        object_detected = len(last_phone_boxes) > 0

        for x1, y1, x2, y2, confidence, name in last_phone_boxes:

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 0, 255),
                2
            )

            cv2.putText(
                frame,
                f"{name} {confidence:.2f}",
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2
            )

        # =============================================
        # B. MEDIAPIPE FACE AND HANDS
        # =============================================

        face_results = face_mesh.process(rgb)
        hand_results = hands.process(rgb)

        face_detected = bool(
            face_results.multi_face_landmarks
        )

        if not face_detected:

            # Do not interpret a missing face as closed eyes
            perclos.reset()

            eyes_timer.reset()
            yaw_timer.reset()
            ear_timer.reset()
            mouth_timer.reset()
            phone_timer.reset()

            calibration_start = None
            calibration_samples = []

            ear_threshold = None
            yaw_zero = 0.0

            smooth_yaw = 0.0
            smooth_pitch = 0.0

            state = "NO FACE"
            fatigue_score = 0
            distraction_score = 0
            behavior_score = 0
            risk_score = 0

            with data_lock:

                metrics.update({
                    "face": False,
                    "calibration": "WAITING",
                    "calibration_progress": 0,
                    "status": state,
                    "risk_score": 0,
                    "fatigue_score": 0,
                    "distraction_score": 0,
                    "behavior_score": 0,
                    "eye_state": "UNKNOWN",
                    "closed_seconds": 0,
                    "phone_detected": phone_detected,
                    "object_detected": object_detected,
                    "message": "Please position your face in the camera"
                })

            cv2.putText(
                frame,
                "FACE NOT DETECTED",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

        else:

            face_landmark = face_results.multi_face_landmarks[0]

            landmarks = face_landmark.landmark

            points = np.array([
                (p.x * width, p.y * height)
                for p in landmarks
            ], dtype=np.float64)

           

            # =========================================
            # C. EAR
            # =========================================

            right_ear = calculate_ear(points, RIGHT_EYE)
            left_ear = calculate_ear(points, LEFT_EYE)

            average_ear = (right_ear + left_ear) / 2

            # =========================================
            # D. HEAD POSE
            # =========================================

            pose = estimate_head_pose(
                points, width, height
            )

            if pose is not None:

                raw_pitch, raw_yaw, roll = pose

            else:

                raw_pitch = 0.0
                raw_yaw = 0.0
                roll = 0.0

            # =========================================
            # E. CALIBRATION
            # =========================================

            if calibration_start is None:

                calibration_start = now
                calibration_samples = []

            calibration_elapsed = now - calibration_start

            if ear_threshold is None:

                # Collect only plausible open-eye samples
                if average_ear >= MIN_CALIBRATION_EAR:

                    calibration_samples.append(
                        (average_ear, raw_yaw, raw_pitch)
                    )

                progress = min(
                    100,
                    int(
                        calibration_elapsed /
                        CALIBRATION_SECONDS * 100
                    )
                )

                cv2.putText(
                    frame,
                    "CALIBRATING: LOOK STRAIGHT, EYES OPEN",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 255),
                    2
                )

                if calibration_elapsed >= CALIBRATION_SECONDS:

                    if len(calibration_samples) >= MIN_CALIBRATION_SAMPLES:

                        median_ear = float(np.median([
                            sample[0]
                            for sample in calibration_samples
                        ]))

                        # Reject a poor calibration
                        if median_ear >= MIN_CALIBRATION_EAR:

                            ear_threshold = max(
                                0.10,
                                min(0.75 * median_ear, 0.25)
                            )

                            yaw_zero = float(np.median([
                                sample[1]
                                for sample in calibration_samples
                            ]))

                            smooth_yaw = 0.0
                            smooth_pitch = 0.0

                            perclos.reset()

                            eyes_timer.reset()
                            yaw_timer.reset()
                            ear_timer.reset()
                            mouth_timer.reset()
                            phone_timer.reset()

                            print(
                                "Calibration complete. EAR threshold:",
                                round(ear_threshold, 3)
                            )

                        else:
                            calibration_start = now
                            calibration_samples = []

                    else:
                        calibration_start = now
                        calibration_samples = []

                with data_lock:

                    metrics.update({
                        "face": True,
                        "calibration": "IN PROGRESS",
                        "calibration_progress": progress,
                        "ear": round(average_ear, 3),
                        "ear_threshold": 0,
                        "status": "CALIBRATING",
                        "message": "Look straight ahead and keep your eyes open"
                    })

                cv2.putText(
                    frame,
                    f"Progress: {progress}%",
                    (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2
                )

            else:

                # =====================================
                # F. CALIBRATED MONITORING
                # =====================================

                smooth_yaw = (
                    0.25 * (raw_yaw - yaw_zero)
                    + 0.75 * smooth_yaw
                )

                smooth_pitch = (
                    0.25 * raw_pitch
                    + 0.75 * smooth_pitch
                )

                turned = abs(smooth_yaw) > YAW_THRESHOLD

                closed = (
                    average_ear < ear_threshold
                    and not turned
                )

                closed_seconds = eyes_timer.update(
                    closed, now
                )

                p = perclos.update(closed, now)

                away_seconds = yaw_timer.update(
                    turned, now
                )

                # =====================================
                # G. HAND PROXIMITY
                # =====================================

                near_ear = False
                near_mouth = False

                for one_hand in (
                    hand_results.multi_hand_landmarks or []
                ):

                    tip = np.array([
                        one_hand.landmark[8].x * width,
                        one_hand.landmark[8].y * height
                    ])

                    near_ear |= (
                        min(
                            distance(tip, points[234]),
                            distance(tip, points[454])
                        ) / height < 0.10
                    )

                    near_mouth |= (
                        distance(tip, points[13]) /
                        height < 0.12
                    )

                hand_ear = (
                    ear_timer.update(near_ear, now) > 0.8
                )

                hand_mouth = (
                    mouth_timer.update(near_mouth, now) > 0.7
                )

                phone_seconds = phone_timer.update(
                    phone_detected, now
                )

                # =====================================
                # H. RISK SCORES
                # =====================================

                fatigue_score = (
                    0.6 * min(p / 0.40, 1) * 100
                    + 0.4 * min(closed_seconds / 1.6, 1) * 100
                )

                distraction_score = min(
                    abs(smooth_yaw) / 30 * 50
                    + yolo_risk * 50,
                    100
                )

                behavior_score = min(
                    100 * hand_ear
                    + 50 * hand_mouth,
                    100
                )

                risk_score = (
                    0.40 * fatigue_score
                    + 0.35 * distraction_score
                    + 0.25 * behavior_score
                )

                # =====================================
                # I. DECISION SYSTEM
                # =====================================

                if closed_seconds >= 3:

                    state = "EMERGENCY"
                    color = (0, 0, 255)

                elif (
                    closed_seconds >= 1.6
                    or p > 0.40
                    or phone_seconds > 3
                ):

                    state = "ALERT"
                    color = (0, 0, 255)

                elif (
                    risk_score >= 30
                    or p > 0.15
                    or away_seconds > 2
                    or hand_ear
                ):

                    state = "WARNING"
                    color = (0, 165, 255)

                else:

                    state = "NORMAL"
                    color = (0, 200, 0)

                # =====================================
                # J. SOUND ALARM
                # =====================================

                if (
                    state in ("ALERT", "EMERGENCY")
                    and now - last_beep > 1
                ):

                    last_beep = now

                    threading.Thread(
                        target=beep,
                        daemon=True
                    ).start()

                # =====================================
                # K. HEAD DIRECTION
                # =====================================

                if abs(smooth_yaw) > YAW_THRESHOLD:

                    direction = "LOOKING LEFT/RIGHT"

                elif abs(smooth_pitch) > PITCH_THRESHOLD:

                    direction = "LOOKING UP/DOWN"

                else:

                    direction = "LOOKING FORWARD"

                eye_state = (
                    "CLOSED" if closed else "OPEN"
                )

                # =====================================
                # L. DRAW INFORMATION ON VIDEO
                # =====================================

                lines = [
                    f"STATE: {state}",
                    f"EAR: {average_ear:.3f}",
                    f"PERCLOS: {p * 100:.1f}%",
                    f"CLOSED: {closed_seconds:.1f}s",
                    f"YAW: {smooth_yaw:.1f}",
                    f"RISK: {risk_score:.0f}/100"
                ]

                for i, line in enumerate(lines):

                    cv2.putText(
                        frame,
                        line,
                        (20, 35 + i * 32),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        color,
                        2
                    )

                for i in RIGHT_EYE + LEFT_EYE:

                    cv2.circle(
                        frame,
                        (
                            int(points[i][0]),
                            int(points[i][1])
                        ),
                        2,
                        (255, 255, 0),
                        -1
                    )

                # =====================================
                # M. UPDATE DASHBOARD DATA
                # =====================================

                with data_lock:

                    metrics.update({
                        "face": True,
                        "calibration": "COMPLETE",
                        "calibration_progress": 100,

                        "status": state,
                        "risk_score": round(risk_score, 1),
                        "fatigue_score": round(fatigue_score, 1),
                        "distraction_score": round(distraction_score, 1),
                        "behavior_score": round(behavior_score, 1),

                        "ear": round(average_ear, 3),
                        "ear_threshold": round(ear_threshold, 3),
                        "perclos": round(p * 100, 1),

                        "eye_state": eye_state,
                        "closed_seconds": round(closed_seconds, 1),

                        "yaw": round(smooth_yaw, 1),
                        "pitch": round(smooth_pitch, 1),
                        "roll": round(roll, 1),

                        "head_direction": direction,

                        "phone_detected": phone_detected,
                        "object_detected": object_detected,

                        "hand_near_ear": hand_ear,
                        "hand_near_mouth": hand_mouth,

                        "message": state
                    })

        # =============================================
        # N. ENCODE VIDEO
        # =============================================

        success, buffer = cv2.imencode(
            ".jpg",
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, 85]
        )

        if success:

            with data_lock:
                latest_frame = buffer.tobytes()


# =====================================================
# 12. FLASK ROUTES
# =====================================================

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():

    def generate():

        while True:

            with data_lock:
                frame = latest_frame

            if frame is None:
                time.sleep(0.03)
                continue

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + frame
                + b"\r\n"
            )

            time.sleep(0.03)

    return Response(
        generate(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/metrics")
def get_metrics():

    with data_lock:
        return jsonify(metrics.copy())


# =====================================================
# 13. START APPLICATION
# =====================================================

if __name__ == "__main__":

    worker = threading.Thread(
        target=dms_worker,
        daemon=True
    )

    worker.start()

    print("DriveSafe DMS started!")
    print("Open http://127.0.0.1:5000")

    try:

        app.run(
            host="127.0.0.1",
            port=5000,
            debug=False,
            threaded=True,
            use_reloader=False
        )

    finally:

        camera.release()
        face_mesh.close()
        hands.close()
