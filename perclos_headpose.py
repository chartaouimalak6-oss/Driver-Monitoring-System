
import cv2
import mediapipe as mp
import numpy as np
import math
import time
from collections import deque

# ==========================================
# 1. CONFIGURATION
# ==========================================

EAR_THRESHOLD = 0.20  # Change this according to your calibration
WINDOW_SECONDS = 60

YAW_THRESHOLD = 25
PITCH_THRESHOLD = 20

# Store eye states during the last 60 seconds
eye_history = deque()

# ==========================================
# 2. MEDIAPIPE FACE MESH
# ==========================================

mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Eye landmark indexes
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]


# ==========================================
# 3. EAR CALCULATION
# ==========================================

def distance(p1, p2):
    return math.hypot(
        p1[0] - p2[0],
        p1[1] - p2[1]
    )


def calculate_ear(landmarks, eye, width, height):

    points = []

    for index in eye:
        landmark = landmarks[index]

        x = int(landmark.x * width)
        y = int(landmark.y * height)

        points.append((x, y))

    vertical_1 = distance(points[1], points[5])
    vertical_2 = distance(points[2], points[4])
    horizontal = distance(points[0], points[3])

    ear = (vertical_1 + vertical_2) / (2.0 * horizontal)

    return ear


# ==========================================
# 4. PERCLOS CALCULATION
# ==========================================

def calculate_perclos(current_time, is_closed):

    # Add current eye state
    eye_history.append((current_time, is_closed))

    # Remove samples older than 60 seconds
    while eye_history and current_time - eye_history[0][0] > WINDOW_SECONDS:
        eye_history.popleft()

    # Calculate percentage of closed-eye samples
    if len(eye_history) == 0:
        return 0.0

    closed_samples = sum(
        1 for timestamp, closed in eye_history if closed
    )

    perclos = (closed_samples / len(eye_history)) * 100

    return perclos


# ==========================================
# 5. HEAD POSE ESTIMATION
# ==========================================

def estimate_head_pose(landmarks, width, height):

    # 2D facial points from MediaPipe
    image_points = np.array([
        [landmarks[1].x * width, landmarks[1].y * height],
        [landmarks[152].x * width, landmarks[152].y * height],
        [landmarks[33].x * width, landmarks[33].y * height],
        [landmarks[263].x * width, landmarks[263].y * height],
        [landmarks[61].x * width, landmarks[61].y * height],
        [landmarks[291].x * width, landmarks[291].y * height]
    ], dtype=np.float64)

    # Approximate 3D face model points
    model_points = np.array([
        (0.0, 0.0, 0.0),          # Nose
        (0.0, -330.0, -65.0),     # Chin
        (-225.0, 170.0, -135.0),  # Left eye corner
        (225.0, 170.0, -135.0),   # Right eye corner
        (-150.0, -150.0, -125.0), # Left mouth corner
        (150.0, -150.0, -125.0)   # Right mouth corner
    ], dtype=np.float64)

    # Camera parameters
    focal_length = width
    center = (width / 2, height / 2)

    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1]
    ], dtype=np.float64)

    distortion = np.zeros((4, 1))

    success, rotation_vector, translation_vector = cv2.solvePnP(
        model_points,
        image_points,
        camera_matrix,
        distortion,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    if not success:
        return None

    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)

    angles = cv2.RQDecomp3x3(rotation_matrix)[0]

    pitch = angles[0]
    yaw = angles[1]
    roll = angles[2]

    return pitch, yaw, roll


# ==========================================
# 6. OPEN WEBCAM
# ==========================================

cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    if not ret:
        print("Cannot read webcam")
        break

    height, width, _ = frame.shape

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = face_mesh.process(rgb_frame)

    if results.multi_face_landmarks:

        landmarks = results.multi_face_landmarks[0].landmark

        # ----------------------------------
        # A. EAR
        # ----------------------------------

        left_ear = calculate_ear(
            landmarks, LEFT_EYE, width, height
        )

        right_ear = calculate_ear(
            landmarks, RIGHT_EYE, width, height
        )

        average_ear = (left_ear + right_ear) / 2

        # Detect closed eyes
        eyes_closed = average_ear < EAR_THRESHOLD

        # ----------------------------------
        # B. PERCLOS
        # ----------------------------------

        current_time = time.monotonic()

        perclos = calculate_perclos(
            current_time, eyes_closed
        )

        # ----------------------------------
        # C. HEAD POSE
        # ----------------------------------

        pose = estimate_head_pose(
            landmarks, width, height
        )

        # ----------------------------------
        # D. DISPLAY RESULTS
        # ----------------------------------

        cv2.putText(
            frame,
            f"EAR: {average_ear:.3f}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (0, 255, 0), 2
        )

        cv2.putText(
            frame,
            f"PERCLOS: {perclos:.1f}%",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (0, 255, 255), 2
        )

        if eyes_closed:
            eye_status = "CLOSED"
        else:
            eye_status = "OPEN"

        cv2.putText(
            frame,
            f"Eyes: {eye_status}",
            (20, 105),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (0, 0, 255) if eyes_closed else (0, 255, 0), 2
        )

        if pose is not None:

            pitch, yaw, roll = pose

            cv2.putText(
                frame,
                f"Yaw: {yaw:.1f}",
                (20, 150),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255, 255, 0), 2
            )

            cv2.putText(
                frame,
                f"Pitch: {pitch:.1f}",
                (20, 185),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255, 255, 0), 2
            )

            cv2.putText(
                frame,
                f"Roll: {roll:.1f}",
                (20, 220),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255, 255, 0), 2
            )

            # Basic head movement indication
            if abs(yaw) > YAW_THRESHOLD:
                direction = "LOOKING LEFT/RIGHT"
            elif abs(pitch) > PITCH_THRESHOLD:
                direction = "LOOKING UP/DOWN"
            else:
                direction = "LOOKING FORWARD"

            cv2.putText(
                frame,
                direction,
                (20, 260),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 165, 255), 2
            )

    cv2.imshow("DMS - PERCLOS + Head Pose", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


# ==========================================
# 7. RELEASE RESOURCES
# ==========================================

cap.release()
face_mesh.close()
cv2.destroyAllWindows()
