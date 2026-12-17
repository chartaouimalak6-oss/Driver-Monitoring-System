
import cv2
import mediapipe as mp
import numpy as np
import math
import time
from collections import deque
from ultralytics import YOLO


# =====================================================
# 1. CONFIGURATION
# =====================================================

EAR_THRESHOLD = 0.20

WINDOW_SECONDS = 60

YAW_THRESHOLD = 25
PITCH_THRESHOLD = 20

YOLO_EVERY_N_FRAMES = 5

# PERCLOS history: (end_time, duration, eyes_closed)
eye_history = deque()

frame_count = 0
previous_time = None

last_phone_boxes = []
perclos_value = 0.0


# =====================================================
# 2. INITIALIZE MEDIAPIPE FACE MESH
# =====================================================

mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Eye landmark indexes
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# Draw only green facial contours (no dense red dots)
contour_style = mp_drawing.DrawingSpec(
    color=(0, 255, 0),
    thickness=1,
    circle_radius=1
)


# =====================================================
# 3. LOAD YOLO MODEL
# =====================================================

print("Loading YOLOv8 model...")

model = YOLO("yolov8n.pt")

print("YOLO model loaded successfully!")


# =====================================================
# 4. EUCLIDEAN DISTANCE
# =====================================================

def distance(p1, p2):

    return math.hypot(
        p1[0] - p2[0],
        p1[1] - p2[1]
    )


# =====================================================
# 5. EYE ASPECT RATIO (EAR)
# =====================================================

def calculate_ear(landmarks, eye_points, width, height):

    points = []

    for index in eye_points:

        landmark = landmarks[index]

        x = int(landmark.x * width)
        y = int(landmark.y * height)

        points.append((x, y))

    vertical_1 = distance(points[1], points[5])
    vertical_2 = distance(points[2], points[4])
    horizontal = distance(points[0], points[3])

    if horizontal == 0:
        return 0.0

    ear = (
        vertical_1 + vertical_2
    ) / (2.0 * horizontal)

    return ear


# =====================================================
# 6. PERCLOS CALCULATION
# =====================================================

def calculate_perclos(current_time, dt, eyes_closed):

    # Ignore very long gaps between observations.
    # A missing face must not be counted as eye closure.
    observed_dt = min(dt, 0.1)

    if observed_dt > 0:

        eye_history.append(
            (current_time, observed_dt, eyes_closed)
        )

    # Keep observations from the last 60 seconds
    cutoff = current_time - WINDOW_SECONDS

    while eye_history and eye_history[0][0] <= cutoff:
        eye_history.popleft()

    closed_time = 0.0
    observed_time = 0.0

    for end_time, duration, closed in eye_history:

        start_time = end_time - duration

        overlap = max(
            0.0,
            end_time - max(start_time, cutoff)
        )

        observed_time += overlap

        if closed:
            closed_time += overlap

    if observed_time == 0:
        return 0.0

    return (closed_time / observed_time) * 100.0


# =====================================================
# 7. HEAD POSE ESTIMATION
# =====================================================

def normalize_pitch(angle):

    # Adjust the angle wrapping observed in our tests
    if angle > 90:
        angle -= 180

    elif angle < -90:
        angle += 180

    return angle


def estimate_head_pose(landmarks, width, height):

    # 2D facial landmarks
    image_points = np.array([

        [landmarks[1].x * width,
         landmarks[1].y * height],

        [landmarks[152].x * width,
         landmarks[152].y * height],

        [landmarks[33].x * width,
         landmarks[33].y * height],

        [landmarks[263].x * width,
         landmarks[263].y * height],

        [landmarks[61].x * width,
         landmarks[61].y * height],

        [landmarks[291].x * width,
         landmarks[291].y * height]

    ], dtype=np.float64)

    # Approximate 3D face model
    model_points = np.array([

        (0.0, 0.0, 0.0),
        (0.0, -330.0, -65.0),
        (-225.0, 170.0, -135.0),
        (225.0, 170.0, -135.0),
        (-150.0, -150.0, -125.0),
        (150.0, -150.0, -125.0)

    ], dtype=np.float64)

    # Camera matrix
    focal_length = width

    center = (
        width / 2,
        height / 2
    )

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

    pitch = float(angles[0])
    yaw = float(angles[1])
    roll = float(angles[2])

    pitch = normalize_pitch(pitch)

    return pitch, yaw, roll


# =====================================================
# 8. OPEN WEBCAM
# =====================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    print("ERROR: Cannot open webcam")

    face_mesh.close()

    raise SystemExit


print("DMS started successfully!")
print("Press Q to quit.")


# =====================================================
# 9. MAIN LOOP
# =====================================================

try:

    while True:

        ret, frame = cap.read()

        if not ret:

            print("ERROR: Cannot read webcam")
            break

        current_time = time.monotonic()

        if previous_time is None:
            dt = 0.0
        else:
            dt = current_time - previous_time

        previous_time = current_time

        frame_count += 1

        height, width, _ = frame.shape

        # Convert BGR to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        # Process face landmarks
        results = face_mesh.process(rgb_frame)


        # =================================================
        # A. FACE MESH + EYE MONITORING
        # =================================================

        if results.multi_face_landmarks:

            face_landmarks = results.multi_face_landmarks[0]

            landmarks = face_landmarks.landmark

            # Draw facial contours only
            mp_drawing.draw_landmarks(
                image=frame,
                landmark_list=face_landmarks,
                connections=mp_face_mesh.FACEMESH_CONTOURS,
                landmark_drawing_spec=None,
                connection_drawing_spec=contour_style
            )

            # Calculate EAR
            left_ear = calculate_ear(
                landmarks,
                LEFT_EYE,
                width,
                height
            )

            right_ear = calculate_ear(
                landmarks,
                RIGHT_EYE,
                width,
                height
            )

            average_ear = (left_ear + right_ear) / 2.0

            # Detect eye state
            eyes_closed = average_ear < EAR_THRESHOLD

            if eyes_closed:
                eye_status = "CLOSED"
                eye_color = (0, 0, 255)
            else:
                eye_status = "OPEN"
                eye_color = (0, 255, 0)

            # Calculate PERCLOS
            perclos_value = calculate_perclos(
                current_time,
                dt,
                eyes_closed
            )

            # Calculate head pose
            pose = estimate_head_pose(
                landmarks,
                width,
                height
            )

            # Display EAR
            cv2.putText(
                frame,
                f"EAR: {average_ear:.3f}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            # Display PERCLOS
            cv2.putText(
                frame,
                f"PERCLOS: {perclos_value:.1f}%",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

            # Display eye status
            cv2.putText(
                frame,
                f"Eyes: {eye_status}",
                (20, 105),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                eye_color,
                2
            )

            # Display head pose
            if pose is not None:

                pitch, yaw, roll = pose

                cv2.putText(
                    frame,
                    f"Yaw: {yaw:.1f}",
                    (20, 145),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Pitch: {pitch:.1f}",
                    (20, 180),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Roll: {roll:.1f}",
                    (20, 215),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 0),
                    2
                )

                # Head direction
                if abs(yaw) > YAW_THRESHOLD:

                    direction = "LOOKING LEFT/RIGHT"

                elif abs(pitch) > PITCH_THRESHOLD:

                    direction = "LOOKING UP/DOWN"

                else:

                    direction = "LOOKING FORWARD"

                cv2.putText(
                    frame,
                    direction,
                    (20, 255),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 165, 255),
                    2
                )

        else:

            # No face detected
            cv2.putText(
                frame,
                "FACE NOT DETECTED",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )


        # =================================================
        # B. YOLO PHONE DETECTION
        # =================================================

        if frame_count % YOLO_EVERY_N_FRAMES == 0:

            last_phone_boxes = []

            yolo_results = model(
                frame,
                conf=0.40,
                verbose=False
            )

            for result in yolo_results:

                for box in result.boxes:

                    class_id = int(box.cls[0])

                    class_name = model.names[class_id]

                    confidence = float(box.conf[0])

                    if class_name == "cell phone":

                        x1, y1, x2, y2 = map(
                            int,
                            box.xyxy[0]
                        )

                        last_phone_boxes.append(
                            (x1, y1, x2, y2, confidence)
                        )

        # Draw phone bounding boxes
        for x1, y1, x2, y2, confidence in last_phone_boxes:

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 0, 255),
                2
            )

            label = f"PHONE {confidence:.2f}"

            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )


        # =================================================
        # C. DISPLAY FINAL FRAME
        # =================================================

        cv2.imshow(
            "DMS - Integrated System",
            frame
        )

        # Press Q to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break


finally:

    # Release resources
    cap.release()

    face_mesh.close()

    cv2.destroyAllWindows()

    print("DMS stopped.")
