
import cv2
import mediapipe as mp
import math

# 1. Initialize Face Mesh
mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# 2. Eye landmark indexes
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]


# 3. Calculate distance between two points
def euclidean_distance(p1, p2):
    return math.hypot(
        p1[0] - p2[0],
        p1[1] - p2[1]
    )


# 4. Calculate EAR
def calculate_ear(landmarks, eye_points, width, height):

    points = []

    for index in eye_points:
        landmark = landmarks[index]

        x = int(landmark.x * width)
        y = int(landmark.y * height)

        points.append((x, y))

    vertical_1 = euclidean_distance(points[1], points[5])
    vertical_2 = euclidean_distance(points[2], points[4])
    horizontal = euclidean_distance(points[0], points[3])

    ear = (vertical_1 + vertical_2) / (2.0 * horizontal)

    return ear, points


# 5. Open webcam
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

        # Calculate EAR for both eyes
        left_ear, left_points = calculate_ear(
            landmarks, LEFT_EYE, width, height
        )

        right_ear, right_points = calculate_ear(
            landmarks, RIGHT_EYE, width, height
        )

        # Average EAR
        average_ear = (left_ear + right_ear) / 2.0

        # Display EAR
        cv2.putText(
            frame,
            f"EAR: {average_ear:.3f}",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        # Draw eye landmark points
        for point in left_points + right_points:
            cv2.circle(frame, point, 2, (0, 0, 255), -1)

    cv2.imshow("DMS - Eye Aspect Ratio", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 6. Release resources
cap.release()
face_mesh.close()
cv2.destroyAllWindows()
