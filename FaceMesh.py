
import cv2
import mediapipe as mp

# 1. Access MediaPipe Face Mesh
mp_face_mesh = mp.solutions.face_mesh

# 2. Initialize Face Mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# 3. Drawing utilities
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

# 4. Open webcam
cap = cv2.VideoCapture(0)

while True:

    # 5. Capture a frame
    ret, frame = cap.read()

    if not ret:
        print("Cannot read webcam")
        break

    # 6. Convert BGR to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # 7. Process the frame
    results = face_mesh.process(rgb_frame)

    # 8. If a face is detected
    if results.multi_face_landmarks:

        for face_landmarks in results.multi_face_landmarks:

            # Draw all facial landmarks
            mp_drawing.draw_landmarks(
                image=frame,
                landmark_list=face_landmarks,
                connections=mp_face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_styles.get_default_face_mesh_tesselation_style()
            )

            # Draw face contours
            mp_drawing.draw_landmarks(
                image=frame,
                landmark_list=face_landmarks,
                connections=mp_face_mesh.FACEMESH_CONTOURS,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_styles.get_default_face_mesh_contours_style()
            )

            # Draw eyes and iris
            mp_drawing.draw_landmarks(
                image=frame,
                landmark_list=face_landmarks,
                connections=mp_face_mesh.FACEMESH_IRISES,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_styles.get_default_face_mesh_iris_connections_style()
            )

            # Print number of detected landmarks
            print("Number of landmarks:", len(face_landmarks.landmark))

    # 9. Display result
    cv2.imshow("DMS - Face Mesh", frame)

    # 10. Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 11. Release resources
cap.release()
face_mesh.close()
cv2.destroyAllWindows()
