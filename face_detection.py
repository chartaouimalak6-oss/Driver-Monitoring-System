
import cv2
import mediapipe as mp

# 1. Initialize MediaPipe Face Detection
mp_face_detection = mp.solutions.face_detection

face_detection = mp_face_detection.FaceDetection(
    model_selection=0,
    min_detection_confidence=0.5
)

# 2. Open webcam
cap = cv2.VideoCapture(0)

while True:

    # 3. Capture a frame
    ret, frame = cap.read()

    if not ret:
        print("Cannot read webcam")
        break

    # 4. Convert BGR to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # 5. Detect faces
    results = face_detection.process(rgb_frame)

    # 6. Draw detection results
    if results.detections:

        for detection in results.detections:

            mp.solutions.drawing_utils.draw_detection(
                frame, detection
            )

    # 7. Display webcam
    cv2.imshow("DMS - Face Detection", frame)

    # 8. Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 9. Release resources
cap.release()
cv2.destroyAllWindows()
face_detection.close()
