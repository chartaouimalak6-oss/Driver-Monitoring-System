
import cv2
from ultralytics import YOLO

# 1. Load pretrained YOLOv8 model
model = YOLO("yolov8n.pt")

# 2. Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Cannot open webcam")
    exit()

while True:

    # 3. Read webcam frame
    ret, frame = cap.read()

    if not ret:
        print("Cannot read frame")
        break

    # 4. Run YOLO detection
    results = model(frame, conf=0.40, verbose=False)

    # 5. Get detected objects
    for result in results:

        for box in result.boxes:

            # Object class ID
            class_id = int(box.cls[0])

            # Object name
            class_name = model.names[class_id]

            # Confidence score
            confidence = float(box.conf[0])

            # Detect only cell phones
            if class_name == "cell phone":

                # Bounding box coordinates
                x1, y1, x2, y2 = map(
                    int, box.xyxy[0]
                )

                # Draw rectangle
                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 0, 255),
                    2
                )

                # Display label
                label = f"PHONE {confidence:.2f}"

                cv2.putText(
                    frame,
                    label,
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2
                )

    # 6. Display webcam
    cv2.imshow("DMS - Phone Detection", frame)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 7. Release resources
cap.release()
cv2.destroyAllWindows()
