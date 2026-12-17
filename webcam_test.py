
import cv2

# 1. Open the laptop webcam
cap = cv2.VideoCapture(0)

# 2. Check if the camera opened successfully
if not cap.isOpened():
    print("Error: Cannot open webcam")
    exit()

print("Webcam started successfully!")
print("Press Q to quit")

# 3. Capture video continuously
while True:

    ret, frame = cap.read()

    # Check if frame was captured
    if not ret:
        print("Error: Cannot read frame")
        break

    # 4. Convert BGR image to Grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 5. Display original image
    cv2.imshow("Original Webcam", frame)

    # 6. Display grayscale image
    cv2.imshow("Grayscale Webcam", gray)

    # 7. Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 8. Release camera and close windows
cap.release()
cv2.destroyAllWindows()

print("Webcam stopped.")
