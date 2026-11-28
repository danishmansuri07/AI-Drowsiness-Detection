import cv2

# Open the default webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        print("Failed to access the camera.")
        break

    # Display the camera frame
    cv2.imshow("Drowsiness Detection - Camera Test", frame)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Release the camera
cap.release()
cv2.destroyAllWindows()