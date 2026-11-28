
import pygame
import cv2
import mediapipe as mp
import math
import time
import joblib

# Initialize Pygame
pygame.mixer.init()
pygame.mixer.music.load("alarm.wav")

# Load trained model
model = joblib.load("models/drowsiness_model.pkl")

# Landmark indices
LEFT_EYE = [33, 159, 160, 133, 144, 145]
RIGHT_EYE = [362, 386, 387, 263, 373, 374]
MOUTH = [61, 291, 13, 14]

# Thresholds
EAR_THRESHOLD = 0.20
MAR_THRESHOLD = 0.60

EYE_CLOSED_LIMIT = 1.75
YAWNING_LIMIT = 1.75

# Calculate EAR
def calculate_ear(points):
    p1, p2, p3, p4, p5, p6 = points

    vertical_1 = math.dist(p2, p6)
    vertical_2 = math.dist(p3, p5)
    horizontal = math.dist(p1, p4)

    if horizontal == 0:
        return 0.0

    return (vertical_1 + vertical_2) / (2.0 * horizontal)


# Calculate MAR
def calculate_mar(points):
    left, right, top, bottom = points

    vertical = math.dist(top, bottom)
    horizontal = math.dist(left, right)

    if horizontal == 0:
        return 0.0

    return vertical / horizontal


# MediaPipe setup
BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = FaceLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="models/face_landmarker.task"
    ),
    running_mode=VisionRunningMode.IMAGE,
    num_faces=1
)

landmarker = FaceLandmarker.create_from_options(options)

# Start webcam
cap = cv2.VideoCapture(0)

# Detection timers
eye_closed_start = None
mouth_open_start = None

eye_closed_duration = 0.0
mouth_open_duration = 0.0

# Final status
final_prediction = "alert"
alarm_playing = False

try:

    if not cap.isOpened():
        print("Could not access webcam.")

    else:
        print("Live detection started. Press Q to quit.")

        while True:

            ret, frame = cap.read()

            if not ret:
                print("Could not read webcam frame.")
                break

            frame = cv2.flip(frame, 1)

            height, width, _ = frame.shape

            rgb_frame = cv2.cvtColor(
                frame, cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            result = landmarker.detect(mp_image)

            if result.face_landmarks:

                landmarks = result.face_landmarks[0]

                # Get landmark coordinates
                def get_points(indices):
                    return [
                        (
                            int(landmarks[i].x * width),
                            int(landmarks[i].y * height)
                        )
                        for i in indices
                    ]

                # Calculate left and right EAR separately
                left_ear = calculate_ear(
                    get_points(LEFT_EYE)
                )

                right_ear = calculate_ear(
                    get_points(RIGHT_EYE)
                )

                # Calculate MAR
                mar = calculate_mar(
                    get_points(MOUTH)
                )

                now = time.time()

                # Check both eyes closed
                both_eyes_closed = (
                    left_ear < EAR_THRESHOLD
                    and right_ear < EAR_THRESHOLD
                )

                if both_eyes_closed:

                    if eye_closed_start is None:
                        eye_closed_start = now

                    eye_closed_duration = (
                        now - eye_closed_start
                    )

                else:

                    eye_closed_start = None
                    eye_closed_duration = 0.0

                # Check continuous mouth opening
                if mar > MAR_THRESHOLD:

                    if mouth_open_start is None:
                        mouth_open_start = now

                    mouth_open_duration = (
                        now - mouth_open_start
                    )

                else:

                    mouth_open_start = None
                    mouth_open_duration = 0.0

                # Final detection conditions
                eye_drowsy = (
                    both_eyes_closed
                    and eye_closed_duration >= EYE_CLOSED_LIMIT
                )

                yawning = (
                    mar > MAR_THRESHOLD
                    and mouth_open_duration >= YAWNING_LIMIT
                )

                if eye_drowsy or yawning:
                    final_prediction = "drowsy"
                else:
                    final_prediction = "alert"

                # Alarm control
                if final_prediction == "drowsy":

                    if not alarm_playing:
                        pygame.mixer.music.play(-1)
                        alarm_playing = True

                else:

                    if alarm_playing:
                        pygame.mixer.music.stop()
                        alarm_playing = False

                # Display status
                status = final_prediction.upper()

                color = (
                    (0, 200, 0)
                    if final_prediction == "alert"
                    else (0, 0, 255)
                )

                cv2.putText(
                    frame,
                    f"Status: {status}",
                    (25, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    color,
                    2
                )

                cv2.putText(
                    frame,
                    f"Left EAR: {left_ear:.3f}",
                    (25, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2
                )

                cv2.putText(
                    frame,
                    f"Right EAR: {right_ear:.3f}",
                    (25, 110),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2
                )

                cv2.putText(
                    frame,
                    f"MAR: {mar:.3f}",
                    (25, 140),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2
                )

                cv2.putText(
                    frame,
                    f"Eyes closed: {eye_closed_duration:.2f}s",
                    (25, 170),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2
                )

                cv2.putText(
                    frame,
                    f"Mouth open: {mouth_open_duration:.2f}s",
                    (25, 200),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2
                )

                if yawning:
                    cv2.putText(
                        frame,
                        "YAWNING DETECTED!",
                        (25, 240),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 0, 255),
                        2
                    )

            else:

                if alarm_playing:
                    pygame.mixer.music.stop()
                    alarm_playing = False

                eye_closed_start = None
                mouth_open_start = None

                eye_closed_duration = 0.0
                mouth_open_duration = 0.0

                final_prediction = "alert"

                cv2.putText(
                    frame,
                    "No face detected",
                    (25, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2
                )

            cv2.imshow(
                "AI Drowsiness Detection System",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

finally:

    pygame.mixer.music.stop()
    pygame.mixer.quit()

    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()

    print("Live detection stopped.")
