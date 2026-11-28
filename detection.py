
import cv2
import mediapipe as mp
import math
import time
import joblib
import pygame
import threading
import pandas as pd


# Load trained model
model = joblib.load("models/drowsiness_model.pkl")


# Initialize alarm
pygame.mixer.init()
pygame.mixer.music.load("alarm.wav")


# Facial landmark indices
LEFT_EYE = [33, 159, 160, 133, 144, 145]
RIGHT_EYE = [362, 386, 387, 263, 373, 374]
MOUTH = [61, 291, 13, 14]


# Detection thresholds
EAR_THRESHOLD = 0.20
MAR_THRESHOLD = 0.60

EYE_CLOSED_LIMIT = 1.75
YAWNING_LIMIT = 1.75


# Shared variables
running = False
detection_thread = None

current_status = "STOPPED"
current_ear = 0.0
current_mar = 0.0

latest_frame = None
frame_lock = threading.Lock()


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


# Main detection function
def detect_drowsiness():

    global running
    global current_status
    global current_ear
    global current_mar
    global latest_frame
    global current_prediction

    last_prediction_time = 0

    eye_closed_start = None
    mouth_open_start = None

    eye_closed_duration = 0.0
    mouth_open_duration = 0.0

    alarm_playing = False

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():

        print("Camera could not be opened.")
        current_status = "CAMERA ERROR"
        running = False
        return

    try:

        while running:

            ret, frame = cap.read()

            if not ret:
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

                def get_points(indices):

                    return [
                        (
                            int(landmarks[i].x * width),
                            int(landmarks[i].y * height)
                        )
                        for i in indices
                    ]

                left_ear = calculate_ear(
                    get_points(LEFT_EYE)
                )

                right_ear = calculate_ear(
                    get_points(RIGHT_EYE)
                )

                ear = (left_ear + right_ear) / 2.0

                mar = calculate_mar(
                    get_points(MOUTH)
                )


                

                current_ear = ear
                current_mar = mar

                now = time.time()

                # Both eyes closure detection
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

                # Yawning detection
                if mar > MAR_THRESHOLD:

                    if mouth_open_start is None:
                        mouth_open_start = now

                    mouth_open_duration = (
                        now - mouth_open_start
                    )

                else:

                    mouth_open_start = None
                    mouth_open_duration = 0.0

                eye_drowsy = (
                    both_eyes_closed
                    and eye_closed_duration >= EYE_CLOSED_LIMIT
                )

                yawning = (
                    mar > MAR_THRESHOLD
                    and mouth_open_duration >= YAWNING_LIMIT
                )

                prediction = model.predict(
                    pd.DataFrame(
                            [[ear, mar, eye_closed_duration, mouth_open_duration]],
                            columns=[
                                "EAR",
                                "MAR",
                                "eye_closed_duration",
                                "mouth_open_duration"
                            ]
                        )
                    )[0]
                
                print("Random Forest Prediction:", prediction)
                current_prediction = prediction.upper()







                # Final status
                if eye_drowsy or yawning:
                    current_status = "DROWSY"
                else:
                    current_status = "ALERT"

                # Alarm control
                if current_status == "DROWSY":

                    if not alarm_playing:
                        pygame.mixer.music.play(-1)
                        alarm_playing = True

                else:

                    if alarm_playing:
                        pygame.mixer.music.stop()
                        alarm_playing = False

                # Display information on camera frame
                color = (
                    (0, 0, 255)
                    if current_status == "DROWSY"
                    else (0, 200, 0)
                )

                cv2.putText(
                    frame,
                    f"Status: {current_status}",
                    (25, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    color,
                    2
                )

                cv2.putText(
                    frame,
                    f"EAR: {ear:.3f}",
                    (25, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

                cv2.putText(
                    frame,
                    f"MAR: {mar:.3f}",
                    (25, 115),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

                if yawning:

                    cv2.putText(
                        frame,
                        "YAWNING DETECTED",
                        (25, 155),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 0, 255),
                        2
                    )

            else:

                current_status = "NO FACE"
                current_ear = 0.0
                current_mar = 0.0

                eye_closed_start = None
                mouth_open_start = None

                eye_closed_duration = 0.0
                mouth_open_duration = 0.0

                if alarm_playing:
                    pygame.mixer.music.stop()
                    alarm_playing = False

                cv2.putText(
                    frame,
                    "No face detected",
                    (25, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2
                )

            # Convert camera frame into JPEG
            success, buffer = cv2.imencode(
                ".jpg", frame
            )

            if success:

                with frame_lock:
                    latest_frame = buffer.tobytes()

    except Exception as error:

        print("Detection error:", error)
        current_status = "ERROR"

    finally:

        if alarm_playing:
            pygame.mixer.music.stop()

        cap.release()

        with frame_lock:
            latest_frame = None

        running = False

        if current_status != "ERROR":
            current_status = "STOPPED"

        print("Detection stopped.")


# Start detection
def start_detection():

    global running
    global detection_thread

    if running:
        return

    running = True

    detection_thread = threading.Thread(
        target=detect_drowsiness,
        daemon=True
    )

    detection_thread.start()


# Stop detection
def stop_detection():

    global running
    global detection_thread

    running = False

    if detection_thread is not None:
        detection_thread.join(timeout=5)

    pygame.mixer.music.stop()


# Get latest camera frame
def get_frame():

    with frame_lock:
        return latest_frame

current_prediction = "WAITING"

# Get current detection status
def get_status():

    return {
        "status": current_status,
        "ear": round(current_ear, 3),
        "mar": round(current_mar, 3),
        "prediction": current_prediction
    }
