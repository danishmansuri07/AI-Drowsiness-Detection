
import cv2
import mediapipe as mp
import math
import time
import csv
import os
from datetime import datetime

# ==========================================
# SETTINGS
# ==========================================

EAR_THRESHOLD = 0.20
MAR_THRESHOLD = 0.60

CSV_FILE = "dataset.csv"

LEFT_EYE = [33, 159, 160, 133, 144, 145]
RIGHT_EYE = [362, 386, 387, 263, 373, 374]
MOUTH = [61, 291, 13, 14]


# ==========================================
# CALCULATE EAR
# ==========================================

def calculate_ear(points):
    p1, p2, p3, p4, p5, p6 = points

    vertical_1 = math.dist(p2, p6)
    vertical_2 = math.dist(p3, p5)
    horizontal = math.dist(p1, p4)

    if horizontal == 0:
        return 0

    return (vertical_1 + vertical_2) / (2.0 * horizontal)


# ==========================================
# CALCULATE MAR
# ==========================================

def calculate_mar(points):
    left, right, top, bottom = points

    vertical = math.dist(top, bottom)
    horizontal = math.dist(left, right)

    if horizontal == 0:
        return 0

    return vertical / horizontal


# ==========================================
# MEDIAPIPE SETUP
# ==========================================

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

model_path = "models/face_landmarker.task"

options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.IMAGE,
    num_faces=1
)

landmarker = FaceLandmarker.create_from_options(options)

# ==========================================
# CSV SETUP
# ==========================================

file_exists = os.path.exists(CSV_FILE)

csv_file = open(CSV_FILE, "a", newline="", encoding="utf-8")
writer = csv.writer(csv_file)

if not file_exists or os.path.getsize(CSV_FILE) == 0:
    writer.writerow([
        "timestamp",
        "EAR",
        "MAR",
        "eye_closed_duration",
        "mouth_open_duration",
        "label"
    ])
    csv_file.flush()

# ==========================================
# WEBCAM AND TIMERS
# ==========================================

cap = cv2.VideoCapture(0)

eye_closed_start = None
mouth_open_start = None

eye_closed_duration = 0.0
mouth_open_duration = 0.0

average_ear = 0.0
mar = 0.0
face_detected = False

print("Dataset collection started.")
print("Press A to save an ALERT sample.")
print("Press D to save a DROWSY sample.")
print("Press Q to quit.")

try:
    while True:
        ret, frame = cap.read()

        if not ret:
            print("Could not access camera.")
            break

        frame = cv2.flip(frame, 1)
        height, width, _ = frame.shape

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        result = landmarker.detect(mp_image)
        face_detected = bool(result.face_landmarks)

        if face_detected:
            landmarks = result.face_landmarks[0]

            def get_points(indices):
                points = []
                for index in indices:
                    point = landmarks[index]
                    points.append((
                        int(point.x * width),
                        int(point.y * height)
                    ))
                return points

            left_ear = calculate_ear(get_points(LEFT_EYE))
            right_ear = calculate_ear(get_points(RIGHT_EYE))
            average_ear = (left_ear + right_ear) / 2.0

            mar = calculate_mar(get_points(MOUTH))
            now = time.time()

            if average_ear < EAR_THRESHOLD:
                if eye_closed_start is None:
                    eye_closed_start = now
                eye_closed_duration = now - eye_closed_start
                eye_status = "EYES CLOSED"
            else:
                eye_closed_start = None
                eye_closed_duration = 0.0
                eye_status = "EYES OPEN"

            if mar > MAR_THRESHOLD:
                if mouth_open_start is None:
                    mouth_open_start = now
                mouth_open_duration = now - mouth_open_start
                mouth_status = "MOUTH OPEN"
            else:
                mouth_open_start = None
                mouth_open_duration = 0.0
                mouth_status = "MOUTH CLOSED"

            cv2.putText(
                frame, f"EAR: {average_ear:.3f}", (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
            )
            cv2.putText(
                frame, f"MAR: {mar:.3f}", (20, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
            )
            cv2.putText(
                frame, eye_status, (20, 95),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
            )
            cv2.putText(
                frame, f"Eye closed: {eye_closed_duration:.2f}s", (20, 125),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
            )
            cv2.putText(
                frame, mouth_status, (20, 155),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2
            )
            cv2.putText(
                frame, f"Mouth open: {mouth_open_duration:.2f}s", (20, 185),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
            )
            cv2.putText(
                frame, "A = ALERT sample | D = DROWSY sample | Q = Quit",
                (20, height - 20), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (255, 255, 255), 2
            )
        else:
            cv2.putText(
                frame, "No face detected", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2
            )

        cv2.imshow("Dataset Collection", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        # Save one labelled sample per key press
        if face_detected and key in (ord("a"), ord("d")):
            label = "alert" if key == ord("a") else "drowsy"

            writer.writerow([
                datetime.now().isoformat(timespec="seconds"),
                round(average_ear, 4),
                round(mar, 4),
                round(eye_closed_duration, 3),
                round(mouth_open_duration, 3),
                label
            ])
            csv_file.flush()

            print(
                f"Saved: label={label}, "
                f"EAR={average_ear:.3f}, MAR={mar:.3f}, "
                f"eye_closed={eye_closed_duration:.2f}s, "
                f"mouth_open={mouth_open_duration:.2f}s"
            )

finally:
    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()
    csv_file.close()
    print(f"Dataset saved to: {os.path.abspath(CSV_FILE)}")
