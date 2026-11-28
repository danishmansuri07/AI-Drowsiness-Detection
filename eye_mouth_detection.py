import cv2
import mediapipe as mp
import math
import time


# ==========================================
# EAR CALCULATION
# ==========================================

def calculate_ear(eye_points):

    p1, p2, p3, p4, p5, p6 = eye_points

    vertical_1 = math.dist(p2, p6)
    vertical_2 = math.dist(p3, p5)

    horizontal = math.dist(p1, p4)

    if horizontal == 0:
        return 0

    ear = (vertical_1 + vertical_2) / (2.0 * horizontal)

    return ear


# ==========================================
# MAR CALCULATION
# ==========================================

def calculate_mar(mouth_points):

    left = mouth_points[0]
    right = mouth_points[1]
    top = mouth_points[2]
    bottom = mouth_points[3]

    vertical_distance = math.dist(top, bottom)

    horizontal_distance = math.dist(left, right)

    if horizontal_distance == 0:
        return 0

    mar = vertical_distance / horizontal_distance

    return mar


# ==========================================
# MEDIAPIPE SETUP
# ==========================================

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

model_path = "models/face_landmarker.task"

options = FaceLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=model_path
    ),
    running_mode=VisionRunningMode.IMAGE,
    num_faces=1
)

landmarker = FaceLandmarker.create_from_options(options)


# ==========================================
# WEBCAM
# ==========================================

cap = cv2.VideoCapture(0)


# ==========================================
# LANDMARKS
# ==========================================

LEFT_EYE = [
    33,
    159,
    160,
    133,
    144,
    145
]

RIGHT_EYE = [
    362,
    386,
    387,
    263,
    373,
    374
]

MOUTH = [
    61,
    291,
    13,
    14
]


# ==========================================
# THRESHOLDS
# ==========================================

# Based on your EAR calibration.
EAR_THRESHOLD = 0.20

# Temporary MAR threshold for testing.
# Your yawn value was around 0.90.
MAR_THRESHOLD = 0.60


# ==========================================
# EYE VARIABLES
# ==========================================

eye_closed_start = None
eye_closed_duration = 0.0


# ==========================================
# MOUTH VARIABLES
# ==========================================

mouth_open_start = None
mouth_open_duration = 0.0


# ==========================================
# MAIN LOOP
# ==========================================

while True:

    ret, frame = cap.read()

    if not ret:

        print("Could not access camera.")
        break


    # Mirror camera
    frame = cv2.flip(frame, 1)


    height, width, _ = frame.shape


    # BGR → RGB
    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )


    # MediaPipe image
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )


    # Detect face landmarks
    result = landmarker.detect(mp_image)


    # ======================================
    # FACE DETECTED
    # ======================================

    if result.face_landmarks:

        face_landmarks = result.face_landmarks[0]


        # ==================================
        # LEFT EYE
        # ==================================

        left_eye_points = []

        for index in LEFT_EYE:

            landmark = face_landmarks[index]

            x = int(landmark.x * width)
            y = int(landmark.y * height)

            left_eye_points.append((x, y))


        # ==================================
        # RIGHT EYE
        # ==================================

        right_eye_points = []

        for index in RIGHT_EYE:

            landmark = face_landmarks[index]

            x = int(landmark.x * width)
            y = int(landmark.y * height)

            right_eye_points.append((x, y))


        # ==================================
        # EAR
        # ==================================

        left_ear = calculate_ear(
            left_eye_points
        )

        right_ear = calculate_ear(
            right_eye_points
        )

        average_ear = (
            left_ear + right_ear
        ) / 2.0


        # ==================================
        # EYE CLOSURE
        # ==================================

        if average_ear < EAR_THRESHOLD:

            if eye_closed_start is None:

                eye_closed_start = time.time()

            eye_closed_duration = (
                time.time() - eye_closed_start
            )

            eye_status = "EYES CLOSED"

        else:

            if eye_closed_start is not None:

                print(
                    f"Eye closed duration: "
                    f"{eye_closed_duration:.2f} seconds"
                )

            eye_closed_start = None

            eye_closed_duration = 0.0

            eye_status = "EYES OPEN"


        # ==================================
        # MOUTH POINTS
        # ==================================

        mouth_points = []

        for index in MOUTH:

            landmark = face_landmarks[index]

            x = int(landmark.x * width)
            y = int(landmark.y * height)

            mouth_points.append((x, y))


        # ==================================
        # MAR
        # ==================================

        mar = calculate_mar(
            mouth_points
        )


        # ==================================
        # MOUTH OPEN DURATION
        # ==================================

        if mar > MAR_THRESHOLD:

            if mouth_open_start is None:

                mouth_open_start = time.time()

            mouth_open_duration = (
                time.time() - mouth_open_start
            )

            mouth_status = "MOUTH OPEN"

        else:

            if mouth_open_start is not None:

                print(
                    f"Mouth open duration: "
                    f"{mouth_open_duration:.2f} seconds"
                )

            mouth_open_start = None

            mouth_open_duration = 0.0

            mouth_status = "MOUTH CLOSED"


        # ==================================
        # DISPLAY EAR
        # ==================================

        cv2.putText(
            frame,
            f"EAR: {average_ear:.3f}",
            (30, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )


        # ==================================
        # DISPLAY MAR
        # ==================================

        cv2.putText(
            frame,
            f"MAR: {mar:.3f}",
            (30, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )


        # ==================================
        # EYE STATUS
        # ==================================

        cv2.putText(
            frame,
            eye_status,
            (30, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )


        # ==================================
        # EYE DURATION
        # ==================================

        cv2.putText(
            frame,
            f"Eye Closed: {eye_closed_duration:.2f}s",
            (30, 145),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )


        # ==================================
        # MOUTH STATUS
        # ==================================

        cv2.putText(
            frame,
            mouth_status,
            (30, 180),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )


        # ==================================
        # MOUTH DURATION
        # ==================================

        cv2.putText(
            frame,
            f"Mouth Open: {mouth_open_duration:.2f}s",
            (30, 215),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )


    # ======================================
    # SHOW CAMERA
    # ======================================

    cv2.imshow(
        "Drowsiness Feature Test",
        frame
    )


    # Q to exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# ==========================================
# RELEASE
# ==========================================

cap.release()
cv2.destroyAllWindows()
landmarker.close()