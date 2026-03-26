import cv2
import mediapipe as mp
import numpy as np
import time
from ultralytics import YOLO

# ================= CONFIG =================
GAZE_THRESHOLD = 0.05     # Nose deviation threshold
GAZE_DWELL_TIME = 1       # 1 second strict

MAX_NO_FACE = 3
MAX_MULTI_FACE = 2
MAX_GAZE = 5
# ==========================================

# MediaPipe
mp_face_detection = mp.solutions.face_detection
mp_face_mesh = mp.solutions.face_mesh

face_detector = mp_face_detection.FaceDetection(
    model_selection=0,
    min_detection_confidence=0.6
)

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# YOLO
yolo = YOLO("yolov8n.pt")

# ================= STATUS =================
status_data = {
    "face_violations": 0,
    "multi_face_violations": 0,
    "gaze_total": 0,
    "phone_detected": False,
    "status": "Monitoring",
    "fps": 0
}

# ================= EDGE FLAGS ==============
no_face_active = False
multi_face_active = False
gaze_active = False
gaze_start_time = None
# ==========================================


def process_frame(frame):
    global no_face_active, multi_face_active
    global gaze_active, gaze_start_time

    H, W = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # ================= FACE DETECTION =================
    results = face_detector.process(rgb)

    if results.detections:
        face_count = len(results.detections)

        for det in results.detections:
            bbox = det.location_data.relative_bounding_box
            x1 = int(bbox.xmin * W)
            y1 = int(bbox.ymin * H)
            x2 = int((bbox.xmin + bbox.width) * W)
            y2 = int((bbox.ymin + bbox.height) * H)
            cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)

        # ---- MULTIPLE FACE IMMEDIATE ----
        if face_count > 1:
            if not multi_face_active:
                status_data["multi_face_violations"] += 1
                multi_face_active = True
        else:
            multi_face_active = False

        no_face_active = False

    else:
        # ---- NO FACE IMMEDIATE ----
        if not no_face_active:
            status_data["face_violations"] += 1
            no_face_active = True

    # Termination conditions
    if status_data["face_violations"] >= MAX_NO_FACE:
        status_data["status"] = "TERMINATED - NO FACE LIMIT"

    if status_data["multi_face_violations"] >= MAX_MULTI_FACE:
        status_data["status"] = "TERMINATED - MULTIPLE FACE LIMIT"

    # ================= PHONE DETECTION =================
    results_yolo = yolo.predict(frame, conf=0.4, verbose=False)[0]

    for box, cls_idx in zip(results_yolo.boxes.xyxy.cpu().numpy(),
                            results_yolo.boxes.cls.cpu().numpy()):
        label = yolo.model.names[int(cls_idx)]
        if label == "cell phone":
            status_data["phone_detected"] = True
            status_data["status"] = "TERMINATED - PHONE DETECTED"
            x1,y1,x2,y2 = box.astype(int)
            cv2.rectangle(frame, (x1,y1),(x2,y2),(0,0,255),2)

    # ================= GAZE DETECTION =================
    mesh_results = face_mesh.process(rgb)

    if mesh_results.multi_face_landmarks:
        for face_landmarks in mesh_results.multi_face_landmarks:

            nose = face_landmarks.landmark[1]
            left_face = face_landmarks.landmark[234]
            right_face = face_landmarks.landmark[454]

            nose_x = nose.x
            left_x = left_face.x
            right_x = right_face.x

            face_center = (left_x + right_x) / 2
            deviation = nose_x - face_center

            current_time = time.time()

            if abs(deviation) > GAZE_THRESHOLD:

                if gaze_start_time is None:
                    gaze_start_time = current_time

                elif current_time - gaze_start_time > GAZE_DWELL_TIME:
                    if not gaze_active:
                        status_data["gaze_total"] += 1
                        gaze_active = True
            else:
                gaze_start_time = None
                gaze_active = False

    if status_data["gaze_total"] >= MAX_GAZE:
        status_data["status"] = "TERMINATED - EXCESSIVE GAZE"

    return frame
