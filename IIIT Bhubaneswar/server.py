import os, uuid, time, threading, queue, csv
from typing import Optional
from flask import Flask, request, jsonify
from flask_cors import CORS
import cv2
import numpy as np
import mediapipe as mp
from datetime import datetime
# --- Models ---
from ultralytics import YOLO
YOLO_MODEL = YOLO("yolov8n.pt")
PHONE_LABELS = {"cell phone"}
YOLO_CONF = 0.4

# Simple OpenCV face detection (no MediaPipe face detection needed)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# MediaPipe Face Mesh for existing functionality
import mediapipe as mp
mp_face_mesh = mp.solutions.face_mesh if hasattr(mp, 'solutions') else None
if mp_face_mesh:
    face_mesh = mp_face_mesh.FaceMesh(min_detection_confidence=0.5, min_tracking_confidence=0.5)
    face_mesh_iris = mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.5, min_tracking_confidence=0.5)
else:
    # Fallback - disable face mesh features
    face_mesh = None
    face_mesh_iris = None

# --- Thresholds ---
YAW_THRESH = 10
PITCH_UP = 10
PITCH_DOWN = -10
AFK_SECONDS = 5.0
EAR_BLINK_TH = 0.17
DWELL_SECONDS_IRIS = 1.5
H_ON = 0.019
H_OFF = 0.024
GAZE_V_UP_TH = 0.42
EMA_ALPHA_GAZE = 0.40

app = Flask(__name__)
CORS(app)

# Ensure log directory exists
os.makedirs('proctor_logs', exist_ok=True)
LOG_FILE = 'proctor_logs/afk_events.csv'

def log_afk_event(reason, sess):
    """Log AFK event to CSV file"""
    try:
        file_exists = os.path.isfile(LOG_FILE)
        with open(LOG_FILE, 'a', newline='') as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(['timestamp', 'reason', 'face_violation_count', 'no_face', 'multi_human', 'unknown_present', 'gaze_left', 'gaze_right', 'gaze_up', 'gaze_total', 'phone_present', 'last_gaze_state', 'elapsed_gaze_sec', 'fps'])
            
            timestamp = datetime.now().isoformat()
            gaze_total = sum(sess.gaze_counts.values())
            phone_present = 1 if 'mobile' in reason.lower() else 0
            no_face = 1 if sess.face_violation_count > 0 and 'face' in reason.lower() else 0
            
            writer.writerow([
                timestamp, reason, sess.face_violation_count, no_face, 0, 0,
                sess.gaze_counts.get('Looking Left', 0), sess.gaze_counts.get('Looking Right', 0),
                sess.gaze_counts.get('Looking Up', 0), gaze_total, phone_present,
                sess.current_gaze_state, round(time.time() - sess.state_start_time, 2), sess.current_fps
            ])
            print(f"[LOG] Violation logged: {reason} | FPS: {sess.current_fps}")
    except Exception as e:
        print(f"Logging error: {e}")

# ---------------- Session store ----------------
class Session:
    def __init__(self, sid: str):
        self.sid = sid
        self.frames = queue.Queue(maxsize=3)
        self.done = False
        self.reason: Optional[str] = None
        self.t0 = time.time()
        # Proctoring state
        self.enrolled = False

        self.face_violation_count = 0
        self.gaze_counts = {"Looking Left": 0, "Looking Right": 0, "Looking Up": 0}
        self.iris_faults = 0
        self.current_gaze_state = "Forward"
        self.state_start_time = time.time()
        self.gaze_episode_active = {"Looking Left": False, "Looking Right": False, "Looking Up": False}
        self.gH_s = None
        self.gV_s = None
        self.eye_state = "Center"
        self.last_iris_state = "OK"
        self.iris_state_start = time.time()
        self.iris_episode_active = False
        self.thread = threading.Thread(target=self.worker, daemon=True)
        self.thread.start()
        # Live violation tracking
        self.live_violations = []
        # FPS tracking
        self.current_fps = 0

    def set_done(self, reason: str):
        self.done = True
        self.reason = reason

    def worker(self):
        """
        Read frames from queue and run proctor logic.
        If AFK is detected, set self.done/reason.
        """
        while not self.done:
            try:
                frame = self.frames.get(timeout=1.0)  # BGR numpy array
            except queue.Empty:
                # If we haven't received frames for a while, end session
                if time.time() - self.t0 > 20 and self.frames.empty():
                    self.set_done("No frames received — ending session")
                continue

            self.t0 = time.time()

            # ---- Call your full proctor logic here ----
            # Return a reason string to end; or None to continue
            reason = process_frame(frame, self)

            if reason:
                log_afk_event(reason, self)
                self.set_done(reason)

# In-memory store; for real deployment, use Redis/etc.
SESSIONS: dict[str, Session] = {}

# ---------------- Helper functions ----------------
def get_face_detections_safe(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)
    return len(faces)

def classify_direction(x_deg, y_deg):
    if y_deg < -YAW_THRESH:
        return "Looking Left"
    elif y_deg > YAW_THRESH:
        return "Looking Right"
    elif x_deg > PITCH_UP:
        return "Looking Up"
    elif x_deg < PITCH_DOWN:
        return "Looking Down"
    return "Forward"

def _pt(lms, idx, W, H):
    lm = lms[idx]
    return np.array([lm.x * W, lm.y * H], dtype=np.float32)

def eye_metrics(lms, W, H, side="right"):
    if side == "right":
        i_l, i_r, i_up, i_dn, iris_ids = 33, 133, 159, 145, [474, 475, 476, 477]
    else:
        i_l, i_r, i_up, i_dn, iris_ids = 362, 263, 386, 374, [469, 470, 471, 472]
    L = _pt(lms, i_l, W, H)
    R = _pt(lms, i_r, W, H)
    U = _pt(lms, i_up, W, H)
    D = _pt(lms, i_dn, W, H)
    iris = np.stack([_pt(lms, i, W, H) for i in iris_ids], 0).mean(0)
    eye_w = max(1.0, np.linalg.norm(R - L))
    eye_h = max(1.0, np.linalg.norm(D - U))
    gH = (iris[0] - L[0]) / eye_w
    gV = (iris[1] - U[1]) / eye_h
    EAR = eye_h / eye_w
    return float(np.clip(gH, 0, 1)), float(np.clip(gV, 0, 1)), EAR

def ema(prev, x, a):
    return (1 - a) * prev + a * x if prev is not None else x

def update_eye_state(prev_state, gH, gV):
    left_on = gH < (0.5 - H_ON)
    left_off = gH > (0.5 - H_OFF)
    right_on = gH > (0.5 + H_ON)
    right_off = gH < (0.5 + H_OFF)
    up_on_abs = gV < GAZE_V_UP_TH
    state = prev_state
    if prev_state == "Up":
        if not up_on_abs:
            state = "Center"
    elif prev_state == "Left":
        if left_off:
            state = "Center"
        if up_on_abs:
            state = "Up"
    elif prev_state == "Right":
        if right_off:
            state = "Center"
        if up_on_abs:
            state = "Up"
    else:
        if up_on_abs:
            state = "Up"
        elif left_on:
            state = "Left"
        elif right_on:
            state = "Right"
    return state

# ---------------- Core logic hook ----------------
def process_frame(frame_bgr: np.ndarray, sess) -> Optional[str]:
    H, W = frame_bgr.shape[:2]
    print(f"[PROCESS] Processing frame {W}x{H}")
    
    # 1) Enrollment phase
    if not sess.enrolled:
        face_count = get_face_detections_safe(frame_bgr)
        print(f"[ENROLL] Checking enrollment, faces detected: {face_count}")
        if face_count == 1:
            sess.enrolled = True
            print(f"[ENROLL] ✓ Session enrolled with 1 face detected")
        return None
    
    # 2) Face verification
    face_count = get_face_detections_safe(frame_bgr)
    multi_human = face_count > 1
    no_face = face_count == 0
    
    if no_face or multi_human:
        sess.face_violation_count += 1
        print(f"[FACE] Violation: faces={face_count}, count={sess.face_violation_count}")
        # Log immediately
        violation_msg = f"Face violation: {face_count} faces detected"
        sess.live_violations.append({"type": "face", "msg": violation_msg, "time": time.time()})
        if sess.face_violation_count > 3:
            return "AFK detected with face proctoring — test finished"
    
    # 3) Phone detection
    print(f"[YOLO] Running phone detection...")
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    res = YOLO_MODEL.predict(source=rgb, conf=YOLO_CONF, verbose=False)[0]
    detected_objects = []
    for cls_idx, conf in zip(res.boxes.cls.cpu().numpy(), res.boxes.conf.cpu().numpy()):
        cls_name = YOLO_MODEL.model.names[int(cls_idx)]
        detected_objects.append(f"{cls_name}({conf:.2f})")
        if cls_name in PHONE_LABELS and float(conf) >= YOLO_CONF:
            print(f"[DEVICE] ❗ Mobile phone detected! conf={conf:.2f}")
            sess.live_violations.append({"type": "device", "msg": "Mobile phone detected", "time": time.time()})
            return "AFK use of mobile — test finished"
    if detected_objects:
        print(f"[YOLO] Detected: {', '.join(detected_objects[:5])}")
    
    # 4) Head pose gaze tracking
    if face_mesh:
        print(f"[MEDIAPIPE] Running face mesh...")
        rgb_pose = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb_pose.flags.writeable = False
        results_pose = face_mesh.process(rgb_pose)
        rgb_pose.flags.writeable = True
        
        if results_pose.multi_face_landmarks:
            print(f"[MEDIAPIPE] Face landmarks detected")
            for face_landmarks in results_pose.multi_face_landmarks:
                face_2d, face_3d = [], []
                for idx, lm in enumerate(face_landmarks.landmark):
                    if idx in (33, 263, 1, 61, 291, 199):
                        xi, yi = int(lm.x * W), int(lm.y * H)
                        face_2d.append([xi, yi])
                        face_3d.append([xi, yi, lm.z])
            
                if len(face_2d) >= 6:
                    face_2d = np.array(face_2d, dtype=np.float64)
                    face_3d = np.array(face_3d, dtype=np.float64)
                    focal_length = 1 * W
                    cam_matrix = np.array([[focal_length, 0, H / 2], [0, focal_length, W / 2], [0, 0, 1]])
                    dist_matrix = np.zeros((4, 1), dtype=np.float64)
                    ok_pnp, rot_vec, _ = cv2.solvePnP(face_3d, face_2d, cam_matrix, dist_matrix, flags=cv2.SOLVEPNP_ITERATIVE)
                
                    if ok_pnp:
                        rmat, _ = cv2.Rodrigues(rot_vec)
                        angles, *_ = cv2.RQDecomp3x3(rmat)
                        x, y = angles[0] * 360, angles[1] * 360
                        text = classify_direction(x, y)
                        
                        print(f"[GAZE] Direction: {text} (x={x:.1f}, y={y:.1f})")
                    
                        now = time.time()
                        disallowed_gaze = text in ("Looking Left", "Looking Right", "Looking Up")
                        if text != sess.current_gaze_state:
                            sess.current_gaze_state = text
                            sess.state_start_time = now
                            for k in sess.gaze_episode_active:
                                if k != text:
                                    sess.gaze_episode_active[k] = False
                    
                        elapsed = now - sess.state_start_time
                        if disallowed_gaze and elapsed >= AFK_SECONDS:
                            if not sess.gaze_episode_active[sess.current_gaze_state]:
                                sess.gaze_counts[sess.current_gaze_state] += 1
                                sess.gaze_episode_active[sess.current_gaze_state] = True
                                print(f"[GAZE] Violation: {sess.current_gaze_state} for {elapsed:.1f}s")
                                sess.live_violations.append({"type": "gaze", "msg": f"{sess.current_gaze_state} for {elapsed:.1f}s", "time": time.time()})
                    
                        total_gaze = sum(sess.gaze_counts.values())
                        if (sess.gaze_counts["Looking Left"] > 5 or sess.gaze_counts["Looking Right"] > 5 or 
                            sess.gaze_counts["Looking Up"] > 5 or total_gaze > 8):
                            return "AFK detected with away looking — test finished"
                        break
    
    # 5) Iris tracking
    if face_mesh_iris:
        iris_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        iris_rgb.flags.writeable = False
        res_iris = face_mesh_iris.process(iris_rgb)
        iris_rgb.flags.writeable = True
        
        if res_iris.multi_face_landmarks:
            lms = res_iris.multi_face_landmarks[0].landmark
            gh_r, gv_r, ear_r = eye_metrics(lms, W, H, "right")
            gh_l, gv_l, ear_l = eye_metrics(lms, W, H, "left")
            ear = (ear_r + ear_l) * 0.5
            
            if ear >= EAR_BLINK_TH:
                gH = (gh_r + gh_l) * 0.5
                gV = (gv_r + gv_l) * 0.5
                sess.gH_s = ema(sess.gH_s, gH, EMA_ALPHA_GAZE)
                sess.gV_s = ema(sess.gV_s, gV, EMA_ALPHA_GAZE)
                
                sess.eye_state = update_eye_state(sess.eye_state, sess.gH_s, sess.gV_s)
                iris_flag = sess.eye_state in ("Left", "Right", "Up")
                
                now2 = time.time()
                iris_state = "AFK_IRIS" if iris_flag else "OK"
                if iris_state != sess.last_iris_state:
                    sess.last_iris_state = iris_state
                    sess.iris_state_start = now2
                    sess.iris_episode_active = False
                
                iris_elapsed = now2 - sess.iris_state_start
                if iris_state == "AFK_IRIS" and iris_elapsed >= DWELL_SECONDS_IRIS and not sess.iris_episode_active:
                    sess.iris_faults += 1
                    sess.iris_episode_active = True
                
                if sess.iris_faults > 15:
                    return "AFK detected (iris) — test finished"
    
    return None

# ---------------- API ----------------


@app.route("/start", methods=["POST"])
def start():
    sid = str(uuid.uuid4())
    SESSIONS[sid] = Session(sid)
    return jsonify({"session_id": sid})

@app.route("/frame", methods=["POST"])
def ingest():
    sid = request.form.get("session_id")
    if not sid or sid not in SESSIONS:
        return jsonify({"error":"invalid session_id"}), 400
    if "frame" not in request.files:
        return jsonify({"error":"no frame"}), 400
    sess = SESSIONS[sid]
    if sess.done:
        return jsonify({"ok": True, "done": True, "reason": sess.reason})

    file = request.files["frame"]
    fps_value = request.form.get("fps", "0")
    
    data = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        return jsonify({"error":"bad image"}), 400

    print(f"[FRAME] Received frame for session {sid[:8]}... | Gaze: {sess.current_gaze_state} | FPS: {fps_value}")
    
    # Store FPS in session for logging
    sess.current_fps = int(fps_value)
    
    # push into queue (drop oldest if full)
    try:
        if sess.frames.full():
            _ = sess.frames.get_nowait()
        sess.frames.put_nowait(img)
    except queue.Full:
        pass

    return jsonify({"ok": True, "gaze_state": sess.current_gaze_state, "violations": sess.live_violations[-10:]})

@app.route("/status", methods=["GET"])
def status():
    sid = request.args.get("session_id")
    if not sid or sid not in SESSIONS:
        return jsonify({"error":"invalid session_id"}), 400
    sess = SESSIONS[sid]
    return jsonify({"done": sess.done, "reason": sess.reason})

@app.route("/stop", methods=["POST"])
def stop():
    js = request.get_json(force=True)
    sid = js.get("session_id")
    reason = js.get("reason", "Stopped")
    if not sid or sid not in SESSIONS:
        return jsonify({"ok": True})
    SESSIONS[sid].set_done(reason)
    return jsonify({"ok": True})

if __name__ == "__main__":
    # Run with: python server.py
    # Then open index.html from the same host/port (or allow CORS as needed).
    app.run(host="0.0.0.0", port=5000, debug=False)
