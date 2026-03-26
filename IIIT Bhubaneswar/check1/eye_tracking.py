import cv2, mediapipe as mp, numpy as np, time, sys

# ---- Optional beep ----
try:
    import winsound
    def beep():
        try: winsound.Beep(1000, 200)
        except: sys.stdout.write('\a'); sys.stdout.flush()
except Exception:
    def beep(): sys.stdout.write('\a'); sys.stdout.flush()

# ---- MediaPipe FaceMesh (iris enabled) ----
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,        # iris landmarks 469–478
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# =================== Balanced settings ===================
HEAD_GATE       = False      # ignore head pose (pure iris); set True to require straight head
EAR_BLINK_TH    = 0.17       # skip closed/blink frames
DWELL_SECONDS   = 1.5        # continuous time before counting (balanced)

# Left/Right hysteresis — a bit more sensitive than default, not ultra
H_ON   = 0.019   # enter Left if gH < 0.5-0.020, Right if gH > 0.5+0.020
H_OFF  = 0.024   # leave Left/Right once quite near center

# Up threshold — NORMAL (not too sensitive)
GAZE_V_UP_TH = 0.42   # smaller gV = higher in eye = looking up

EMA_ALPHA_GAZE = 0.40  # smoothing for gaze
EMA_ALPHA_HEAD = 0.35  # used only if HEAD_GATE=True
# =========================================================

def _pt(lms, idx, W, H):
    lm = lms[idx]; return np.array([lm.x * W, lm.y * H], dtype=np.float32)

def eye_metrics(lms, W, H, side="right"):
    if side == "right":
        i_l, i_r, i_up, i_dn, iris_ids = 33,133,159,145,[474,475,476,477]
    else:
        i_l, i_r, i_up, i_dn, iris_ids = 362,263,386,374,[469,470,471,472]
    L=_pt(lms,i_l,W,H); R=_pt(lms,i_r,W,H); U=_pt(lms,i_up,W,H); D=_pt(lms,i_dn,W,H)
    iris = np.stack([_pt(lms,i,W,H) for i in iris_ids],0).mean(0)
    eye_w = max(1.0, np.linalg.norm(R-L)); eye_h = max(1.0, np.linalg.norm(D-U))
    gH = (iris[0]-L[0])/eye_w  # 0..1 left..right
    gV = (iris[1]-U[1])/eye_h  # 0..1 up..down
    EAR = eye_h/eye_w
    return float(np.clip(gH,0,1)), float(np.clip(gV,0,1)), EAR, iris, (L,R,U,D)

def head_angles_deg(lms, W, H):
    idxs = [1,199,33,263,61,291]
    pts2 = np.array([_pt(lms,i,W,H) for i in idxs], dtype=np.float64)
    pts3 = np.array([[0,0,0],[0,-63,-12],[-43,32,-30],[43,32,-30],[-28,-28,-24],[28,-28,-24]], dtype=np.float64)
    cam = np.array([[W,0,W/2],[0,W,H/2],[0,0,1]], dtype=np.float64); dist=np.zeros((4,1))
    ok,rvec,tvec = cv2.solvePnP(pts3, pts2, cam, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok: return 0.0,0.0,0.0
    rmat,_ = cv2.Rodrigues(rvec); angles,*_ = cv2.RQDecomp3x3(rmat)  # degrees
    return float(angles[0]), float(angles[1]), float(angles[2])

def ema(prev,x,a): return (1-a)*prev + a*x if prev is not None else x

def update_eye_state(prev_state, gH, gV):
    """
    Balanced L/R with hysteresis; Up uses absolute normal threshold.
    Priority: Up > Left > Right.
    """
    left_on  = gH < (0.5 - H_ON);   left_off  = gH > (0.5 - H_OFF)
    right_on = gH > (0.5 + H_ON);   right_off = gH < (0.5 + H_OFF)
    up_on_abs = gV < GAZE_V_UP_TH

    state = prev_state
    if prev_state == "Up":
        if not up_on_abs: state = "Center"
    elif prev_state == "Left":
        if left_off: state = "Center"
        if up_on_abs: state = "Up"
    elif prev_state == "Right":
        if right_off: state = "Center"
        if up_on_abs: state = "Up"
    else:  # Center
        if up_on_abs: state = "Up"
        elif left_on: state = "Left"
        elif right_on: state = "Right"
    return state

# ---------------------- Main ----------------------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Camera not accessible."); sys.exit(1)

gH_s=gV_s=None
eye_state="Center"
last_mis_state="OK"
state_start=time.time()
count=0; episode_active=False

print("Balanced Iris Tracker: L/R slightly more sensitive, Up normal, dwell 1.2s.")
print(f"H_ON={H_ON}, H_OFF={H_OFF}, Up<th={GAZE_V_UP_TH}")

while True:
    ok, frame0 = cap.read()
    if not ok: break
    frame = cv2.flip(frame0, 1)
    H,W = frame.shape[:2]

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb.flags.writeable=False
    res = face_mesh.process(rgb)
    rgb.flags.writeable=True

    if res.multi_face_landmarks:
        lms = res.multi_face_landmarks[0].landmark

        # Eyes (avg both), with smoothing
        gh_r,gv_r,ear_r,iris_r,box_r = eye_metrics(lms, W, H, "right")
        gh_l,gv_l,ear_l,iris_l,box_l = eye_metrics(lms, W, H, "left")
        ear = (ear_r+ear_l)*0.5
        if ear < EAR_BLINK_TH:
            cv2.putText(frame,"Blink — skipping",(20,40),
                        cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,0,255),2)
            cv2.imshow("Iris Tracker (Balanced)", frame)
            if cv2.waitKey(1)&0xFF==27: break
            continue

        gH = (gh_r+gh_l)/2; gV = (gv_r+gv_l)/2
        gH_s = ema(gH_s, gH, EMA_ALPHA_GAZE)
        gV_s = ema(gV_s, gV, EMA_ALPHA_GAZE)

        # Optional head gate
        head_ok = True
        if HEAD_GATE:
            pitch,yaw,_ = head_angles_deg(lms, W, H)
            head_ok = (abs(yaw) <= 15.0 and abs(pitch) <= 15.0)

        # Eye state & mismatch
        eye_state = update_eye_state(eye_state, gH_s, gV_s)
        mis_state = f"Eyes{eye_state}" if head_ok and eye_state in ("Left","Right","Up") else "OK"

        # Dwell counter
        now = time.time()
        if mis_state != last_mis_state:
            last_mis_state = mis_state
            state_start = now
            episode_active = False
        elapsed = now - state_start
        if mis_state != "OK" and elapsed >= DWELL_SECONDS and not episode_active:
            count += 1
            episode_active = True
            beep()
            print(f"[EVENT] {mis_state} for {elapsed:.2f}s -> count={count}")

        # ---- Visualization ----
        for iris in (iris_r, iris_l):
            cv2.circle(frame, tuple(iris.astype(int)), 2, (0,255,255), -1)
        for (L,R,U,D) in (box_r, box_l):
            cv2.rectangle(frame,(int(L[0]),int(U[1])),(int(R[0]),int(D[1])),(255,0,0),1)

        dx=(gH_s-0.5)*2.0; dy=(gV_s-0.5)*2.0
        for iris in (iris_r, iris_l):
            p1=(int(iris[0]),int(iris[1]))
            p2=(int(iris[0]+dx*25),int(iris[1]+dy*25))
            cv2.arrowedLine(frame,p1,p2,(0,255,255),2,tipLength=0.35)

        cv2.putText(frame, f"gH:{gH_s:.3f} gV:{gV_s:.3f} EAR:{ear:.2f}",
                    (20,30), cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,0),2)
        cv2.putText(frame, f"Eye:{eye_state} Mismatch:{mis_state} Dwell:{elapsed:.2f}s Count:{count}",
                    (20,70), cv2.FONT_HERSHEY_SIMPLEX,0.8,
                    (0,0,255) if mis_state!="OK" else (0,165,255),2)
        cv2.putText(frame, f"L/R hysteresis H_ON={H_ON:.3f}, H_OFF={H_OFF:.3f} | Up<th={GAZE_V_UP_TH:.2f} | Dwell={DWELL_SECONDS:.1f}s",
                    (20,100), cv2.FONT_HERSHEY_SIMPLEX,0.6,(180,180,180),1)
    else:
        cv2.putText(frame,"No face detected",(20,40),
                    cv2.FONT_HERSHEY_SIMPLEX,1.0,(0,0,255),2)

    cv2.imshow("Iris Tracker (Balanced)", frame)
    if cv2.waitKey(1) & 0xFF == 27: break

cap.release()
cv2.destroyAllWindows()
