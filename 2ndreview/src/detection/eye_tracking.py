import logging
from datetime import datetime

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# MediaPipe FaceMesh landmark indices
# ---------------------------------------------------------------------------
# Eye corners (for EAR and inter-eye distance)
_LEFT_EYE_EAR  = [33, 160, 158, 133, 153, 144]
_RIGHT_EYE_EAR = [362, 385, 387, 263, 373, 380]

_LEFT_OUTER  = 33    # outer corner of left eye
_RIGHT_OUTER = 263   # outer corner of right eye
_NOSE_TIP    = 4     # nose tip
_CHIN        = 152   # chin bottom


class EyeTracker:
    """Detects gaze direction using head-pose estimation from facial landmarks.

    Head pose is the right signal for proctoring: when a student turns their
    head to look at notes or another person, the nose tip shifts relative to
    the midpoint between the eye corners.  The shift is normalised by the
    inter-eye distance so the threshold is independent of how close the face
    is to the camera.

    Coordinate convention (MediaPipe normalised, 0-1):
        x increases left → right in image
        y increases top  → bottom in image

    Yaw (horizontal head rotation):
        nose moves camera-RIGHT  → subject turned their LEFT  → yaw_ratio > 0
        nose moves camera-LEFT   → subject turned their RIGHT → yaw_ratio < 0
        |yaw_ratio| > yaw_threshold  →  GAZE_AWAY

    Pitch (vertical head rotation):
        nose moves DOWN toward chin  →  looking down  → pitch_ratio high
        nose moves UP toward eyes    →  looking up    → pitch_ratio low
    """

    def __init__(self, config):
        self.config = config
        eye_cfg = config['detection']['eyes']

        self.yaw_threshold   = eye_cfg.get('gaze_yaw_threshold',   0.20)
        self.pitch_up_thresh = eye_cfg.get('gaze_pitch_up',        0.12)
        self.pitch_dn_thresh = eye_cfg.get('gaze_pitch_down',      0.72)
        self.consec_frames   = eye_cfg.get('consecutive_frames',   3)

        # Current gaze state
        self.gaze_direction = 'Center'
        self.eye_ratio      = 0.3

        # Persistence buffer
        self._pending_gaze  = 'Center'
        self._gaze_counter  = 0
        self.gaze_changes   = 0
        self.last_gaze_change = datetime.now()

        self.alert_logger = None

    def set_alert_logger(self, alert_logger):
        self.alert_logger = alert_logger

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def track_eyes(self, frame, results=None):
        """Return (gaze_direction, eye_aspect_ratio).

        ``results`` is the pre-computed MediaPipe FaceMesh result from the
        engine's shared instance.  If None, processes the frame inline.
        """
        try:
            if results is None:
                import mediapipe as mp
                with mp.solutions.face_mesh.FaceMesh(
                    max_num_faces=1, refine_landmarks=True,
                    min_detection_confidence=0.5, min_tracking_confidence=0.5,
                ) as fm:
                    results = fm.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            if not results.multi_face_landmarks:
                return self.gaze_direction, self.eye_ratio

            lm = results.multi_face_landmarks[0].landmark
            h, w = frame.shape[:2]

            # ── Eye Aspect Ratio (blink / eye-openness) ───────────────
            left_pts  = self._pts(lm, _LEFT_EYE_EAR,  w, h)
            right_pts = self._pts(lm, _RIGHT_EYE_EAR, w, h)
            self.eye_ratio = (self._ear(left_pts) + self._ear(right_pts)) / 2.0

            # ── Head-pose gaze via nose position ──────────────────────
            # All coords in normalised (0-1) space — camera-distance independent.
            l_x, l_y = lm[_LEFT_OUTER].x,  lm[_LEFT_OUTER].y
            r_x, r_y = lm[_RIGHT_OUTER].x, lm[_RIGHT_OUTER].y
            n_x, n_y = lm[_NOSE_TIP].x,    lm[_NOSE_TIP].y
            c_y      = lm[_CHIN].y

            # Reference midpoint between the outer eye corners
            mid_x = (l_x + r_x) / 2.0
            mid_y = (l_y + r_y) / 2.0

            # Inter-eye distance: normalisation unit (scales with face size)
            ied = abs(r_x - l_x)
            if ied < 1e-4:
                return self.gaze_direction, self.eye_ratio

            # Yaw: signed horizontal deviation of nose from eye midpoint
            yaw_ratio = (n_x - mid_x) / ied

            # Pitch: nose position between eye-level and chin (0 = eyes, 1 = chin)
            face_h = abs(c_y - mid_y)
            pitch_ratio = (n_y - mid_y) / face_h if face_h > 1e-4 else 0.5

            # ── Map to direction label ────────────────────────────────
            if yaw_ratio > self.yaw_threshold:
                h_dir = 'Left'    # nose to camera-right → subject turned left
            elif yaw_ratio < -self.yaw_threshold:
                h_dir = 'Right'
            else:
                h_dir = ''

            if pitch_ratio < self.pitch_up_thresh:
                v_dir = 'Top'
            elif pitch_ratio > self.pitch_dn_thresh:
                v_dir = 'Down'
            else:
                v_dir = 'Center'

            if v_dir == 'Top':
                new_gaze = f'Top-{h_dir}' if h_dir else 'Top'
            elif v_dir == 'Down':
                new_gaze = 'Down'
            else:
                new_gaze = h_dir or 'Center'

            self._update_gaze(new_gaze)

            # Debug log for calibration (only when gaze is not center)
            if new_gaze != 'Center':
                logger.debug('Gaze=%s  yaw=%.3f  pitch=%.3f', new_gaze, yaw_ratio, pitch_ratio)

            return self.gaze_direction, self.eye_ratio

        except Exception as e:
            if self.alert_logger:
                self.alert_logger.log_alert('EYE_TRACKING_ERROR', str(e))
            return self.gaze_direction, self.eye_ratio

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _pts(landmarks, indices, w, h):
        return np.array([(landmarks[i].x * w,
                          landmarks[i].y * h) for i in indices])

    @staticmethod
    def _ear(eye_pts):
        """Eye Aspect Ratio — Soukupová & Čech (2016)."""
        A = np.linalg.norm(eye_pts[1] - eye_pts[5])
        B = np.linalg.norm(eye_pts[2] - eye_pts[4])
        C = np.linalg.norm(eye_pts[0] - eye_pts[3])
        return (A + B) / (2.0 * C)

    def _update_gaze(self, new_gaze):
        """Accept a direction change only after it is stable for ``consec_frames``."""
        now = datetime.now()
        if new_gaze != self.gaze_direction:
            if new_gaze == self._pending_gaze:
                self._gaze_counter += 1
            else:
                self._pending_gaze = new_gaze
                self._gaze_counter = 1

            if self._gaze_counter >= self.consec_frames:
                self.gaze_direction = new_gaze
                self.gaze_changes  += 1
                self.last_gaze_change = now
                self._gaze_counter  = 0
        else:
            self._gaze_counter = 0

        # Flag rapid back-and-forth eye movement
        if (self.gaze_changes > 3
                and (now - self.last_gaze_change).total_seconds() < 2
                and self.alert_logger):
            self.alert_logger.log_alert('EYE_MOVEMENT', 'Excessive eye movement detected')
            self.gaze_changes = 0
