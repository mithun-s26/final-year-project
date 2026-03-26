import logging

import cv2

logger = logging.getLogger(__name__)

# MediaPipe FaceMesh landmark indices used for mouth measurement
_UPPER_LIP = 13
_LOWER_LIP = 14
_RIGHT_CORNER = 78
_LEFT_CORNER = 306


class MouthMonitor:
    def __init__(self, config):
        self.mouth_threshold = config['detection']['mouth']['movement_threshold']
        self.mouth_movement_count = 0
        self.alert_logger = None

    def set_alert_logger(self, alert_logger):
        self.alert_logger = alert_logger

    def monitor_mouth(self, frame, results=None):
        """Return True if the mouth appears to be moving (talking).

        ``results`` is a pre-computed MediaPipe FaceMesh result supplied by the
        engine.  If None the frame is processed internally (fallback only).
        """
        if results is None:
            import mediapipe as mp
            with mp.solutions.face_mesh.FaceMesh(
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            ) as face_mesh:
                import cv2 as _cv2
                results = face_mesh.process(_cv2.cvtColor(frame, _cv2.COLOR_BGR2RGB))

        if not results.multi_face_landmarks:
            return False

        landmarks = results.multi_face_landmarks[0].landmark

        mouth_open  = landmarks[_LOWER_LIP].y - landmarks[_UPPER_LIP].y
        mouth_width = abs(landmarks[_RIGHT_CORNER].x - landmarks[_LEFT_CORNER].x)

        if mouth_open > 0.015 or mouth_width > 0.18:
            self.mouth_movement_count += 1
            if self.mouth_movement_count > self.mouth_threshold and self.alert_logger:
                self.alert_logger.log_alert(
                    'MOUTH_MOVING',
                    'Excessive mouth movement detected (possible talking)',
                )
                self.mouth_movement_count = 0
                return True
            return False

        self.mouth_movement_count = max(0, self.mouth_movement_count - 1)
        return False
