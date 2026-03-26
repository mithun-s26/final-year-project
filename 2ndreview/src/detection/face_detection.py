import cv2
import torch
from facenet_pytorch import MTCNN
from datetime import datetime

class FaceDetector:
    def __init__(self, config):
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        self.detector = MTCNN(
            keep_all=True,
            post_process=False,
            min_face_size=40,
            thresholds=[0.6, 0.7, 0.7],
            device=self.device
        )
        self.config = config
        self.detection_interval = config['detection']['face']['detection_interval']
        self.min_confidence = config['detection']['face']['min_confidence']
        self.multi_face_threshold = config['detection']['multi_face']['alert_threshold']
        self.face_absence_seconds = config['detection']['face'].get('absence_seconds', 5)
        self.startup_grace_seconds = config['detection']['face'].get('startup_grace_seconds', 5)
        
        self.frame_count = 0
        self.face_present = False
        self.multiple_faces = False
        self.last_face_time = None
        self.alert_logger = None
        self.face_disappeared_start = None
        self.session_start_time = datetime.now()
        self.consecutive_multi_faces = 0

    def set_alert_logger(self, alert_logger):
        self.alert_logger = alert_logger

    def detect_faces(self, frame):
        """Detects face presence and multiple faces in a single pass"""
        self.frame_count += 1
        current_time = datetime.now()
        is_startup = (current_time - self.session_start_time).total_seconds() < self.startup_grace_seconds

        if self.frame_count % self.detection_interval != 0:
            return self.face_present, self.multiple_faces
            
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        boxes, probs = self.detector.detect(rgb_frame)
        
        # 1. Handle Face Presence
        if boxes is not None and len(boxes) > 0 and probs[0] > self.min_confidence:
            if not self.face_present and self.face_disappeared_start:
                duration = (current_time - self.face_disappeared_start).total_seconds()
                if duration > 5 and self.alert_logger:
                    self.alert_logger.log_alert("FACE_REAPPEARED", f"Face reappeared after {duration:.1f}s")
            
            self.face_present = True
            self.last_face_time = current_time
            self.face_disappeared_start = None
        else:
            if self.face_present:
                self.face_disappeared_start = current_time
            self.face_present = False
            
            if not is_startup and self.last_face_time and (current_time - self.last_face_time).total_seconds() > self.face_absence_seconds:
                if self.alert_logger:
                    self.alert_logger.log_alert("FACE_DISAPPEARED", f"Face disappeared for > {self.face_absence_seconds}s")

        # 2. Handle Multiple Faces
        if boxes is not None and len(boxes) > 1:
            high_conf_faces = sum(p > 0.9 for p in probs)
            if high_conf_faces >= 2:
                self.consecutive_multi_faces += 1
                if self.consecutive_multi_faces >= self.multi_face_threshold:
                    self.multiple_faces = True
                    if self.alert_logger:
                        self.alert_logger.log_alert("MULTIPLE_FACES", f"Detected {high_conf_faces} faces")
            else:
                self.consecutive_multi_faces = 0
                self.multiple_faces = False
        else:
            self.consecutive_multi_faces = 0
            self.multiple_faces = False
            
        return self.face_present, self.multiple_faces