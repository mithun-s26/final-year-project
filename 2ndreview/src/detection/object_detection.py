import logging
import time

import cv2
import torch
from ultralytics import YOLO

logger = logging.getLogger(__name__)

_FORBIDDEN_CLASSES = {
    73: 'book',
    67: 'cell phone',
}


class ObjectDetector:
    def __init__(self, config):
        self.config = config['detection']['objects']
        self.alert_logger = None
        self._last_detection_time = 0.0
        self._min_interval = 1.0 / self.config['max_fps']
        self._initialize_model()

    def _initialize_model(self):
        try:
            self.model = YOLO('models/yolov8n.pt')
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            self.model.overrides['conf']   = self.config['min_confidence']
            self.model.overrides['device'] = device
            self.model.overrides['imgsz']  = 320
            self.model.overrides['iou']    = 0.45

            # Warm up
            dummy = torch.zeros((1, 3, 320, 320)).to(device)
            self.model(dummy, verbose=False)
        except Exception as e:
            raise RuntimeError(f'Failed to initialize object detector: {e}') from e

    def set_alert_logger(self, alert_logger):
        self.alert_logger = alert_logger

    def detect_objects(self, frame, visualize=False):
        """Return True if a forbidden object is detected in *frame*.

        Detection is rate-limited to ``max_fps`` to keep CPU/GPU load manageable.
        """
        now = time.time()
        if now - self._last_detection_time < self._min_interval:
            return False
        self._last_detection_time = now

        try:
            orig_h, orig_w = frame.shape[:2]
            scale_w = orig_w / 320
            scale_h = orig_h / 320
            resized = cv2.resize(frame, (320, int(orig_h * 320 / orig_w)))

            results = self.model(resized, verbose=False)
            detected = False

            for result in results:
                for box in result.boxes:
                    cls  = int(box.cls)
                    conf = float(box.conf)
                    if cls not in _FORBIDDEN_CLASSES or conf <= self.config['min_confidence']:
                        continue

                    detected = True
                    label = _FORBIDDEN_CLASSES[cls]
                    if self.alert_logger:
                        self.alert_logger.log_alert(
                            'FORBIDDEN_OBJECT',
                            f'Detected {label} with confidence {conf:.2f}',
                        )

                    if visualize:
                        x1, y1, x2, y2 = box.xyxy[0]
                        x1, x2 = int(x1 * scale_w), int(x2 * scale_w)
                        y1, y2 = int(y1 * scale_h), int(y2 * scale_h)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                        cv2.putText(frame, f'{label} {conf:.2f}', (x1, y1 - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

            return detected

        except Exception as e:
            if self.alert_logger:
                self.alert_logger.log_alert('OBJECT_DETECTION_ERROR',
                                            f'Object detection failed: {e}')
            return False
