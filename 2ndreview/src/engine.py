import logging
import threading
import time
from datetime import datetime

import cv2
import yaml

from src.detection.audio_detection import AudioMonitor
from src.detection.eye_tracking import EyeTracker
from src.detection.face_detection import FaceDetector
from src.detection.object_detection import ObjectDetector
from src.reporting.report_generator import ReportGenerator
from src.utils.alert_system import AlertSystem
from src.utils.logging import AlertLogger
from src.utils.screenshot_utils import ViolationCapturer
from src.utils.video_utils import VideoRecorder
from src.utils.violation_logger import ViolationLogger
from src.utils.screen_capture import ScreenRecorder

logger = logging.getLogger(__name__)


class ProctorEngine:
    def __init__(self, config_path='config/config.yaml'):
        self.config_path = config_path
        with open(config_path) as f:
            self.config = yaml.safe_load(f)

        # Lightweight components initialised immediately
        self.alert_logger = AlertLogger(self.config)
        self.alert_system = AlertSystem(self.config)
        self.violation_capturer = ViolationCapturer(self.config)
        self.violation_logger = ViolationLogger(self.config)
        self.report_generator = ReportGenerator(self.config)
        self.video_recorder = VideoRecorder(self.config)
        self.screen_recorder = ScreenRecorder(self.config)

        # Heavy AI components — lazy-loaded inside the monitor thread
        self.audio_monitor = None
        self.detectors = []

        self.total_violations = 0
        self.max_violations = self.config['logging'].get('max_violations', 5)
        self.alert_cooldown = self.config['logging'].get('alert_cooldown', 10)
        self.grace_period = self.config['logging'].get('grace_period', 10)
        self.last_violation_times = {}

        self.current_frame = None
        self.is_running = False
        self.status = 'READY'
        self.lock = threading.Lock()
        self.thread = None
        self.final_report_path = None

        self.student_info = {
            'id': 'STUDENT_001',
            'name': 'John Doe',
            'exam': 'Final Examination',
            'course': 'Computer Science 101',
        }

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start(self):
        with self.lock:
            if self.is_running:
                return
            self.is_running = True
            self.status = 'INITIALIZING'

        self.thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.thread.start()

    def stop(self):
        """Manually stop the engine and return the report path."""
        if self.is_running:
            self.is_running = False
            if self.thread and self.thread.is_alive():
                self.thread.join(timeout=5)
        return self.final_report_path

    def get_frame(self):
        with self.lock:
            if self.current_frame is None:
                return None
            ret, buffer = cv2.imencode('.jpg', self.current_frame)
            return buffer.tobytes() if ret else None

    def get_status(self):
        return {
            'status': self.status,
            'violations': self.total_violations,
            'max_violations': self.max_violations,
            'report_generated': self.final_report_path,
        }

    # ------------------------------------------------------------------
    # Internal initialisation
    # ------------------------------------------------------------------

    def _initialize_components(self):
        """Heavy model loading — runs inside the monitor thread."""
        try:
            logger.info('Initializing AI models...')
            import mediapipe as mp

            self.audio_monitor = AudioMonitor(self.config)
            self.audio_monitor.alert_system = self.alert_system
            self.audio_monitor.alert_logger = self.alert_logger
            self.audio_monitor.external_callback = self._handle_external_violation

            self.detectors = [
                FaceDetector(self.config),   # index 0
                EyeTracker(self.config),     # index 1
                ObjectDetector(self.config), # index 2
            ]

            # Single shared FaceMesh — used by EyeTracker
            self.mp_face_mesh = mp.solutions.face_mesh.FaceMesh(
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )

            for detector in self.detectors:
                if hasattr(detector, 'set_alert_logger'):
                    detector.set_alert_logger(self.alert_logger)

            logger.info('AI models initialized successfully.')
            return True
        except Exception as e:
            logger.critical('Failed to initialize AI models: %s', e)
            return False

    # ------------------------------------------------------------------
    # External violation callback (called from AudioMonitor thread)
    # ------------------------------------------------------------------

    def _handle_external_violation(self, violation_type):
        with self.lock:
            if not self.is_running:
                return

            current_time = time.time()
            if current_time - self.last_violation_times.get(violation_type, 0) < self.alert_cooldown:
                return

            self.total_violations += 1
            self.last_violation_times[violation_type] = current_time
            logger.warning('VIOLATION (Audio): %s (%d/%d)',
                           violation_type, self.total_violations, self.max_violations)

            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
            self.violation_logger.log_violation(
                violation_type,
                timestamp,
                {'info': 'Audio detected violation'},
            )

            if self.total_violations >= self.max_violations:
                self.status = f'TERMINATED: {violation_type}'
                self.is_running = False

    # ------------------------------------------------------------------
    # Main monitoring loop
    # ------------------------------------------------------------------

    def _monitor_loop(self):
        if not self._initialize_components():
            with self.lock:
                self.status = 'ERROR: Initialization Failed'
                self.is_running = False
            return

        logger.info('Opening video source: %s', self.config['video']['source'])
        cap = cv2.VideoCapture(self.config['video']['source'])

        if not cap.isOpened():
            logger.error('Could not open video source.')
            with self.lock:
                self.status = 'ERROR: Camera not found'
                self.is_running = False
            return

        if self.config['detection']['audio_monitoring'].get('enabled', True):
            self.audio_monitor.start()

        if self.config['screen']['recording']:
            self.screen_recorder.start_recording()

        self.video_recorder.start_recording()

        with self.lock:
            self.status = 'MONITORING'

        start_time = time.time()
        target_fps = self.config['video'].get('fps', 30)
        frame_delay = 1.0 / target_fps

        while self.is_running:
            loop_start = time.time()
            try:
                ret, frame = cap.read()
                if not ret:
                    logger.error('Failed to grab frame — camera disconnected.')
                    with self.lock:
                        self.status = 'ERROR: Camera disconnected'
                    break

                results = {
                    'face_present': False,
                    'gaze_direction': 'Center',
                    'eye_ratio': 0.3,
                    'multiple_faces': False,
                    'objects_detected': False,
                    'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                }

                # 1. Face presence & multi-face (single MTCNN pass)
                results['face_present'], results['multiple_faces'] = (
                    self.detectors[0].detect_faces(frame)
                )

                # 2. Gaze tracking — only when a face is confirmed present.
                #    Skipping on empty frames avoids stale cached gaze state leaking
                #    into violation decisions and saves unnecessary FaceMesh CPU.
                if results['face_present']:
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mesh_results = self.mp_face_mesh.process(rgb_frame)
                    results['gaze_direction'], results['eye_ratio'] = (
                        self.detectors[1].track_eyes(frame, mesh_results)
                    )

                # 3. Object detection (YOLO, rate-limited internally)
                results['objects_detected'] = self.detectors[2].detect_objects(frame)

                # Build the list of active violations for this frame.
                # Face-presence violations are mutually exclusive with behavioural ones.
                candidates = []
                if not results['face_present']:
                    candidates.append('FACE_DISAPPEARED')
                else:
                    if results['multiple_faces']:
                        candidates.append('MULTIPLE_FACES')
                    # Strict mode: anything other than straight-ahead center is suspicious.
                    elif results['gaze_direction'] != 'Center':
                        candidates.append('GAZE_AWAY')

                # Object violations are independent of face state
                if results['objects_detected']:
                    candidates.append('OBJECT_DETECTED')

                # Process each candidate independently — each has its own cooldown,
                # so simultaneous violations (e.g. GAZE_AWAY + OBJECT_DETECTED) are
                # both counted once their respective cooldowns have elapsed.
                if candidates and self.is_running:
                    current_time = time.time()
                    elapsed_since_start = current_time - start_time

                    if elapsed_since_start > self.grace_period:
                        for violation_type in candidates:
                            last_seen = self.last_violation_times.get(violation_type, 0)
                            if current_time - last_seen < self.alert_cooldown:
                                continue  # still in cooldown for this type

                            self.total_violations += 1
                            self.last_violation_times[violation_type] = current_time
                            logger.warning('VIOLATION: %s (%d/%d)',
                                           violation_type,
                                           self.total_violations,
                                           self.max_violations)

                            self.alert_system.speak_alert(violation_type)

                            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
                            self.violation_capturer.capture_violation(
                                frame, violation_type, timestamp
                            )
                            self.violation_logger.log_violation(
                                violation_type,
                                timestamp,
                                {'cooldown_interval': self.alert_cooldown,
                                 'frame': results},
                            )

                            if self.total_violations >= self.max_violations:
                                with self.lock:
                                    self.status = f'TERMINATED: {violation_type}'
                                    self.is_running = False
                                break

                remaining = max(0, self.max_violations - self.total_violations)
                self._display_on_frame(frame, results, remaining)

                if self.is_running:
                    self.video_recorder.record_frame(frame)

                with self.lock:
                    self.current_frame = frame.copy()

                elapsed = time.time() - loop_start
                sleep_time = frame_delay - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)

            except Exception as e:
                logger.exception('Unexpected error in monitoring loop: %s', e)
                time.sleep(1)

        cap.release()
        logger.info('Monitoring loop ended. Finalizing session...')

        # Clean up components
        if self.audio_monitor:
            self.audio_monitor.stop()
        if self.config['screen']['recording']:
            self.screen_recorder.stop_recording()
        self.video_recorder.stop_recording()

        # Generate final report
        logger.info('Generating final report for %s...', self.student_info['id'])
        violations = self.violation_logger.get_violations()
        self.final_report_path = self.report_generator.generate_report(
            self.student_info, violations
        )
        logger.info('Report generated: %s', self.final_report_path)

        with self.lock:
            self.is_running = False
            if not self.status.startswith('TERMINATED'):
                self.status = 'COMPLETED'

    # ------------------------------------------------------------------
    # Frame annotation
    # ------------------------------------------------------------------

    def _display_on_frame(self, frame, results, remaining_violations):
        y_offset = 30
        line_height = 30

        status_items = [
            f"Face: {'Present' if results['face_present'] else 'Absent'}",
            f"Gaze: {results['gaze_direction']}",
            f"Eyes: {'Open' if results['eye_ratio'] > 0.25 else 'Closed'}",
        ]

        for item in status_items:
            cv2.putText(frame, item, (10, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            y_offset += line_height

        cv2.putText(
            frame,
            f'VIOLATIONS REMAINING: {remaining_violations}',
            (10, frame.shape[0] - 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2,
        )
