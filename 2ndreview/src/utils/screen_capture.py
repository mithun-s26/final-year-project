import os
import threading
import time
from datetime import datetime

import cv2
import numpy as np
from mss import mss


class ScreenRecorder:
    def __init__(self, config):
        self.config = config['screen']
        self.recording_path = config['video']['recording_path']
        self.writer = None
        self.frame_count = 0
        self._stop_event = threading.Event()
        self._thread = None
        self.filename = None

        # Resolve the target monitor region in the main thread
        self._monitor = self._probe_monitor(self.config.get('monitor_index', 0))

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start_recording(self):
        os.makedirs(self.recording_path, exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.filename = os.path.join(self.recording_path, f'screen_{timestamp}.mp4')
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.writer = cv2.VideoWriter(
            self.filename,
            fourcc,
            self.config['fps'],
            (self._monitor['width'], self._monitor['height']),
        )
        self.frame_count = 0
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()

    def stop_recording(self):
        self._stop_event.set()
        if self._thread:
            self._thread.join()
            self._thread = None
        if self.writer:
            self.writer.release()
            self.writer = None
        return {
            'filename': self.filename,
            'frame_count': self.frame_count,
            'duration': self.frame_count / self.config['fps'] if self.config['fps'] else 0,
        }

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    @staticmethod
    def _probe_monitor(monitor_index):
        """Read monitor geometry in the calling thread, then discard MSS."""
        with mss() as sct:
            monitors = sct.monitors  # index 0 = virtual full desktop
            real_monitors = monitors[1:]
            if monitor_index < len(real_monitors):
                return dict(real_monitors[monitor_index])
            return dict(real_monitors[0])

    def _capture_loop(self):
        """Screen capture runs entirely inside this thread — MSS is thread-local."""
        with mss() as sct:
            interval = 1.0 / self.config['fps']
            while not self._stop_event.is_set():
                screenshot = sct.grab(self._monitor)
                frame = cv2.cvtColor(np.array(screenshot), cv2.COLOR_BGRA2BGR)
                expected = (self._monitor['width'], self._monitor['height'])
                if (frame.shape[1], frame.shape[0]) != expected:
                    frame = cv2.resize(frame, expected)
                if self.writer:
                    self.writer.write(frame)
                    self.frame_count += 1
                time.sleep(interval)
