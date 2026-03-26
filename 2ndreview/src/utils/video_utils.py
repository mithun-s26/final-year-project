import os
from datetime import datetime

import cv2


class VideoRecorder:
    def __init__(self, config):
        self.recording_path = config['video']['recording_path']
        self.resolution = tuple(config['video']['resolution'])
        self.fps = config['video']['fps']
        self.writer = None
        self.filename = None
        self.frame_count = 0
        self.start_time = None

    def start_recording(self):
        os.makedirs(self.recording_path, exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.filename = os.path.join(self.recording_path, f'webcam_{timestamp}.mp4')
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.writer = cv2.VideoWriter(self.filename, fourcc, self.fps, self.resolution)
        self.frame_count = 0
        self.start_time = datetime.now()

    def record_frame(self, frame):
        if not self.writer:
            return
        if (frame.shape[1], frame.shape[0]) != self.resolution:
            frame = cv2.resize(frame, self.resolution)
        self.writer.write(frame)
        self.frame_count += 1

    def stop_recording(self):
        if not self.writer:
            return None
        self.writer.release()
        self.writer = None
        duration = (datetime.now() - self.start_time).total_seconds()
        return {
            'filename': self.filename,
            'frame_count': self.frame_count,
            'duration': duration,
            'fps': self.frame_count / duration if duration > 0 else 0,
        }
