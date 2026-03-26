import logging
import queue
import threading
import time

import pyttsx3

logger = logging.getLogger(__name__)

_ALERT_MESSAGES = {
    'FACE_DISAPPEARED':  'Please look at the screen',
    'FACE_REAPPEARED':   'Thank you for looking at the screen',
    'MULTIPLE_FACES':    'We detected multiple people',
    'OBJECT_DETECTED':   'Unauthorized object detected',
    'GAZE_AWAY':         'Please focus on your screen',
    'MOUTH_MOVING':      'Please maintain silence during exam',
    'SPEECH_VIOLATION':  'Speaking during exam is not allowed',
    'VOICE_DETECTED':    'We detected voice. Please maintain silence during the exam',
}


class AlertSystem:
    def __init__(self, config):
        self.alert_cooldown = config['logging']['alert_cooldown']
        self.volume = config['logging']['alert_system'].get('alert_volume', 0.8)
        self.last_alert_time = {}
        self.alert_queue = queue.Queue()

        self._worker = threading.Thread(target=self._alert_worker, daemon=True)
        self._worker.start()

    def speak_alert(self, alert_type):
        """Queue a TTS alert if the per-type cooldown has elapsed."""
        if not self._can_alert(alert_type):
            return
        self.last_alert_time[alert_type] = time.time()
        message = _ALERT_MESSAGES.get(alert_type)
        if message:
            self.alert_queue.put(message)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _can_alert(self, alert_type):
        return time.time() - self.last_alert_time.get(alert_type, 0) >= self.alert_cooldown

    def _alert_worker(self):
        """Dedicated TTS worker — re-initializes pyttsx3 per message to avoid hangs."""
        # Give the audio subsystem a moment to stabilize after startup
        time.sleep(5)
        logger.debug('Alert worker started.')

        while True:
            try:
                message = self.alert_queue.get()
                logger.debug('Speaking alert: %s', message)

                engine = pyttsx3.init()
                voices = engine.getProperty('voices')
                if voices:
                    engine.setProperty('voice', voices[0].id)
                engine.setProperty('rate', 150)
                engine.setProperty('volume', self.volume)
                engine.say(message)
                engine.runAndWait()
                engine.stop()
                del engine

                self.alert_queue.task_done()
            except Exception as e:
                logger.error('Alert worker error: %s', e)

            time.sleep(0.1)
