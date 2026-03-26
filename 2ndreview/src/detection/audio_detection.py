import logging
import threading
import time
from collections import deque

import numpy as np
import pyaudio

logger = logging.getLogger(__name__)

# How often to log the measured peak energy (for calibration / diagnostics)
_ENERGY_LOG_INTERVAL = 10.0  # seconds


class AudioMonitor:
    def __init__(self, config):
        self.config = config['detection']['audio_monitoring']
        self.sample_rate  = self.config['sample_rate']
        self.chunk_size   = 1024  # ~64 ms — larger window gives stabler energy readings
        self.energy_threshold = self.config['energy_threshold']
        self.peak_threshold = self.config.get('peak_threshold', 0.008)
        self.running      = False
        self.audio_buffer = deque(maxlen=15)

        self.alert_system      = None
        self.alert_logger      = None
        self.external_callback = None

        self._last_voice_time = 0.0
        self._voice_cooldown  = self.config.get('voice_cooldown_sec', 3.0)
        self._last_energy_log = 0.0   # for periodic diagnostic logging

        self.thread        = None
        self.whisper_model = None
        if self.config.get('whisper_enabled', False):
            import whisper
            self.whisper_model = whisper.load_model(self.config['whisper_model'])

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start(self):
        self.running = True
        self.thread  = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=2)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _run(self):
        p      = None
        stream = None
        try:
            p = pyaudio.PyAudio()

            # Log available input devices so the user can see what PyAudio found
            n_devices = p.get_device_count()
            logger.info('PyAudio found %d audio devices.', n_devices)
            default_input = p.get_default_input_device_info()
            logger.info('Default input device: %s (index %s)',
                        default_input.get('name'), default_input.get('index'))

            stream = p.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=self.sample_rate,
                input=True,
                frames_per_buffer=self.chunk_size,
            )
            logger.info('Audio stream opened — sample_rate=%d, chunk=%d, threshold=%.6f',
                        self.sample_rate, self.chunk_size, self.energy_threshold)

            while self.running:
                data  = stream.read(self.chunk_size, exception_on_overflow=False)
                audio = np.frombuffer(data, dtype=np.int16)
                self.audio_buffer.append(audio)
                self._maybe_log_energy(audio)

                if self._is_voice(audio):
                    self._handle_voice_detection()

        except Exception as e:
            # Surface the error so it's visible in the console / log file
            logger.error('Audio monitoring failed: %s', e, exc_info=True)
            if self.alert_logger:
                self.alert_logger.log_alert('AUDIO_ERROR', str(e))
        finally:
            if stream:
                try:
                    stream.stop_stream()
                    stream.close()
                except Exception:
                    pass
            if p:
                try:
                    p.terminate()
                except Exception:
                    pass

    def _is_voice(self, audio):
        """Return True when energy OR peak amplitude crosses configured limits."""
        audio_norm = audio / 32768.0
        energy     = np.mean(audio_norm ** 2)
        peak       = np.max(np.abs(audio_norm))
        return energy >= self.energy_threshold or peak >= self.peak_threshold

    def _maybe_log_energy(self, audio):
        """Periodically log the peak energy so the threshold can be calibrated."""
        now = time.time()
        if now - self._last_energy_log < _ENERGY_LOG_INTERVAL:
            return
        self._last_energy_log = now
        audio_norm = audio / 32768.0
        energy     = np.mean(audio_norm ** 2)
        peak       = np.max(np.abs(audio_norm))
        logger.info(
            'Audio level — energy=%.6f (threshold=%.6f)  peak_amplitude=%.4f (threshold=%.4f)',
            energy, self.energy_threshold, peak, self.peak_threshold,
        )

    def _handle_voice_detection(self):
        now = time.time()
        if now - self._last_voice_time < self._voice_cooldown:
            return
        self._last_voice_time = now

        logger.info('VOICE/NOISE detected — triggering violation.')

        if self.alert_system:
            self.alert_system.speak_alert('VOICE_DETECTED')
        if self.alert_logger:
            self.alert_logger.log_alert('VOICE_DETECTED', 'Voice/noise activity detected')
        if self.external_callback:
            self.external_callback('VOICE_DETECTED')
        if self.whisper_model:
            self._process_with_whisper()

    def _process_with_whisper(self):
        try:
            audio  = np.concatenate(list(self.audio_buffer))
            result = self.whisper_model.transcribe(
                audio.astype(np.float32) / 32768.0,
                fp16=False, language='en',
            )
            text = result['text'].strip().lower()
            if any(word in text for word in ('help', 'answer', 'whisper')):
                if self.alert_system:
                    self.alert_system.speak_alert('SPEECH_VIOLATION')
        except Exception as e:
            if self.alert_logger:
                self.alert_logger.log_alert('WHISPER_ERROR', str(e))
