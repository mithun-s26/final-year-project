import json
import os
import threading
from datetime import datetime


class ViolationLogger:
    def __init__(self, config):
        self.log_file = os.path.join(config['global']['output_path'], 'violations.json')
        self.violations = []
        self._lock = threading.Lock()

    def log_violation(self, violation_type, timestamp=None, metadata=None):
        """Thread-safe violation logger."""
        entry = {
            'type': violation_type,
            'timestamp': timestamp or datetime.now().isoformat(),
            'metadata': metadata or {},
        }
        with self._lock:
            self.violations.append(entry)
            self._save_to_file()

    def get_violations(self):
        with self._lock:
            return list(self.violations)

    def _save_to_file(self):
        os.makedirs(os.path.dirname(self.log_file), exist_ok=True)
        with open(self.log_file, 'w') as f:
            json.dump(self.violations, f, indent=2)
