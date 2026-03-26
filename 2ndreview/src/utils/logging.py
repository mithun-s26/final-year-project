import os
from datetime import datetime


class AlertLogger:
    def __init__(self, config):
        self.log_path = config['logging']['log_path']
        self.cooldown = config['logging']['alert_cooldown']
        self.alerts = []
        self.last_alert_time = {}
        os.makedirs(self.log_path, exist_ok=True)

    def log_alert(self, alert_type, message):
        """Write an alert to the log file, subject to per-type cooldown."""
        current_time = datetime.now().timestamp()
        if current_time - self.last_alert_time.get(alert_type, 0) < self.cooldown:
            return None

        self.last_alert_time[alert_type] = current_time
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        log_entry = f'{timestamp} - {alert_type.upper()}: {message}'
        self.alerts.append(log_entry)

        log_file = os.path.join(self.log_path, 'alerts.log')
        with open(log_file, 'a') as f:
            f.write(log_entry + '\n')

        return log_entry
