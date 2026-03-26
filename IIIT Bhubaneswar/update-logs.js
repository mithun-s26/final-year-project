const fs = require('fs');
const path = require('path');

function updateLogFile() {
  const logPath = path.join(__dirname, 'proctor_logs', 'afk_events.csv');
  const timestamp = new Date().toISOString();
  
  // Add a server start entry to the log
  const logEntry = `${timestamp},server_start,0,0,0,0,0,0,0,0,0,Server Started,0.0,0\n`;
  
  try {
    // Check if file exists, if not create with header
    if (!fs.existsSync(logPath)) {
      const header = 'timestamp,reason,face_violation_count,no_face,multi_human,unknown_present,gaze_left,gaze_right,gaze_up,gaze_total,phone_present,last_gaze_state,elapsed_gaze_sec,fps\n';
      fs.writeFileSync(logPath, header);
    }
    
    // Append the server start entry
    fs.appendFileSync(logPath, logEntry);
    console.log(`✓ Log updated: Server started at ${timestamp}`);
  } catch (error) {
    console.error('Error updating log file:', error.message);
  }
}

module.exports = { updateLogFile };