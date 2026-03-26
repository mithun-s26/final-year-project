const express = require('express');
const multer = require('multer');
const axios = require('axios');
const FormData = require('form-data');
const path = require('path');
const fs = require('fs');
const csv = require('csv-parser');
const { updateLogFile } = require('./update-logs');

const app = express();
const PORT = process.env.PORT || 3001;
const PYTHON_API = process.env.PYTHON_API || 'http://localhost:5000';

// Update log on server start
updateLogFile();

app.use(express.json());

// Serve static files from React build
app.use(express.static(path.join(__dirname, 'client/build')));

app.use((req, res, next) => {
  res.header('Access-Control-Allow-Origin', '*');
  res.header('Access-Control-Allow-Headers', 'Content-Type');
  res.header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS');
  next();
});

const upload = multer({ storage: multer.memoryStorage() });

// API Routes
app.post('/api/start', async (req, res) => {
  try {
    const response = await axios.post(`${PYTHON_API}/start`, req.body);
    res.json(response.data);
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

app.post('/api/stop', async (req, res) => {
  try {
    const response = await axios.post(`${PYTHON_API}/stop`, req.body);
    res.json(response.data);
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

app.get('/api/status', async (req, res) => {
  try {
    const response = await axios.get(`${PYTHON_API}/status`, { params: req.query });
    res.json(response.data);
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

app.post('/api/frame', upload.single('frame'), async (req, res) => {
  try {
    const formData = new FormData();
    formData.append('session_id', req.body.session_id);
    formData.append('frame', req.file.buffer, 'frame.jpg');
    
    const response = await axios.post(`${PYTHON_API}/frame`, formData, {
      headers: formData.getHeaders()
    });
    res.json(response.data);
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

// Get logs endpoint
app.get('/api/logs', (req, res) => {
  const logFile = path.join(__dirname, 'proctor_logs', 'afk_events.csv');
  
  if (!fs.existsSync(logFile)) {
    return res.json([]);
  }
  
  const logs = [];
  fs.createReadStream(logFile)
    .pipe(csv())
    .on('data', (row) => {
      logs.push({
        timestamp: row.timestamp,
        reason: row.reason,
        face_violation_count: parseInt(row.face_violation_count) || 0,
        gaze_total: parseInt(row.gaze_total) || 0,
        phone_present: parseInt(row.phone_present) || 0,
        fps: parseInt(row.fps) || 0
      });
    })
    .on('end', () => {
      res.json(logs.reverse()); // Most recent first
    })
    .on('error', (error) => {
      res.status(500).json({ error: error.message });
    });
});

// Serve React app for all non-API routes
app.get('*', (req, res) => {
  res.sendFile(path.join(__dirname, 'client/build', 'index.html'));
});

app.listen(PORT, () => {
  console.log(`Combined server running on http://localhost:${PORT}`);
  console.log(`API endpoints available at http://localhost:${PORT}/api/*`);
  console.log(`Make sure Python server is running on ${PYTHON_API}`);
});