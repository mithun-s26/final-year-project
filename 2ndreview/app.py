import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, request, send_file
from flask_cors import CORS

# Configure root logger before anything else so all modules emit to the console.
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s  %(levelname)-8s  %(name)s — %(message)s',
    datefmt='%H:%M:%S',
)

from src.engine import ProctorEngine

logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

proctor = ProctorEngine()

# Absolute path to the reports output directory — used to validate view_report requests.
_REPORTS_DIR = os.path.realpath(os.path.join(os.path.dirname(__file__), 'reports'))


@app.route('/')
def index():
    return render_template('compiler.html')


@app.route('/compile', methods=['POST'])
def compile_code():
    data = request.json
    code = data.get('code', '')
    language = data.get('language', 'python')
    test_cases = data.get('test_cases', [])

    if language not in ('python', 'java'):
        return jsonify({'error': 'Unsupported language'}), 400

    try:
        if not test_cases:
            input_data = data.get('input', '')
            if language == 'python':
                return run_python(code, input_data)
            return run_java(code, input_data)

        results = []
        passed = 0
        for i, tc in enumerate(test_cases):
            result = run_python(code, tc['input']) if language == 'python' else run_java(code, tc['input'])
            result_data = result.get_json()
            output = result_data.get('output', '').strip()
            expected = tc['expected'].strip()
            is_passed = output == expected and result_data.get('status') == 'success'
            if is_passed:
                passed += 1
            results.append({
                'test_case': i + 1,
                'input': tc['input'],
                'expected': expected,
                'output': output,
                'passed': is_passed,
                'error': result_data.get('error', ''),
            })

        return jsonify({
            'test_results': results,
            'passed': passed,
            'total': len(test_cases),
            'status': 'success' if passed == len(test_cases) else 'partial',
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


def run_python(code, input_data):
    with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
        f.write(code)
        temp_file = f.name

    try:
        result = subprocess.run(
            [sys.executable, temp_file],
            input=input_data,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return jsonify({
            'output': result.stdout,
            'error': result.stderr,
            'status': 'success' if result.returncode == 0 else 'error',
        })
    finally:
        os.unlink(temp_file)


def run_java(code, input_data):
    class_name = 'Main'
    temp_dir = tempfile.mkdtemp()
    java_file = os.path.join(temp_dir, f'{class_name}.java')

    with open(java_file, 'w') as f:
        f.write(code)

    try:
        compile_result = subprocess.run(
            ['javac', java_file],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if compile_result.returncode != 0:
            return jsonify({
                'output': '',
                'error': compile_result.stderr,
                'status': 'compilation_error',
            })

        run_result = subprocess.run(
            ['java', '-cp', temp_dir, class_name],
            input=input_data,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return jsonify({
            'output': run_result.stdout,
            'error': run_result.stderr,
            'status': 'success' if run_result.returncode == 0 else 'error',
        })
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Proctoring routes
# ---------------------------------------------------------------------------

@app.route('/start_proctoring')
def start_proctoring():
    if not proctor.is_running:
        proctor.start()
    return jsonify({'status': 'started'})


@app.route('/stop_proctoring')
def stop_proctoring():
    report_path = proctor.stop()
    return jsonify({'status': 'stopped', 'report': report_path})


@app.route('/status')
def get_proctor_status():
    return jsonify(proctor.get_status())


@app.route('/api/view_report')
def view_report():
    path = request.args.get('path', '')
    if not path:
        return 'No path specified', 400

    # Resolve to an absolute path and verify it lives inside the reports directory
    # to prevent path traversal (e.g. ?path=../../etc/passwd).
    real_path = os.path.realpath(path)
    if not real_path.startswith(_REPORTS_DIR + os.sep) and real_path != _REPORTS_DIR:
        return 'Access denied', 403

    if not os.path.isfile(real_path):
        return 'Report not found', 404

    return send_file(real_path)


# ---------------------------------------------------------------------------
# Video feed
# ---------------------------------------------------------------------------

# Pre-generate a black placeholder frame shown while the camera warms up.
_placeholder_frame = np.zeros((480, 640, 3), dtype=np.uint8)
cv2.putText(_placeholder_frame, 'Waiting for Camera...', (150, 240),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
_, _placeholder_buf = cv2.imencode('.jpg', _placeholder_frame)
_PLACEHOLDER_BYTES = _placeholder_buf.tobytes()


def gen_frames():
    while True:
        try:
            frame = proctor.get_frame()
            if frame is None:
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n'
                       + _PLACEHOLDER_BYTES + b'\r\n')
                time.sleep(0.5)
                continue

            yield b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame + b'\r\n'
            time.sleep(1 / 30)
        except Exception as e:
            logger.error('Video feed error: %s', e)
            time.sleep(1)


@app.route('/video')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
