from flask import Flask, render_template, Response, jsonify
import cv2
import time
import os
from proctor_core import process_frame, status_data

app = Flask(__name__)
camera = cv2.VideoCapture(0)


def shutdown_server():
    camera.release()
    cv2.destroyAllWindows()
    os._exit(0)  # force stop


def generate_frames():
    while True:
        # Stop streaming if terminated
        if "TERMINATED" in status_data["status"]:
            break

        success, frame = camera.read()
        if not success:
            break

        start = time.time()
        frame = process_frame(frame)
        status_data["fps"] = int(1/(time.time()-start))

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/video')
def video():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/status')
def status():
    response = jsonify(status_data)
    response.headers.add('Access-Control-Allow-Origin', '*')
    return response


@app.route('/terminate_tab')
def terminate_tab():
    status_data["status"] = "TERMINATED - TAB SWITCH"
    return "OK"


@app.route('/terminate_fullscreen')
def terminate_fullscreen():
    status_data["status"] = "TERMINATED - FULLSCREEN EXIT"
    return "OK"


@app.route('/warning_blur')
def warning_blur():
    status_data["face_violations"] += 1
    return "OK"


if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000, debug=False)
