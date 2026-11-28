
from flask import Flask, render_template, jsonify, Response
import detection
import time

app = Flask(__name__)


# Dashboard
@app.route("/")
def home():
    return render_template("index.html")


# Start detection
@app.route("/start")
def start():
    detection.start_detection()
    return jsonify({"message": "Detection started"})


# Stop detection
@app.route("/stop")
def stop():
    detection.stop_detection()
    return jsonify({"message": "Detection stopped"})


# Current detection status
@app.route("/status")
def status():
    return jsonify(detection.get_status())


# Live camera streaming
@app.route("/video_feed")
def video_feed():

    def generate_frames():

        while True:

            frame = detection.get_frame()

            if frame is None:
                time.sleep(0.05)
                continue

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + frame +
                b"\r\n"
            )

            time.sleep(0.03)

    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)
