from flask import Flask, render_template, Response
import cv2
import utils
import joblib
import numpy as np

app = Flask(__name__)  # FIXED


model = joblib.load('model.joblib')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/practice')
def practice():
    return render_template('practice.html')

@app.route('/quiz')
def quiz():
    return render_template('quiz.html')

@app.route('/live')
def live():
    return render_template('live.html')

def generate_frames():
    cap = cv2.VideoCapture(0)
    while True:
        success, frame = cap.read()
        if not success:
            break
        prediction = utils.predict_from_frame(frame)
        print("Prediction:",prediction)
        cv2.putText(frame, prediction, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
    cap.release()


@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':  # FIXED
    app.run(debug=True,port=8000)