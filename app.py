


from flask import Flask, render_template, request, jsonify
from tensorflow.keras.models import load_model
import numpy as np
import cv2
import base64

app = Flask(__name__)
model = load_model('emotion_recognition_model.keras')
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/detect_emotion', methods=['POST'])
def detect_emotion():
    data = request.get_json()
    img_data = data['image'].split(',')[1]
    img_array = np.frombuffer(base64.b64decode(img_data), dtype=np.uint8)
    frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

    if len(faces) == 0:
        return jsonify({'emotion': 'No face detected', 'movies': []})

    (x, y, w, h) = faces[0]
    roi = frame[y:y+h, x:x+w]
    roi = cv2.resize(roi, (224, 224))
    roi = roi.astype("float") / 255.0
    roi = np.expand_dims(roi, axis=0)  # shape now: (1, 224, 224, 3)

    prediction = model.predict(roi)
    max_index = int(np.argmax(prediction))
    emotion = emotion_labels[max_index]

    movie_suggestions = {
        'Happy': ['Zindagi Na Milegi Dobara', '3 Idiots', 'Barfi!'],
        'Sad': ['Tamasha', 'Kal Ho Naa Ho', 'Taare Zameen Par'],
        'Angry': ['Gangs of Wasseypur', 'Singham', 'Rang De Basanti'],
        'Fear': ['Bhoot', 'Stree', 'Pari'],
        'Surprise': ['Kahaani', 'Drishyam', 'Special 26'],
        'Neutral': ['Swades', 'October', 'Lunchbox'],
        'Disgust': ['Article 15', 'Padman', 'Pink']
    }

    return jsonify({
        'emotion': emotion,
        'movies': movie_suggestions.get(emotion, [])
    })

if __name__ == '__main__':
    # app.run(debug=True)
    if __name__ == "__main__":
     app.run(host="0.0.0.0", port=5000)

