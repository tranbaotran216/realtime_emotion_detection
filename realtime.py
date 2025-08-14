from tensorflow.keras.models import load_model
import cv2
import numpy as np

model = load_model('model_file.h5')
emotion_dict = {0: "Angry", 1: "Disgust", 2: "Fear", 3: "Happy",
                4: "Sad", 5: "Surprise", 6: "Neutral"}

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades+ "haarcascade_frontalface_default.xml")
#2/ open webcam and read frames
cap = cv2.VideoCapture(0)

while True:
    ok, frame = cap.read()
    if not ok: 
        break

    # processing frame to load into model
    # 3/
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    for (x,y,w, h) in faces:
        face_img = gray[y:y+h, x:x+w]
        face_img = cv2.resize(face_img, (48,48))
        face_img = face_img/255.0
        face_img = np.expand_dims(face_img, axis=-1)
        face_img = np.expand_dims(face_img, axis=0)

        prediction  = model.predict(face_img)
        emotion_label = emotion_dict[np.argmax(prediction)]

        #label to frame
        cv2.putText(frame, f"Emotion: {emotion_label}", (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255, 0),2)
        cv2.rectangle(frame, (x,y), (x+w, y+h), (0,255,0), 2)
        #/3

    cv2.imshow("emotion detection", frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
#/2