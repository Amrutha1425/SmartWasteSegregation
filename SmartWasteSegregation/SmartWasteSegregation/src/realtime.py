import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

def run_realtime(model_path, labels):
    model = load_model(model_path)
    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        img = cv2.resize(frame, (224,224))
        img = img_to_array(img)/255.0
        img = np.expand_dims(img, axis=0)
        preds = model.predict(img)
        label = labels[np.argmax(preds)]

        cv2.putText(frame, f"Prediction: {label}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
        cv2.imshow("Smart Waste Segregation", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
