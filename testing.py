import cv2
import numpy as np
import pandas as pd
from datetime import datetime
from keras.models import load_model

# 1. Load your trained emotion model
model = load_model("emotion_model.keras")
emotion_labels = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

# 2. Start webcam (0 = default laptop camera)
cap = cv2.VideoCapture(0)
logs = []

print("Webcam started... Keep your face inside the green box. Press 'q' to stop and save report.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Camera frame not received. Check if another app is using the webcam.")
        break

    h_img, w_img, _ = frame.shape

    # Define a centered face box (260x260) on the webcam feed
    box_size = 260
    x = max(0, (w_img - box_size) // 2)
    y = max(0, (h_img - box_size) // 2)
    w = min(box_size, w_img - x)
    h = min(box_size, h_img - y)

    # Crop the face region, convert to grayscale, and resize to 48x48
    face_crop = frame[y:y+h, x:x+w]
    gray_face = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
    roi = cv2.resize(gray_face, (48, 48))
    roi = np.expand_dims(roi, axis=0)
    roi = np.expand_dims(roi, axis=-1)

    # Predict emotion
    prediction = model.predict(roi, verbose=0)[0]
    label = emotion_labels[np.argmax(prediction)]
    confidence = round(np.max(prediction) * 100, 1)

    # Draw guide box and live emotion prediction
    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
    cv2.putText(frame, f"{label} ({confidence}%)", (x, y - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    # Log customer/student emotion
    logs.append({
        "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Emotion": label,
        "Confidence": confidence
    })

    cv2.imshow("Customer / Student Emotion Analyser", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# Save CSV report when stopped
if logs:
    df = pd.DataFrame(logs)
    df.to_csv("emotion_analytics_log.csv", index=False)
    print("Saved report: emotion_analytics_log.csv")
    print(df["Emotion"].value_counts())