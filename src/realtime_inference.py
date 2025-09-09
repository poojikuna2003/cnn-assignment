import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load the trained model
model = load_model("../models/cnn_mnist.h5")

# Start webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # Define a region of interest (ROI) where user writes digit (center square)
    x, y, w, h = 200, 100, 200, 200
    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
    roi = gray[y:y+h, x:x+w]

    # Preprocess ROI to match MNIST input
    roi_resized = cv2.resize(roi, (28, 28))
    roi_resized = roi_resized / 255.0
    roi_resized = roi_resized.reshape(1, 28, 28, 1)

    # Predict digit
    pred = model.predict(roi_resized)
    digit = np.argmax(pred)

    # Show prediction on frame
    cv2.putText(frame, f"Prediction: {digit}", (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    # Display frame
    cv2.imshow("Digit Recognition", frame)

    # Exit when 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
