import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import os

# === 1. Load MNIST test set ===
(_, _), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
x_test = x_test.reshape(-1, 28, 28, 1).astype("float32") / 255.0

# === 2. Load trained model ===
model_path = "../models/cnn_mnist.h5"
if not os.path.exists(model_path):
    raise FileNotFoundError(" Model not found! Run cnn_model.py first.")

model = tf.keras.models.load_model(model_path)
print(" Model loaded successfully!")

# === 3. Evaluate on test set ===
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"\n Test Accuracy: {test_acc:.4f}, Test Loss: {test_loss:.4f}")

# === 4. Predictions ===
y_pred_probs = model.predict(x_test, verbose=0)   # probabilities
y_pred = np.argmax(y_pred_probs, axis=1)          # predicted labels

# === 5. Confusion Matrix ===
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=range(10), yticklabels=range(10))
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix - MNIST")
plt.show()

# === 6. Classification Report ===
print("\n Classification Report:\n")
print(classification_report(y_test, y_pred, digits=4))

# === 7. Show some predictions ===
def show_predictions(images, labels_true, labels_pred, n=12):
    plt.figure(figsize=(12,4))
    for i in range(n):
        plt.subplot(2, 6, i+1)
        plt.imshow(images[i].reshape(28,28), cmap="gray")
        plt.title(f"T:{labels_true[i]}\nP:{labels_pred[i]}")
        plt.axis("off")
    plt.tight_layout()
    plt.show()

show_predictions(x_test, y_test, y_pred)
