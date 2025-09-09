import tensorflow as tf
import matplotlib.pyplot as plt
import os

# === 1. Load MNIST dataset ===
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# Reshape to (samples, height, width, channels)
x_train = x_train.reshape(-1, 28, 28, 1).astype("float32") / 255.0
x_test = x_test.reshape(-1, 28, 28, 1).astype("float32") / 255.0

# === 2. Build CNN model ===
model = tf.keras.Sequential([
    # Convolution + Pooling
    tf.keras.layers.Conv2D(32, (3,3), activation="relu", input_shape=(28,28,1)),
    tf.keras.layers.MaxPooling2D(pool_size=(2,2)),

    tf.keras.layers.Conv2D(64, (3,3), activation="relu"),
    tf.keras.layers.MaxPooling2D(pool_size=(2,2)),

    tf.keras.layers.Dropout(0.25),

    # Flatten + Dense
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(10, activation="softmax")  # output layer
])

# === 3. Compile model ===
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",  # because labels are integers
    metrics=["accuracy"]
)

# === 4. Train model ===
history = model.fit(
    x_train, y_train,
    batch_size=128,
    epochs=10,
    validation_split=0.2,
    verbose=1
)

# === 5. Evaluate on test set ===
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"\n Test accuracy: {test_acc:.4f}, Test loss: {test_loss:.4f}")

# === 6. Plot training history ===
plt.figure(figsize=(12,4))

# Accuracy plot
plt.subplot(1,2,1)
plt.plot(history.history["accuracy"], label="Train Acc")
plt.plot(history.history["val_accuracy"], label="Val Acc")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training vs Validation Accuracy")
plt.legend()

# Loss plot
plt.subplot(1,2,2)
plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Val Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training vs Validation Loss")
plt.legend()

plt.tight_layout()
plt.show()

# === 7. Save model ===
os.makedirs("../models", exist_ok=True)
model.save("../models/cnn_mnist.h5")
print(" Model saved at '../models/cnn_mnist.h5'")
