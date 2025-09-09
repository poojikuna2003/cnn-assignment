# step1_dataset_preprocess.py
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

def load_and_preprocess_mnist():
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    # x_train shape: (60000, 28, 28), dtype uint8

    # Normalize to [0,1]
    x_train = x_train.astype('float32') / 255.0
    x_test  = x_test.astype('float32')  / 255.0

    # Add channel dimension (needed for Conv2D in Keras): (N, 28, 28, 1)
    x_train = np.expand_dims(x_train, axis=-1)
    x_test  = np.expand_dims(x_test, axis=-1)

    return (x_train, y_train), (x_test, y_test)

def show_samples(x, y, n=12):
    plt.figure(figsize=(8,4))
    for i in range(n):
        ax = plt.subplot(2, n//2, i+1)
        plt.imshow(x[i].squeeze(), cmap='gray')
        plt.title(str(y[i]))
        plt.axis('off')
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    (x_train, y_train), (x_test, y_test) = load_and_preprocess_mnist()
    print("x_train shape:", x_train.shape)
    print("y_train shape:", y_train.shape)
    print("x_test shape:", x_test.shape)
    show_samples(x_train, y_train, n=12)