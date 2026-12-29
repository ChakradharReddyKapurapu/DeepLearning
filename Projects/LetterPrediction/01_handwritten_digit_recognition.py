

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

print("TensorFlow Version:", tf.__version__)
print("GPU Available:", tf.config.list_physical_devices('GPU'))

import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from tensorflow import keras
from tensorflow.keras import layers

(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

print("Training Images:", x_train.shape)
print("Training Labels:", y_train.shape)

print("Testing Images:", x_test.shape)
print("Testing Labels:", y_test.shape)

plt.figure(figsize=(12, 6))

for i in range(15):
    plt.subplot(3, 5, i + 1)
    plt.imshow(x_train[i], cmap='gray')
    plt.title(f"Label: {y_train[i]}")
    plt.axis('off')

plt.tight_layout()
plt.show()

print("First image:")
print(x_train[0])
print("Actual digit:", y_train[0])
print("Minimum pixel:", x_train.min())
print("Maximum pixel:", x_train.max())

print("Minimum pixel value:", x_train.min())
print("Maximum pixel value:", x_train.max())

print("\nFirst image pixel values:")
print(x_train[0])

x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

print("Minimum pixel value:", x_train.min())
print("Maximum pixel value:", x_train.max())

print("Training shape:", x_train.shape)
print("Testing shape:", x_test.shape)

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.imshow(x_train[0] * 255, cmap="gray")
plt.title("Normalized Image")
plt.colorbar()

plt.subplot(1, 2, 2)
plt.imshow(x_train[0], cmap="gray")
plt.title("Normalized Image (0–1)")
plt.colorbar()

plt.show()

x_train.shape

flatten_layer = layers.Flatten()

sample_image = x_train[0:1]

flattened_image = flatten_layer(sample_image)

print("Original Shape:", sample_image.shape)
print("Flattened Shape:", flattened_image.shape)

layers.Dense(128, activation="relu")

layers.Dense(128, activation="relu"),
layers.Dense(64, activation="relu"),

layers.Dense(10, activation="softmax")

prediction = np.array([0.01, 0.02, 0.85, 0.12])
print(np.argmax(prediction))

model = keras.Sequential([

    layers.Input(shape=(28, 28)),

    layers.Flatten(),

    layers.Dense(128, activation="relu"),

    layers.Dense(64, activation="relu"),

    layers.Dense(10, activation="softmax")

])

model.summary()

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("Model compilation completed!")
model.summary()

history = model.fit(
    x_train,
    y_train,
    epochs=10,
    batch_size=32,
    validation_split=0.2
)

print(history.history.keys())

print("Training Accuracy:", history.history['accuracy'])
print("Validation Accuracy:", history.history['val_accuracy'])

test_loss, test_accuracy = model.evaluate(
    x_test,
    y_test
)

print("Test Loss:", test_loss)
print("Test Accuracy:", test_accuracy * 100, "%")

import numpy as np
import matplotlib.pyplot as plt
predictions = model.predict(x_test)
predicted_digit = np.argmax(predictions[0])
actual_digit = y_test[0]
print("Predicted Digit:", predicted_digit)
print("Actual Digit:", actual_digit)
plt.imshow(x_test[0], cmap="gray")
plt.title(f"Predicted: {predicted_digit} | Actual: {actual_digit}")
plt.axis("off")
plt.show()







