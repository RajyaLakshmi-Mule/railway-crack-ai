import numpy as np
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense

# Training data
# [crack_length, crack_width, crack_depth, vibration, stress]
X = np.array([
    [0, 0, 0, 2, 20],
    [0, 0, 0, 3, 25],
    [1, 0.1, 0.2, 4, 30],
    [2, 0.2, 0.3, 5, 35],
    [3, 0.3, 0.5, 6, 40],
    [4, 0.4, 0.7, 7, 45],
    [5, 0.5, 1.0, 8, 50],
    [6, 0.6, 1.2, 9, 55]
], dtype=float)

# 0 = No Crack, 1 = Crack
y = np.array([0, 0, 0, 0, 1, 1, 1, 1])

# Create neural network
model = Sequential([
    Dense(16, activation="relu", input_shape=(5,)),
    Dense(8, activation="relu"),
    Dense(1, activation="sigmoid")
])

# Compile
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# Train
model.fit(X, y, epochs=100, verbose=0)

# Save model
model.save("railway_crack_model.keras")

print("Training completed!")
print("Model saved successfully.")