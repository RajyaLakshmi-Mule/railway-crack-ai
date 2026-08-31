import tensorflow as tf
import numpy as np

# Load model
model = tf.keras.models.load_model("railway_crack_model.keras")

print("Railway Track Crack Detection")
print("------------------------------")

length = float(input("Enter crack length: "))
width = float(input("Enter crack width: "))
depth = float(input("Enter crack depth: "))
vibration = float(input("Enter vibration level: "))
stress = float(input("Enter track stress: "))

data = np.array([[length, width, depth, vibration, stress]])

prediction = model.predict(data, verbose=0)[0][0]

print("\nPrediction value:", round(float(prediction), 2))

if prediction >= 0.5:
    print("Result: CRACK DETECTED")
    print("Warning: Track inspection required!")
else:
    print("Result: NO CRACK")
    print("Track condition appears normal.")