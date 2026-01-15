import tensorflow as tf
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

# -------------------------
# Config
# -------------------------
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
DATA_DIR = "data/chest_xray"
MODEL_PATH = "model/pneumonia_mobilenetv2.h5"

# -------------------------
# Load model
# -------------------------
model = tf.keras.models.load_model(MODEL_PATH)

# -------------------------
# Test data generator
# -------------------------
test_gen = ImageDataGenerator(rescale=1./255)

test_data = test_gen.flow_from_directory(
    os.path.join(DATA_DIR, "test"),
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=False
)

# -------------------------
# Predictions
# -------------------------
y_true = test_data.classes
y_pred_prob = model.predict(test_data)
y_pred = (y_pred_prob > 0.5).astype(int).ravel()

# -------------------------
# Results
# -------------------------
print("Confusion Matrix:")
print(confusion_matrix(y_true, y_pred))

print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=["NORMAL", "PNEUMONIA"]))
