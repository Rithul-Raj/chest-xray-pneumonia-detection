# Chest X-ray Pneumonia Detection (Machine Learning)

## Overview
This project is a machine learning application that analyzes chest X-ray images to identify whether pneumonia is **likely present or not**.  
The system is built for **educational and research purposes only** and is **not a medical diagnostic tool**.

---

## Problem Statement
Pneumonia is a serious lung infection that can sometimes be identified from chest X-ray images.  
The goal of this project is to explore how **deep learning and transfer learning** can be used to analyze chest X-rays and classify them as:
- Normal
- Pneumonia

---

## Dataset
- **Name:** Chest X-Ray Images (Pneumonia)
- **Source:** Kaggle
- **Classes:** Normal, Pneumonia
- **Images:** ~5,800 chest X-ray images

Dataset structure:
data/chest_xray/
├── train/
│ ├── NORMAL/
│ └── PNEUMONIA/
├── test/
│ ├── NORMAL/
│ └── PNEUMONIA/


---

## Model Architecture
- **Base Model:** MobileNetV2 (pretrained on ImageNet)
- **Approach:** Transfer Learning
- **Classifier Head:**
  - Global Average Pooling
  - Dense (ReLU)
  - Dropout
  - Sigmoid output layer

---

## Training Details
- Image size: 224 × 224
- Batch size: 16
- Optimizer: Adam
- Loss function: Binary Crossentropy
- Epochs: 10
- Hardware: CPU only

---

## Evaluation Results (Test Set)

Confusion Matrix:
[[181 53]
[ 15 375]]


Key Metrics:
- **Accuracy:** ~89%
- **Pneumonia Recall:** ~96%
- **Normal Precision:** ~92%

---

## Web Application
A simple **Streamlit web app** is included to demonstrate the model:
- Upload a chest X-ray image
- Get prediction (Normal / Pneumonia)
- View confidence score

---

## Disclaimer
⚠️ This project is created **for educational purposes only**.  
It must **not** be used for real medical diagnosis or clinical decision-making.

---

## Technologies Used
- Python
- TensorFlow / Keras
- MobileNetV2
- NumPy
- Scikit-learn
- Streamlit

---

## Deployment Note

- The core ML model and inference pipeline are identical across deployments.
- Streamlit was used for local development and initial UI.
- Gradio was used for Hugging Face Spaces deployment due to better runtime stability on HF CPU environments.

---


