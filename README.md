# Plant Leaf Disease Detection Using Image Classification

An end-to-end deep learning project to classify plant diseases from leaf images using a Convolutional Neural Network (CNN).

## 🚀 Project Overview
This system uses **Transfer Learning** with the **MobileNetV2** architecture to identify various plant leaf diseases. It provides a user-friendly web interface built with **Streamlit** for real-time predictions.

## 🛠 Features
- **CNN-based Model**: Trained on the PlantVillage dataset.
- **Image Preprocessing**: Handles resize, normalization, and augmentation.
- **Premium Web UI**: Minimalist design with glassmorphism and custom backgrounds.
- **Detailed Results**: Shows plant name, disease name, health status, and confidence level.

## 📁 Project Structure
- `train.py`: Script to train the model on your dataset.
- `predict.py`: Core logic for loading the model and processing images.
- `app.py`: Streamlit web application.
- `requirements.txt`: Necessary Python libraries.
- `models/`: Directory where the trained model is saved.
- `background.png`: Custom background for the UI.

## 📋 How to Run
1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
2. **Train the Model**:
   ```bash
   python train.py
   ```
3. **Launch the Web App**:
   ```bash
   streamlit run app.py
   ```

## 🧠 System Architecture
1. **Input Layer**: RGB leaf image (224x224).
2. **Feature Extraction**: Pre-trained MobileNetV2 (ImageNet weights).
3. **Global Average Pooling**: Reduces spatial dimensions.
4. **Dense Layer**: 1024 neurons with ReLU activation.
5. **Dropout**: 20% to prevent overfitting.
6. **Output Layer**: Softmax activation for multiclass classification.

## 📝 Problem Statement
Traditional methods of detecting plant diseases require expert knowledge and are time-consuming. This AI-powered tool allows farmers and agricultural enthusiasts to detect diseases instantly, enabling faster intervention and crop protection.
