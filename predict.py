import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import os

class Predictor:
    def __init__(self, model_path='models/plant_disease_model.h5', classes_path='models/classes.txt'):
        self.model = tf.keras.models.load_model(model_path)
        with open(classes_path, 'r') as f:
            self.classes = [line.strip() for line in f.readlines()]

    def predict(self, img_path):
        img = image.load_img(img_path, target_size=(224, 224))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array /= 255.0

        predictions = self.model.predict(img_array)
        score = tf.nn.softmax(predictions[0])
        
        class_idx = np.argmax(predictions[0])
        confidence = predictions[0][class_idx] * 100
        result_class = self.classes[class_idx]
        
        # Parse class name (e.g., Apple___Black_rot -> Apple, Black rot, Diseased)
        parts = result_class.split('___')
        plant_name = parts[0].replace('_', ' ')
        disease_name = parts[1].replace('_', ' ') if len(parts) > 1 else "Unknown"
        
        status = "Healthy" if "healthy" in disease_name.lower() else "Diseased"
        
        return {
            "plant": plant_name,
            "disease": disease_name,
            "status": status,
            "confidence": f"{confidence:.2f}%"
        }

if __name__ == "__main__":
    # Test prediction if file exists
    if os.path.exists('models/plant_disease_model.h5'):
        predictor = Predictor()
        # You would call predictor.predict('path_to_image.jpg') here
        print("Predictor initialized.")
    else:
        print("Model not found. Please run train.py first.")
