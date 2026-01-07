import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

# 1. Configuration
DATASET_DIR = r"c:\Users\sandh\OneDrive\Desktop\project\project 3\dataset village plant\PlantVillageDataset\PlantVillage"
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 10  # Reduced for demonstration
LEARNING_RATE = 0.0001

def build_model(num_classes):
    # Base model with pre-trained weights from ImageNet
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    
    # Freeze the base model layers
    base_model.trainable = False
    
    # Add custom head
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(1024, activation='relu')(x)
    x = Dropout(0.2)(x)
    predictions = Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs=base_model.input, outputs=predictions)
    return model

def train():
    # 2. Data Preprocessing & Augmentation
    datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        validation_split=0.2
    )

    # Note: If there's only one class, flow_from_directory will still list it but training requires >1 for classification.
    # We assume the dataset follows the standard structure: PlantVillage/Class_Name/Images
    train_generator = datagen.flow_from_directory(
        DATASET_DIR,
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training'
    )

    validation_generator = datagen.flow_from_directory(
        DATASET_DIR,
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation'
    )

    num_classes = len(train_generator.class_indices)
    print(f"Detected {num_classes} classes: {list(train_generator.class_indices.keys())}")

    if num_classes < 2:
        print("Warning: Only one class detected. Classification requires at least two classes.")
        # For demo purposes, we'll continue but the model won't be useful for classification.
    
    # 3. Build Model
    model = build_model(num_classes)
    model.compile(optimizer=Adam(learning_rate=LEARNING_RATE), 
                  loss='categorical_crossentropy', 
                  metrics=['accuracy'])

    # 4. Training
    print("Starting training...")
    history = model.fit(
        train_generator,
        steps_per_epoch=train_generator.samples // BATCH_SIZE,
        validation_data=validation_generator,
        validation_steps=validation_generator.samples // BATCH_SIZE,
        epochs=EPOCHS
    )

    # 5. Save Model
    if not os.path.exists('models'):
        os.makedirs('models')
    
    model.save('models/plant_disease_model.h5')
    
    # Save classes list for the app
    with open('models/classes.txt', 'w') as f:
        for class_name in train_generator.class_indices.keys():
            f.write(class_name + '\n')
            
    print("Model and classes saved to models/ directory.")

if __name__ == "__main__":
    train()
