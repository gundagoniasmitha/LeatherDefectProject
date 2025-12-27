import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import GlobalAveragePooling2D, Dropout, Dense
from tensorflow.keras.utils import plot_model
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import os
from shutil import copy2

# Set paths
dataset_directory = "dataset"
save_directory = "correctly_classified"
IMG_SIZE = (224, 224)  # Input size for MobileNetV2

# Load Dataset and Print Class Names
train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    dataset_directory,
    labels="inferred",
    label_mode="categorical",
    image_size=IMG_SIZE,
    batch_size=32,
    shuffle=True,
    seed=24
)

class_names = train_ds.class_names  # Get class labels
print(f"Class Labels: {class_names}")

# Visualize some training images
plt.figure(figsize=(10, 10))
for images, labels in train_ds.take(1):
    for i in range(9):
        ax = plt.subplot(3, 3, i + 1)
        plt.imshow(images[i].numpy().astype("uint8"))
        plt.title(class_names[np.argmax(labels[i])])
        plt.axis("off")
plt.show()

# Data Augmentation
datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    vertical_flip=True,
    rotation_range=30,
    validation_split=0.3
)

# Data Generators
train_it = datagen.flow_from_directory(
    dataset_directory,
    target_size=IMG_SIZE,
    batch_size=32,
    subset='training',
    class_mode='categorical',
    seed=24
)

val_it = datagen.flow_from_directory(
    dataset_directory,
    target_size=IMG_SIZE,
    batch_size=32,
    subset='validation',
    class_mode='categorical',
    seed=24
)

# Load MobileNetV2 Pretrained Model
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=IMG_SIZE + (3,))

# Freeze Base Layers
for layer in base_model.layers:
    layer.trainable = False

# Add Custom Layers
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.5)(x)
x = Dense(256, activation='relu')(x)
predictions = Dense(len(class_names), activation='softmax')(x)

# Create Model
model = Model(inputs=base_model.input, outputs=predictions)
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

# Train the Model
history = model.fit(train_it, epochs=20, validation_data=val_it)

# Evaluate the Model
val_loss, val_accuracy = model.evaluate(val_it)
print(f"Validation Loss: {val_loss:.4f}, Validation Accuracy: {val_accuracy:.4f}")

# Save the Model
model.save("leather_defect_model.h5")

# Plot Training History
def plot_metrics(history):
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Loss')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Accuracy')
    plt.legend()

    plt.show()

plot_metrics(history)

# Reload Model for Predictions
model = load_model("leather_defect_model.h5")

# Predict and Save Correctly Classified Images
os.makedirs(save_directory, exist_ok=True)

def predict_and_save_correct_images():
    total_images = correct_images = 0

    for class_name in class_names:
        class_path = os.path.join(dataset_directory, class_name)
        dest_path = os.path.join(save_directory, class_name)
        os.makedirs(dest_path, exist_ok=True)

        for img_name in os.listdir(class_path):
            img_path = os.path.join(class_path, img_name)
            try:
                img = load_img(img_path, target_size=IMG_SIZE)
                img_array = np.expand_dims(img_to_array(img) / 255.0, axis=0)

                prediction = model.predict(img_array, verbose=0)
                predicted_class = np.argmax(prediction)

                if class_names[predicted_class] == class_name:
                    correct_images += 1
                    copy2(img_path, dest_path)

                total_images += 1

            except Exception as e:
                print(f"Error processing {img_path}: {e}")

    print(f"Total Images: {total_images}, Correctly Classified: {correct_images}")

predict_and_save_correct_images()

# Evaluate Performance Metrics
test_data = datagen.flow_from_directory(
    dataset_directory,
    target_size=IMG_SIZE,
    batch_size=32,
    subset='validation',
    class_mode='categorical'
)

true_labels = test_data.classes
predicted_labels = np.argmax(model.predict(test_data), axis=1)

mse = mean_squared_error(true_labels, predicted_labels)
r2 = r2_score(true_labels, predicted_labels)
mae = mean_absolute_error(true_labels, predicted_labels)

print("MSE:",mse,"R2:",r2,"MAE:",mae)

# Visualize Predictions
test_images, test_labels = next(test_data)
predicted_labels = np.argmax(model.predict(test_images), axis=1)

fig, axes = plt.subplots(1, 5, figsize=(20, 5))
for i, ax in enumerate(axes):
    ax.imshow(test_images[i].astype("uint8"))
    ax.set_title(f"Pred: {class_names[predicted_labels[i]]}\nTrue: {class_names[np.argmax(test_labels[i])]}")
    ax.axis('off')

plt.show()
