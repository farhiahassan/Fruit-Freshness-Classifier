import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

# -------------------------------
# Parameters
img_size = (224, 224)
batch_size = 32
epochs = 10
data_path = "../data"  # 🔥 Replace with your dataset path

# -------------------------------
# Data generators
train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=20,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True
)

train_gen = train_datagen.flow_from_directory(
    data_path,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='binary',
    subset='training'
)

val_gen = train_datagen.flow_from_directory(
    data_path,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='binary',
    subset='validation',
    shuffle=False  # Important for proper label alignment
)

labels = list(val_gen.class_indices.keys())

# -------------------------------
# Model
model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
    layers.MaxPooling2D(2, 2),

    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D(2, 2),

    layers.Conv2D(128, (3, 3), activation='relu'),
    layers.MaxPooling2D(2, 2),

    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

model.summary()

# -------------------------------
# Train the model
history = model.fit(
    train_gen,
    epochs=epochs,
    validation_data=val_gen
)

# -------------------------------
# Plot training history
plt.figure(figsize=(14,6))

plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='Train')
plt.plot(history.history['val_accuracy'], label='Validation')
plt.title("Accuracy")
plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='Train')
plt.plot(history.history['val_loss'], label='Validation')
plt.title("Loss")
plt.legend()
plt.show()

# -------------------------------
# Evaluate on validation set
val_gen.reset()
predictions = model.predict(val_gen)
pred_classes = (predictions > 0.5).astype("int32").flatten()
true_classes = val_gen.classes

# -------------------------------
# Confusion matrix
cm = confusion_matrix(true_classes, pred_classes)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=labels, yticklabels=labels)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.show()

print("\nClassification Report:\n")
print(classification_report(true_classes, pred_classes, target_names=labels))

# -------------------------------
# Show sample predictions
plt.figure(figsize=(14,6))
for i in range(8):
    img_batch, label_batch = val_gen[i]
    img = img_batch[0]
    true_label = labels[int(label_batch[0])]
    pred_prob = model.predict(np.expand_dims(img, axis=0))
    pred_label = labels[int((pred_prob > 0.5)[0][0])]

    plt.subplot(2,4,i+1)
    plt.imshow(img)
    plt.title(f"True: {true_label}\nPred: {pred_label}")
    plt.axis('off')
plt.show()

# -------------------------------
# Show first 8 misclassified images
mis_idx = np.where(true_classes != pred_classes)[0]
print("Total misclassified images:", len(mis_idx))

plt.figure(figsize=(14,6))
for i, idx in enumerate(mis_idx[:8]):
    img_batch, _ = val_gen[idx]
    img = img_batch[0]

    plt.subplot(2,4,i+1)
    plt.imshow(img)
    plt.title(f"True: {labels[true_classes[idx]]}\nPred: {labels[pred_classes[idx]]}")
    plt.axis('off')
plt.show()
