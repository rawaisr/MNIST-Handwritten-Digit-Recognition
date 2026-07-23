# ==========================================================
# AI Handwritten Digit Recognition using CNN
# Machine Learning Internship Project
# Part 1 - Imports, Dataset & Preprocessing
# ==========================================================

import os
import time
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import json
from sklearn.metrics import confusion_matrix, classification_report

from tensorflow.keras.datasets import mnist
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split

# ----------------------------------------------------------
# Create Required Folders
# ----------------------------------------------------------

os.makedirs("model", exist_ok=True)
os.makedirs("static", exist_ok=True)

# ----------------------------------------------------------
# Start Timer
# ----------------------------------------------------------

start_time = time.time()

print("=" * 60)
print(" AI HANDWRITTEN DIGIT RECOGNITION ")
print("=" * 60)

# ----------------------------------------------------------
# Load Dataset
# ----------------------------------------------------------

print("\nLoading MNIST Dataset...\n")

(X_train, y_train), (X_test, y_test) = mnist.load_data()

print("Dataset Loaded Successfully!\n")

print(f"Training Images : {X_train.shape}")
print(f"Training Labels : {y_train.shape}")
print(f"Testing Images  : {X_test.shape}")
print(f"Testing Labels  : {y_test.shape}")

print("\nImage Size :", X_train[0].shape)

# ----------------------------------------------------------
# Display Sample Images
# ----------------------------------------------------------

plt.figure(figsize=(10,5))

for i in range(10):

    plt.subplot(2,5,i+1)

    plt.imshow(X_train[i], cmap="gray")

    plt.title(f"Digit {y_train[i]}")

    plt.axis("off")

plt.tight_layout()
plt.show()

# ----------------------------------------------------------
# Normalize Images
# ----------------------------------------------------------

print("\nNormalizing Images...\n")

X_train = X_train.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0

# ----------------------------------------------------------
# Reshape Images
# ----------------------------------------------------------

X_train = X_train.reshape(-1,28,28,1)
X_test = X_test.reshape(-1,28,28,1)

print("Training Shape :", X_train.shape)
print("Testing Shape  :", X_test.shape)

# ----------------------------------------------------------
# Split Training & Validation Data
# ----------------------------------------------------------

X_train, X_val, y_train, y_val = train_test_split(

    X_train,
    y_train,

    test_size=0.10,

    random_state=42,

    stratify=y_train

)

print("\nTraining Images  :", X_train.shape)
print("Validation Images:", X_val.shape)

# ----------------------------------------------------------
# Data Augmentation
# ----------------------------------------------------------

print("\nCreating Data Augmentation...\n")

datagen = ImageDataGenerator(

    rotation_range=8,

    zoom_range=0.08,

    width_shift_range=0.08,

    height_shift_range=0.08

)

datagen.fit(X_train)

print("Data Augmentation Ready!")

print("\nPart 1 Completed Successfully.\n")

# ==========================================================
# Part 2 - Build, Compile & Train CNN Model
# ==========================================================

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input,
    Conv2D,
    MaxPooling2D,
    BatchNormalization,
    Flatten,
    Dense,
    Dropout
)

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint
)

print("=" * 60)
print("Building CNN Model")
print("=" * 60)

# ----------------------------------------------------------
# Build CNN Model
# ----------------------------------------------------------

model = Sequential([

    Input(shape=(28,28,1)),

    # ---------------- Block 1 ----------------

    Conv2D(
        filters=32,
        kernel_size=(3,3),
        padding="same",
        activation="relu"
    ),

    BatchNormalization(),

    Conv2D(
        filters=32,
        kernel_size=(3,3),
        padding="same",
        activation="relu"
    ),

    MaxPooling2D(pool_size=(2,2)),

    Dropout(0.25),

    # ---------------- Block 2 ----------------

    Conv2D(
        filters=64,
        kernel_size=(3,3),
        padding="same",
        activation="relu"
    ),

    BatchNormalization(),

    Conv2D(
        filters=64,
        kernel_size=(3,3),
        padding="same",
        activation="relu"
    ),

    MaxPooling2D(pool_size=(2,2)),

    Dropout(0.30),

    # ---------------- Block 3 ----------------

    Conv2D(
        filters=128,
        kernel_size=(3,3),
        padding="same",
        activation="relu"
    ),

    BatchNormalization(),

    MaxPooling2D(pool_size=(2,2)),

    Dropout(0.35),

    # ---------------- Dense Layers ----------------

    Flatten(),

    Dense(
        256,
        activation="relu"
    ),

    Dropout(0.50),

    Dense(
        10,
        activation="softmax"
    )

])

print("\nModel Created Successfully!\n")

model.summary()

# ----------------------------------------------------------
# Compile Model
# ----------------------------------------------------------

print("\nCompiling Model...\n")

optimizer = tf.keras.optimizers.Adam(
    learning_rate=0.001
)

model.compile(

    optimizer=optimizer,

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]

)

print("Compilation Completed Successfully!")

# ----------------------------------------------------------
# Create Callbacks
# ----------------------------------------------------------

print("\nCreating Callbacks...\n")

early_stop = EarlyStopping(

    monitor="val_loss",

    patience=5,

    restore_best_weights=True,

    verbose=1

)

reduce_lr = ReduceLROnPlateau(

    monitor="val_loss",

    factor=0.5,

    patience=2,

    min_lr=1e-6,

    verbose=1

)

checkpoint = ModelCheckpoint(

    filepath="model/mnist_model.keras",

    monitor="val_accuracy",

    save_best_only=True,

    mode="max",

    verbose=1

)

print("Callbacks Ready!")

# ----------------------------------------------------------
# Train Model
# ----------------------------------------------------------

print("\nStarting Training...\n")

history = model.fit(

    datagen.flow(

        X_train,

        y_train,

        batch_size=64,

        shuffle=True

    ),

    validation_data=(

        X_val,

        y_val

    ),

    epochs=30,

    callbacks=[

        early_stop,

        reduce_lr,

        checkpoint

    ],

    verbose=1

)

print("\nTraining Completed Successfully!")

# ==========================================================
# Part 3 - Evaluation, Graphs, Metrics & Saving Results
# ==========================================================

print("\nEvaluating Model on Test Dataset...\n")

# ----------------------------------------------------------
# Evaluate Model
# ----------------------------------------------------------

test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=1
)

print("\n" + "=" * 60)
print("FINAL TEST RESULTS")
print("=" * 60)

print(f"Test Accuracy : {test_accuracy * 100:.2f}%")
print(f"Test Loss     : {test_loss:.4f}")

# ----------------------------------------------------------
# Training Time
# ----------------------------------------------------------

end_time = time.time()
training_time = end_time - start_time

print(f"\nTraining Time : {training_time:.2f} seconds")

# ----------------------------------------------------------
# Save Final Model
# ----------------------------------------------------------

model.save("model/mnist_model.keras")

print("\nModel Saved Successfully!")

# ----------------------------------------------------------
# Accuracy Graph
# ----------------------------------------------------------

plt.figure(figsize=(10,5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy",
    linewidth=2
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy",
    linewidth=2
)

plt.title("Training vs Validation Accuracy")

plt.xlabel("Epoch")

plt.ylabel("Accuracy")

plt.grid(True)

plt.legend()

plt.tight_layout()

plt.savefig("static/accuracy_graph.png")

plt.close()

# ----------------------------------------------------------
# Loss Graph
# ----------------------------------------------------------

plt.figure(figsize=(10,5))

plt.plot(
    history.history["loss"],
    label="Training Loss",
    linewidth=2
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss",
    linewidth=2
)

plt.title("Training vs Validation Loss")

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.grid(True)

plt.legend()

plt.tight_layout()

plt.savefig("static/loss_graph.png")

plt.close()

print("Graphs Saved Successfully!")

# ----------------------------------------------------------
# Predictions
# ----------------------------------------------------------

predictions = model.predict(
    X_test,
    verbose=0
)

predicted_labels = np.argmax(
    predictions,
    axis=1
)

# ----------------------------------------------------------
# Confusion Matrix
# ----------------------------------------------------------

cm = confusion_matrix(
    y_test,
    predicted_labels
)

plt.figure(figsize=(8,8))

plt.imshow(cm, cmap="Greens")

plt.title("Confusion Matrix")

plt.colorbar()

ticks = np.arange(10)

plt.xticks(ticks)

plt.yticks(ticks)

plt.xlabel("Predicted Label")

plt.ylabel("True Label")

plt.tight_layout()

plt.savefig("static/confusion_matrix.png")

plt.close()

print("Confusion Matrix Saved!")

# ----------------------------------------------------------
# Classification Report
# ----------------------------------------------------------

report = classification_report(
    y_test,
    predicted_labels
)

with open(
    "static/classification_report.txt",
    "w"
) as file:

    file.write(report)

print("Classification Report Saved!")

# ----------------------------------------------------------
# Save Metrics JSON
# ----------------------------------------------------------

metrics = {

    "accuracy": round(float(test_accuracy * 100), 2),

    "loss": round(float(test_loss), 4),

    "epochs_completed": len(history.history["accuracy"]),

    "training_images": int(X_train.shape[0]),

    "validation_images": int(X_val.shape[0]),

    "testing_images": int(X_test.shape[0]),

    "training_time_seconds": round(training_time, 2),

    "optimizer": "Adam",

    "batch_size": 64,

    "dataset": "MNIST",

    "model": "Improved CNN"

}

with open(
    "static/model_metrics.json",
    "w"
) as file:

    json.dump(
        metrics,
        file,
        indent=4
    )

print("Metrics Saved Successfully!")

# ----------------------------------------------------------
# Show Sample Predictions
# ----------------------------------------------------------

print("\nShowing Sample Predictions...\n")

plt.figure(figsize=(12,6))

for i in range(10):

    plt.subplot(2,5,i+1)

    plt.imshow(
        X_test[i].reshape(28,28),
        cmap="gray"
    )

    plt.title(
        f"P:{predicted_labels[i]}  A:{y_test[i]}",
        fontsize=10
    )

    plt.axis("off")

plt.tight_layout()

plt.savefig("static/sample_predictions.png")

plt.close()

print("Sample Predictions Saved!")

print("\n" + "=" * 60)
print("PROJECT COMPLETED SUCCESSFULLY")
print("=" * 60)

print(f"Final Accuracy : {test_accuracy*100:.2f}%")
print(f"Final Loss     : {test_loss:.4f}")
print(f"Training Time  : {training_time:.2f} sec")

print("\nGenerated Files:")

print("✔ model/mnist_model.keras")
print("✔ static/accuracy_graph.png")
print("✔ static/loss_graph.png")
print("✔ static/confusion_matrix.png")
print("✔ static/sample_predictions.png")
print("✔ static/classification_report.txt")
print("✔ static/model_metrics.json")