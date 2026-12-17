import tensorflow as tf
from keras import layers, models

# Updated exact paths
train_dir = r"C:\Users\shrad\OneDrive\Documents\ExpressionRecognition\train"
test_dir = r"C:\Users\shrad\OneDrive\Documents\ExpressionRecognition\test"

# Load and resize images
train_ds = tf.keras.utils.image_dataset_from_directory(
    train_dir,
    image_size=(48, 48),
    color_mode="grayscale",
    batch_size=64
)

test_ds = tf.keras.utils.image_dataset_from_directory(
    test_dir,
    image_size=(48, 48),
    color_mode="grayscale",
    batch_size=64
)

class_names = train_ds.class_names
print("Detected emotions:", class_names)

# Build CNN model
model = models.Sequential([
    layers.Rescaling(1./255, input_shape=(48, 48, 1)),
    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(len(class_names), activation="softmax")
])

# Compile and train
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.fit(train_ds, validation_data=test_ds, epochs=10)

# Save trained model inside C:\Users\shrad\OneDrive\Documents\pytorhc
model.save("emotion_model.keras")
print("Done! Model saved as emotion_model.keras")