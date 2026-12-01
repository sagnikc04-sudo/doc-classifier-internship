from pathlib import Path
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
IMG_SIZE = (224, 224)
BATCH_SIZE = 4
SEED = 42
EPOCHS = 10

# 1. Load dataset with train/validation split
train_raw = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="training",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True,
)

val_raw = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False,
)

class_names = train_raw.class_names
num_classes = len(class_names)
print("Detected classes:", class_names)

# Mild augmentation on training set only (no horizontal flip on documents)
augmenter = tf.keras.Sequential(
    [
        layers.RandomRotation(0.03),
        layers.RandomZoom(0.05),
        layers.RandomBrightness(0.1),
    ]
)


def prep_for_baseline(ds, training=False):
    # Rescale pixels from [0, 255] to [0, 1]
    normalizer = layers.Rescaling(1.0 / 255.0)
    if training:
        ds = ds.map(
            lambda x, y: (augmenter(x, training=True), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
    return ds.map(
        lambda x, y: (normalizer(x), y), num_parallel_calls=tf.data.AUTOTUNE
    ).prefetch(tf.data.AUTOTUNE)


def prep_for_mobilenet(ds, training=False):
    if training:
        ds = ds.map(
            lambda x, y: (augmenter(x, training=True), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
    # MobileNetV2 expects inputs scaled to [-1, 1] via preprocess_input
    return ds.map(
        lambda x, y: (preprocess_input(x), y),
        num_parallel_calls=tf.data.AUTOTUNE,
    ).prefetch(tf.data.AUTOTUNE)


def evaluate_model(model, val_ds, label):
    y_true = []
    y_pred = []
    for images, labels in val_ds:
        probs = model.predict(images, verbose=0)
        y_true.extend(labels.numpy())
        y_pred.extend(np.argmax(probs, axis=1))

    all_labels = list(range(num_classes))
    print(f"\n--- {label} Evaluation ---")
    print("Confusion Matrix (rows=true, cols=pred):")
    print(confusion_matrix(y_true, y_pred, labels=all_labels))
    print(
        classification_report(
            y_true,
            y_pred,
            labels=all_labels,
            target_names=class_names,
            zero_division=0,
        )
    )


# 2. Baseline model: simple small CNN from scratch
baseline_model = models.Sequential(
    [
        layers.Input(shape=(224, 224, 3)),
        layers.Conv2D(16, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(32, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dropout(0.3),
        layers.Dense(64, activation="relu"),
        layers.Dense(num_classes, activation="softmax"),
    ]
)

baseline_model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

print("\nTraining Baseline CNN...")
baseline_model.fit(
    prep_for_baseline(train_raw, training=True),
    validation_data=prep_for_baseline(val_raw, training=False),
    epochs=EPOCHS,
    verbose=1,
)
evaluate_model(baseline_model, prep_for_baseline(val_raw, training=False), "Baseline CNN")

# 3. Transfer Learning model: MobileNetV2 with frozen base
base_model = MobileNetV2(
    input_shape=(224, 224, 3), include_top=False, weights="imagenet"
)
base_model.trainable = False  # Freeze pre-trained feature extractor first

mobilenet_model = models.Sequential(
    [
        layers.Input(shape=(224, 224, 3)),
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.2),
        layers.Dense(num_classes, activation="softmax"),
    ]
)

mobilenet_model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

print("\nTraining MobileNetV2 (frozen base)...")
mobilenet_model.fit(
    prep_for_mobilenet(train_raw, training=True),
    validation_data=prep_for_mobilenet(val_raw, training=False),
    epochs=EPOCHS,
    verbose=1,
)
evaluate_model(
    mobilenet_model, prep_for_mobilenet(val_raw, training=False), "MobileNetV2"
)

# 4. Save trained MobileNetV2 model
output_path = BASE_DIR / "classifier.keras"
mobilenet_model.save(output_path)
print(f"\nSaved MobileNetV2 model to: {output_path}")