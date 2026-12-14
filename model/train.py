import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
IMG_SIZE = (224, 224)
BATCH_SIZE = 8
SEED = 42
EPOCHS = 12
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}


def load_stratified_datasets():
  class_dirs = sorted(
      [p for p in DATA_DIR.iterdir() if p.is_dir()],
      key=lambda p: p.name.lower(),
  )
  class_names = [p.name for p in class_dirs]

  file_paths = []
  labels = []
  for idx, class_dir in enumerate(class_dirs):
    for f in sorted(class_dir.iterdir()):
      if f.is_file() and f.suffix.lower() in VALID_EXTS:
        file_paths.append(str(f))
        labels.append(idx)

  if not file_paths:
    raise RuntimeError(f"No valid image files found under {DATA_DIR}")

  train_paths, val_paths, train_labels, val_labels = train_test_split(
      file_paths,
      labels,
      test_size=0.2,
      stratify=labels,
      random_state=SEED,
  )

  def _decode_image(path, label):
    img_bytes = tf.io.read_file(path)
    img = tf.io.decode_image(img_bytes, channels=3, expand_animations=False)
    img = tf.image.resize(img, IMG_SIZE)
    img = tf.cast(img, tf.float32)
    return img, label

  train_ds = (
      tf.data.Dataset.from_tensor_slices((train_paths, train_labels))
      .shuffle(
          buffer_size=len(train_paths), seed=SEED, reshuffle_each_iteration=True
      )
      .map(_decode_image, num_parallel_calls=tf.data.AUTOTUNE)
      .batch(BATCH_SIZE)
  )

  val_ds = (
      tf.data.Dataset.from_tensor_slices((val_paths, val_labels))
      .map(_decode_image, num_parallel_calls=tf.data.AUTOTUNE)
      .batch(BATCH_SIZE)
  )

  return train_ds, val_ds, class_names


train_raw, val_raw, class_names = load_stratified_datasets()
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
  normalizer = layers.Rescaling(1.0 / 255.0)
  if training:
    ds = ds.map(
        lambda x, y: (augmenter(x, training=True), y),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
  ds = ds.map(
      lambda x, y: (normalizer(x), y),
      num_parallel_calls=tf.data.AUTOTUNE,
  )
  if not training:
    ds = ds.cache()
  return ds.prefetch(tf.data.AUTOTUNE)


def prep_for_mobilenet(ds, training=False):
  if training:
    ds = ds.map(
        lambda x, y: (augmenter(x, training=True), y),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
  ds = ds.map(
      lambda x, y: (preprocess_input(x), y),
      num_parallel_calls=tf.data.AUTOTUNE,
  )
  if not training:
    ds = ds.cache()
  return ds.prefetch(tf.data.AUTOTUNE)


def evaluate_model(model, val_ds, label):
  y_true = []
  y_pred = []
  for images, labels in val_ds:
    probs = model.predict(images, verbose=0)
    y_true.extend(labels.numpy())
    y_pred.extend(np.argmax(probs, axis=1))

  y_true = np.array(y_true)
  y_pred = np.array(y_pred)
  all_labels = list(range(num_classes))
  counts = np.bincount(y_true, minlength=num_classes)
  cm = confusion_matrix(y_true, y_pred, labels=all_labels)
  acc = float(accuracy_score(y_true, y_pred))
  report_dict = classification_report(
      y_true,
      y_pred,
      labels=all_labels,
      target_names=class_names,
      output_dict=True,
      zero_division=0,
  )

  print("\nValidation class counts:", counts)
  print(f"\n--- {label} Evaluation ---")
  print("Confusion Matrix (rows=true, cols=pred):")
  print(cm)
  print(
      classification_report(
          y_true,
          y_pred,
          labels=all_labels,
          target_names=class_names,
          digits=2,
          zero_division=0,
      )
  )

  return {
      "accuracy": acc,
      "validation_class_counts": counts.tolist(),
      "confusion_matrix": cm.tolist(),
      "classification_report": report_dict,
  }


def save_artifacts(
    history_baseline,
    history_mobilenet,
    eval_baseline,
    eval_mobilenet,
):
  ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

  history_data = {
      "baseline_cnn": {
          k: [float(val) for val in vals]
          for k, vals in history_baseline.history.items()
      },
      "mobilenet_v2": {
          k: [float(val) for val in vals]
          for k, vals in history_mobilenet.history.items()
      },
  }
  with (ARTIFACTS_DIR / "training_history.json").open(
      "w", encoding="utf-8"
  ) as f:
    json.dump(history_data, f, indent=2)

  metrics_data = {
      "classes": class_names,
      "baseline_cnn": eval_baseline,
      "mobilenet_v2": eval_mobilenet,
  }
  with (ARTIFACTS_DIR / "metrics.json").open("w", encoding="utf-8") as f:
    json.dump(metrics_data, f, indent=2)

  # Training accuracy and loss curves
  fig, axes = plt.subplots(2, 2, figsize=(12, 8))

  b_acc = history_baseline.history.get("accuracy", [])
  b_val_acc = history_baseline.history.get("val_accuracy", [])
  b_loss = history_baseline.history.get("loss", [])
  b_val_loss = history_baseline.history.get("val_loss", [])
  b_epochs = range(1, len(b_acc) + 1)

  axes[0, 0].plot(b_epochs, b_acc, label="Train Acc")
  axes[0, 0].plot(b_epochs, b_val_acc, label="Val Acc")
  axes[0, 0].set_title("Baseline CNN - Accuracy")
  axes[0, 0].set_xlabel("Epoch")
  axes[0, 0].set_ylabel("Accuracy")
  axes[0, 0].legend()
  axes[0, 0].grid(True, alpha=0.3)

  axes[0, 1].plot(b_epochs, b_loss, label="Train Loss")
  axes[0, 1].plot(b_epochs, b_val_loss, label="Val Loss")
  axes[0, 1].set_title("Baseline CNN - Loss")
  axes[0, 1].set_xlabel("Epoch")
  axes[0, 1].set_ylabel("Loss")
  axes[0, 1].legend()
  axes[0, 1].grid(True, alpha=0.3)

  m_acc = history_mobilenet.history.get("accuracy", [])
  m_val_acc = history_mobilenet.history.get("val_accuracy", [])
  m_loss = history_mobilenet.history.get("loss", [])
  m_val_loss = history_mobilenet.history.get("val_loss", [])
  m_epochs = range(1, len(m_acc) + 1)

  axes[1, 0].plot(m_epochs, m_acc, label="Train Acc")
  axes[1, 0].plot(m_epochs, m_val_acc, label="Val Acc")
  axes[1, 0].set_title("MobileNetV2 - Accuracy")
  axes[1, 0].set_xlabel("Epoch")
  axes[1, 0].set_ylabel("Accuracy")
  axes[1, 0].legend()
  axes[1, 0].grid(True, alpha=0.3)

  axes[1, 1].plot(m_epochs, m_loss, label="Train Loss")
  axes[1, 1].plot(m_epochs, m_val_loss, label="Val Loss")
  axes[1, 1].set_title("MobileNetV2 - Loss")
  axes[1, 1].set_xlabel("Epoch")
  axes[1, 1].set_ylabel("Loss")
  axes[1, 1].legend()
  axes[1, 1].grid(True, alpha=0.3)

  plt.tight_layout()
  plt.savefig(ARTIFACTS_DIR / "training_curves.png", dpi=180)
  plt.close(fig)

  # Side-by-side confusion matrices
  fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
  panels = [
      (
          "Baseline CNN",
          np.array(eval_baseline["confusion_matrix"]),
          eval_baseline["accuracy"],
      ),
      (
          "MobileNetV2",
          np.array(eval_mobilenet["confusion_matrix"]),
          eval_mobilenet["accuracy"],
      ),
  ]

  for ax, (title, cm, acc) in zip(axes, panels):
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title(f"{title} (Val Acc: {acc:.2%})")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)

    thresh = cm.max() / 2.0 if cm.size > 0 else 0
    for r in range(cm.shape[0]):
      for c in range(cm.shape[1]):
        ax.text(
            c,
            r,
            str(cm[r, c]),
            ha="center",
            va="center",
            color="white" if cm[r, c] > thresh else "black",
        )

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

  plt.tight_layout()
  plt.savefig(ARTIFACTS_DIR / "confusion_matrices.png", dpi=180)
  plt.close(fig)

  print(f"\nSaved training artifacts to: {ARTIFACTS_DIR}")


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
history_baseline = baseline_model.fit(
    prep_for_baseline(train_raw, training=True),
    validation_data=prep_for_baseline(val_raw, training=False),
    epochs=EPOCHS,
    verbose=1,
)
eval_baseline = evaluate_model(
    baseline_model, prep_for_baseline(val_raw, training=False), "Baseline CNN"
)

# 3. Transfer Learning model: MobileNetV2 with frozen base
base_model = MobileNetV2(
    input_shape=(224, 224, 3), include_top=False, weights="imagenet"
)
base_model.trainable = False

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
history_mobilenet = mobilenet_model.fit(
    prep_for_mobilenet(train_raw, training=True),
    validation_data=prep_for_mobilenet(val_raw, training=False),
    epochs=EPOCHS,
    verbose=1,
)
eval_mobilenet = evaluate_model(
    mobilenet_model, prep_for_mobilenet(val_raw, training=False), "MobileNetV2"
)

# 4. Save trained MobileNetV2 model and evaluation artifacts
output_path = BASE_DIR / "classifier.keras"
mobilenet_model.save(output_path)
print(f"\nSaved MobileNetV2 model to: {output_path}")

save_artifacts(
    history_baseline,
    history_mobilenet,
    eval_baseline,
    eval_mobilenet,
)