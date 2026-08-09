"""Train a DNN for DDoS detection with requested architecture and metrics."""

import argparse
import json
import os

import numpy as np

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from tensorflow.keras import initializers
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam

# Hyperparameters
LEARNING_RATE = 0.0001
DROPOUT_RATE = 0.1
EPOCHS = 30
BATCH_SIZE = 128

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "datasets")
MODEL_DIR = os.path.join(BASE_DIR, "models")


def load_data():
    """Load preprocessed train/val/test data."""
    files = ["X_train.npy", "X_test.npy", "y_train.npy", "y_test.npy", "feature_names.npy"]
    for f in files:
        path = os.path.join(DATASET_DIR, f)
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{f} not found. Run scripts/preprocess_insdn.py first."
            )

    X_train = np.load(os.path.join(DATASET_DIR, "X_train.npy"))
    X_test = np.load(os.path.join(DATASET_DIR, "X_test.npy"))
    y_train = np.load(os.path.join(DATASET_DIR, "y_train.npy"))
    y_test = np.load(os.path.join(DATASET_DIR, "y_test.npy"))
    feature_names = np.load(os.path.join(DATASET_DIR, "feature_names.npy"), allow_pickle=True)

    X_val_path = os.path.join(DATASET_DIR, "X_val.npy")
    y_val_path = os.path.join(DATASET_DIR, "y_val.npy")
    X_val = np.load(X_val_path) if os.path.exists(X_val_path) else None
    y_val = np.load(y_val_path) if os.path.exists(y_val_path) else None

    return X_train, X_val, X_test, y_train, y_val, y_test, feature_names


def build_model(input_dim, num_classes):
    """Build the DNN with random weight initialization."""
    output_units = num_classes if num_classes > 2 else 1
    output_activation = "softmax" if num_classes > 2 else "sigmoid"
    loss_fn = "categorical_crossentropy" if num_classes > 2 else "binary_crossentropy"

    model = Sequential(
        [
            Dense(
                128,
                activation="relu",
                input_shape=(input_dim,),
                kernel_initializer=initializers.RandomNormal(),
            ),
            Dense(256, activation="relu", kernel_initializer=initializers.RandomNormal()),
            Dense(128, activation="relu", kernel_initializer=initializers.RandomNormal()),
            Dense(128, activation="relu", kernel_initializer=initializers.RandomNormal()),
            Dropout(DROPOUT_RATE),
            Dense(output_units, activation=output_activation),
        ]
    )

    optimizer = Adam(learning_rate=LEARNING_RATE)
    model.compile(optimizer=optimizer, loss=loss_fn, metrics=["accuracy"])

    return model


def compute_metrics(y_true, y_pred):
    """Compute evaluation metrics including confusion-derived rates."""
    acc = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average="binary", zero_division=0)
    recall = recall_score(y_true, y_pred, average="binary", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="binary", zero_division=0)
    cm = confusion_matrix(y_true, y_pred)

    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        fpr = fp / (fp + tn) if (fp + tn) else 0.0
        tpr = tp / (tp + fn) if (tp + fn) else 0.0
    else:
        fpr = 0.0
        tpr = 0.0

    return {
        "accuracy": float(acc),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "confusion_matrix": cm.tolist(),
        "false_positive_rate": float(fpr),
        "true_positive_rate": float(tpr),
    }


def main():
    print("=" * 60)
    print("DDoS DNN Training (Paper Algorithm 2)")
    print("=" * 60)

    # Load data
    print("\nLoading preprocessed data...")
    X_train, X_val, X_test, y_train, y_val, y_test, feature_names = load_data()
    print(f"  Train: {X_train.shape[0]} samples, {X_train.shape[1]} features")
    if X_val is not None:
        print(f"  Val:   {X_val.shape[0]} samples")
    print(f"  Test:  {X_test.shape[0]} samples, {X_test.shape[1]} features")
    print(f"  Feature names loaded: {len(feature_names)}")

    num_classes = int(len(np.unique(y_train)))
    is_binary = num_classes == 2

    y_train_fit = y_train
    y_val_fit = y_val
    y_test_fit = y_test
    if not is_binary:
        y_train_fit = tf.keras.utils.to_categorical(y_train, num_classes=num_classes)
        y_test_fit = tf.keras.utils.to_categorical(y_test, num_classes=num_classes)
        if y_val is not None:
            y_val_fit = tf.keras.utils.to_categorical(y_val, num_classes=num_classes)

    # Build model
    input_dim = X_train.shape[1]
    print(
        f"\nBuilding DNN (input_dim={input_dim}, LR={LEARNING_RATE}, Dropout={DROPOUT_RATE})..."
    )
    model = build_model(input_dim, num_classes=num_classes)
    model.summary()

    # Train
    print(f"\nTraining for {EPOCHS} epochs, batch_size={BATCH_SIZE}...")
    validation_data = (X_val, y_val_fit) if X_val is not None else (X_test, y_test_fit)
    history = model.fit(
        X_train,
        y_train_fit,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=validation_data,
        verbose=1,
    )

    # Evaluate
    print("\n" + "=" * 60)
    print("EVALUATION")
    print("=" * 60)

    loss, accuracy = model.evaluate(X_test, y_test_fit, verbose=0)
    print(f"\n  Test Loss:     {loss:.4f}")
    print(f"  Test Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")

    # Prediction + metrics
    y_pred_probs = model.predict(X_test, verbose=0)
    if is_binary:
        y_pred = (y_pred_probs.ravel() >= 0.5).astype(int)
    else:
        y_pred = np.argmax(y_pred_probs, axis=1)

    metrics = compute_metrics(y_test, y_pred)
    print("\n  Metrics:")
    print(f"    Accuracy:  {metrics['accuracy']:.4f}")
    print(f"    Precision: {metrics['precision']:.4f}")
    print(f"    Recall:    {metrics['recall']:.4f}")
    print(f"    F1-Score:  {metrics['f1_score']:.4f}")
    print(f"    FPR:       {metrics['false_positive_rate']:.4f}")
    print(f"    TPR:       {metrics['true_positive_rate']:.4f}")

    print("\n  Classification Report:")
    if is_binary:
        print(classification_report(y_test, y_pred, target_names=["Normal (0)", "Attack (1)"]))
    else:
        print(classification_report(y_test, y_pred))

    print("  Confusion Matrix:")
    cm = np.array(metrics["confusion_matrix"])
    print(f"    {cm}")

    # Save model
    os.makedirs(MODEL_DIR, exist_ok=True)
    save_path = os.path.join(MODEL_DIR, "ddos_dnn_model.h5")
    model.save(save_path)
    # Keep legacy filename for existing app compatibility.
    legacy_path = os.path.join(MODEL_DIR, "ddos_dnn.h5")
    model.save(legacy_path)
    print(f"\n  Model saved to: {save_path}")
    print(f"  Legacy copy saved to: {legacy_path}")

    metrics_path = os.path.join(MODEL_DIR, "ddos_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as fp:
        json.dump(metrics, fp, indent=2)
    print(f"  Metrics saved to: {metrics_path}")

    # Save training history
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

        ax1.plot(history.history["accuracy"], label="Train")
        if "val_accuracy" in history.history:
            ax1.plot(history.history["val_accuracy"], label="Validation")
        ax1.set_title("Model Accuracy")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Accuracy")
        ax1.legend()

        ax2.plot(history.history["loss"], label="Train")
        if "val_loss" in history.history:
            ax2.plot(history.history["val_loss"], label="Validation")
        ax2.set_title("Model Loss")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Loss")
        ax2.legend()

        plt.tight_layout()
        plot_path = os.path.join(MODEL_DIR, "training_history.png")
        plt.savefig(plot_path, dpi=150)
        print(f"  Training plot saved to: {plot_path}")
    except Exception as e:
        print(f"  Could not save training plot: {e}")

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DDoS DNN model")
    _ = parser.parse_args()
    main()