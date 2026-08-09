import os

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "datasets")
MODEL_DIR = os.path.join(BASE_DIR, "models")

# How many rows to sample from the large Kaggle dataset
# Increase this if you have more RAM (each 100k rows ~ 200MB RAM)
KAGGLE_SAMPLE_ROWS = 500_000


def load_insdn():
    """Load and return InSDN dataframe."""
    files = [
        os.path.join(DATASET_DIR, "InSDN_DatasetCSV", "Normal_data.csv"),
        os.path.join(DATASET_DIR, "InSDN_DatasetCSV", "OVS.csv"),
        os.path.join(DATASET_DIR, "InSDN_DatasetCSV", "metasploitable-2.csv"),
    ]
    frames = []
    for f in files:
        if os.path.exists(f):
            df = pd.read_csv(f, low_memory=False)
            print(f"  Loaded {f}: {df.shape}")
            frames.append(df)
    if not frames:
        raise FileNotFoundError("No InSDN files found.")
    return pd.concat(frames, ignore_index=True)


def load_kaggle_balanced(sample_rows=KAGGLE_SAMPLE_ROWS):
    """Load a sample from the Kaggle balanced dataset."""
    path = os.path.join(DATASET_DIR, "Kaggle_DDoS", "Balanced", "final_dataset.csv")
    if not os.path.exists(path):
        print("  Kaggle balanced dataset not found, skipping.")
        return None
    print(f"  Sampling {sample_rows:,} rows from Kaggle balanced dataset...")
    # Read in chunks to avoid loading 6GB at once
    chunks = []
    chunk_size = 100_000
    rows_read = 0
    for chunk in pd.read_csv(path, chunksize=chunk_size, low_memory=False):
        chunks.append(chunk)
        rows_read += len(chunk)
        if rows_read >= sample_rows:
            break
    df = pd.concat(chunks, ignore_index=True).head(sample_rows)
    print(f"  Loaded Kaggle sample: {df.shape}")
    return df


def preprocess(df):
    """Clean and preprocess a dataframe."""
    df = df.copy()
    df.columns = df.columns.str.strip()

    # Fix label column name variations
    if "Label" not in df.columns and "label" in df.columns:
        df.rename(columns={"label": "Label"}, inplace=True)

    df = df.drop_duplicates()
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["Label"])

    # Fix DDoS trailing space issue
    df["Label"] = df["Label"].astype(str).str.strip()

    # Drop irrelevant columns
    drop_cols = [c for c in ["Flow ID", "Src IP", "Dst IP", "Timestamp", "Unnamed: 0"] if c in df.columns]
    if drop_cols:
        df = df.drop(columns=drop_cols)

    # One-hot encode Protocol if present as categorical
    if "Protocol" in df.columns and df["Protocol"].dtype == object:
        df = pd.get_dummies(df, columns=["Protocol"])
    elif "Protocol" in df.columns:
        # Numeric protocol — one-hot encode the known values
        for proto in [0, 6, 17]:
            df[f"Protocol_{proto}"] = (df["Protocol"] == proto).astype(int)
        df = df.drop(columns=["Protocol"])

    # Coerce all remaining object columns to numeric
    for col in df.columns:
        if col != "Label" and df[col].dtype == object:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.fillna(df.median(numeric_only=True)).fillna(0)

    return df


def main():
    print("=" * 60)
    print("DNN Training — Improved with Class Balancing")
    print("=" * 60)

    # -------------------------
    # Step 1: Load Datasets
    # -------------------------
    print("\n[1] Loading InSDN dataset...")
    insdn = load_insdn()

    print("\n[2] Loading Kaggle dataset sample...")
    kaggle = load_kaggle_balanced()

    # Combine
    if kaggle is not None:
        # Standardize label column
        if "Label" not in kaggle.columns and "label" in kaggle.columns:
            kaggle.rename(columns={"label": "Label"}, inplace=True)
        data = pd.concat([insdn, kaggle], ignore_index=True)
        print(f"\nCombined dataset shape: {data.shape}")
    else:
        data = insdn
        print(f"\nUsing InSDN only: {data.shape}")

    # -------------------------
    # Step 2: Preprocess
    # -------------------------
    print("\n[3] Preprocessing...")
    data = preprocess(data)
    print(f"After preprocessing: {data.shape}")

    # Show label distribution
    print("\nLabel distribution:")
    print(data["Label"].value_counts())

    # -------------------------
    # Step 3: Features & Labels
    # -------------------------
    X = data.drop("Label", axis=1)
    y = data["Label"]

    print(f"\nFeature count: {X.shape[1]}")
    print(f"Feature names: {list(X.columns)}")

    # Encode labels
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    print(f"\nClasses: {list(le.classes_)}")

    # Normalize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_encoded, test_size=0.2, random_state=42,
        shuffle=True, stratify=y_encoded
    )

    # Compute class weights to handle imbalance
    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.unique(y_train),
        y=y_train
    )
    class_weight_dict = dict(enumerate(class_weights))
    print(f"\nClass weights: {class_weight_dict}")

    y_train_cat = to_categorical(y_train)
    y_test_cat = to_categorical(y_test)

    print(f"\nTrain: {X_train.shape}, Test: {X_test.shape}")

    # -------------------------
    # Step 4: Build DNN
    # -------------------------
    print("\n[4] Building DNN model (paper architecture)...")
    model = Sequential([
        # Hidden Layer 1
        Dense(128, activation="relu", input_shape=(X_train.shape[1],)),
        BatchNormalization(),

        # Hidden Layer 2
        Dense(256, activation="relu"),
        BatchNormalization(),

        # Hidden Layer 3
        Dense(128, activation="relu"),
        BatchNormalization(),

        # Hidden Layer 4
        Dense(128, activation="relu"),
        Dropout(0.1),

        # Output
        Dense(y_train_cat.shape[1], activation="softmax"),
    ])

    model.summary()

    # -------------------------
    # Step 5: Compile & Train
    # -------------------------
    optimizer = Adam(learning_rate=0.0001)
    model.compile(
        optimizer=optimizer,
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    callbacks = [
        EarlyStopping(patience=5, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(factor=0.5, patience=3, verbose=1),
    ]

    print("\n[5] Training...")
    history = model.fit(
        X_train, y_train_cat,
        epochs=30,
        batch_size=128,
        validation_data=(X_test, y_test_cat),
        class_weight=class_weight_dict,
        callbacks=callbacks,
        verbose=1,
    )

    # -------------------------
    # Step 6: Evaluate
    # -------------------------
    loss, accuracy = model.evaluate(X_test, y_test_cat, verbose=0)
    print(f"\n[6] Test Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"    Test Loss:     {loss:.6f}")

    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    y_true = np.argmax(y_test_cat, axis=1)

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=[str(c) for c in le.classes_]))

    # -------------------------
    # Step 7: Save
    # -------------------------
    os.makedirs(MODEL_DIR, exist_ok=True)
    model_path = os.path.join(MODEL_DIR, "ddos_dnn_model.h5")
    model.save(model_path)
    joblib.dump(scaler, os.path.join(DATASET_DIR, "scaler.pkl"))
    np.save(os.path.join(DATASET_DIR, "feature_names.npy"), np.array(X.columns))
    joblib.dump(le, os.path.join(DATASET_DIR, "label_encoder.pkl"))

    print(f"\nModel saved: {model_path}")
    print("Saved: scaler.pkl, feature_names.npy, label_encoder.pkl")
    print("\nDone.")


if __name__ == "__main__":
    main()