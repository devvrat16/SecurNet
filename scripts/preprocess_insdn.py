"""Preprocess InSDN for training and Kaggle_DDoS for external testing.

This pipeline keeps the full feature space (all non-label columns) from InSDN,
then aligns Kaggle columns to those same training features.
"""

import argparse
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "datasets")
INSDN_DIR = os.path.join(DATASET_DIR, "InSDN_DatasetCSV")
KAGGLE_DIR = os.path.join(DATASET_DIR, "Kaggle_DDoS")

OUTPUT_DIR = DATASET_DIR
RANDOM_SEED = 42

INSDN_FILES = [
    os.path.join(INSDN_DIR, "Normal_data.csv"),
    os.path.join(INSDN_DIR, "OVS.csv"),
    os.path.join(INSDN_DIR, "metasploitable-2.csv"),
]

KAGGLE_FILES = {
    "balanced": os.path.join(KAGGLE_DIR, "Balanced", "final_dataset.csv"),
    "imbalanced": os.path.join(
        KAGGLE_DIR, "unbalanced", "unbalaced_20_80_dataset.csv"
    ),
}


def ip_to_int(value):
    """Convert IPv4 string to integer; returns 0 for invalid/non-ip values."""
    if pd.isna(value):
        return 0
    text = str(value).strip()
    parts = text.split(".")
    if len(parts) != 4:
        return 0
    try:
        octets = [int(x) for x in parts]
        if any(x < 0 or x > 255 for x in octets):
            return 0
        return (
            (octets[0] << 24)
            + (octets[1] << 16)
            + (octets[2] << 8)
            + octets[3]
        )
    except (TypeError, ValueError):
        return 0


def timestamp_to_epoch(value):
    """Convert timestamps to UNIX epoch seconds, fallback to 0 for invalid."""
    if pd.isna(value):
        return 0
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        return 0
    return int(parsed.timestamp())


def load_csv(path):
    df = pd.read_csv(path, low_memory=False)
    df.columns = [col.strip() for col in df.columns]
    if "" in df.columns:
        df = df.drop(columns=[""])
    return df


def load_datasets(kaggle_mode):
    insdn_frames = []
    print("Loading InSDN datasets...")
    for path in INSDN_FILES:
        if not os.path.exists(path):
            print(f"  WARNING: missing {path}")
            continue
        df = load_csv(path)
        print(f"  {os.path.basename(path)}: {df.shape}")
        insdn_frames.append(df)

    if not insdn_frames:
        raise FileNotFoundError("No InSDN files could be loaded.")
    insdn_df = pd.concat(insdn_frames, ignore_index=True)
    print(f"Merged InSDN shape: {insdn_df.shape}")

    kaggle_path = KAGGLE_FILES[kaggle_mode]
    kaggle_df = None
    if os.path.exists(kaggle_path):
        kaggle_df = load_csv(kaggle_path)
        print(f"Loading Kaggle ({kaggle_mode}) dataset: {kaggle_df.shape}")
    else:
        print(f"WARNING: Kaggle dataset not found at {kaggle_path}")

    return insdn_df, kaggle_df


def build_label(y_raw):
    y_text = y_raw.astype(str).str.strip().str.lower()
    return (y_text != "normal").astype(int)


def preprocess_feature_columns(df, feature_columns):
    """Convert mixed-type flow features into stable numeric columns."""
    out = pd.DataFrame(index=df.index)

    for col in feature_columns:
        if col not in df.columns:
            out[col] = np.nan
            continue

        if col in {"Src IP", "Dst IP"}:
            out[col] = df[col].apply(ip_to_int)
            continue

        if col == "Timestamp":
            out[col] = df[col].apply(timestamp_to_epoch)
            continue

        if col == "Flow ID":
            out[col] = pd.util.hash_pandas_object(df[col].astype(str), index=False).astype(np.int64)
            continue

        numeric = pd.to_numeric(df[col], errors="coerce")
        if numeric.notna().sum() == 0:
            # Use stable hashing so train/test mappings stay consistent.
            out[col] = pd.util.hash_pandas_object(
                df[col].astype(str).fillna("unknown"), index=False
            ).astype(np.int64)
        else:
            out[col] = numeric

    return out


def handle_missing_values_train(X, strategy):
    X = X.replace([np.inf, -np.inf], np.nan)
    if strategy == "drop":
        before = len(X)
        X = X.dropna()
        print(f"Dropped {before - len(X)} rows with missing values.")
        return X, X.mean(axis=0, numeric_only=True)

    fill_values = X.mean(axis=0, numeric_only=True)
    X = X.fillna(fill_values)
    return X, fill_values

def handle_missing_values_with_reference(X, fill_values):
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(fill_values)
    return X.fillna(0)


def preprocess_dataset(kaggle_mode, missing_strategy, validation_size):
    print("=" * 72)
    print("Step 1: Load InSDN (train source) and Kaggle (external test)")
    print("=" * 72)
    insdn_df, kaggle_df = load_datasets(kaggle_mode)

    print("\n" + "=" * 72)
    print("Step 2: Build labels and full feature columns")
    print("=" * 72)
    if "Label" not in insdn_df.columns:
        raise ValueError("InSDN dataset must contain 'Label' column.")

    feature_columns = [c for c in insdn_df.columns if c != "Label"]
    """Algorithm-1 style preprocessing for DDoS detection.

    Pipeline implemented:
    1. Load dataset
    2. Data cleaning: remove null/missing/duplicate rows
    3. Feature selection: remove irrelevant identifiers
    4. Numericalization: one-hot encode categorical columns
    5. Normalize features (StandardScaler)
    6. Shuffle dataset
    7. Split train/test (80/20)

    Primary split is from InSDN. Kaggle is additionally transformed as an
    external test set using the exact same feature and scaler pipeline.
    """

    import argparse
    import json
    import os

    import joblib
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATASET_DIR = os.path.join(BASE_DIR, "datasets")
    INSDN_DIR = os.path.join(DATASET_DIR, "InSDN_DatasetCSV")
    KAGGLE_DIR = os.path.join(DATASET_DIR, "Kaggle_DDoS")
    OUTPUT_DIR = DATASET_DIR

    RANDOM_SEED = 42
    TEST_SIZE = 0.2

    INSDN_FILES = [
        os.path.join(INSDN_DIR, "Normal_data.csv"),
        os.path.join(INSDN_DIR, "OVS.csv"),
        os.path.join(INSDN_DIR, "metasploitable-2.csv"),
    ]

    KAGGLE_FILES = {
        "balanced": os.path.join(KAGGLE_DIR, "Balanced", "final_dataset.csv"),
        "imbalanced": os.path.join(KAGGLE_DIR, "unbalanced", "unbalaced_20_80_dataset.csv"),
    }

    # Common identifier-like columns that usually do not generalize.
    IRRELEVANT_COLUMNS = ["Flow ID", "Src IP", "Dst IP", "Timestamp"]
    # Typical categorical traffic fields for one-hot encoding.
    PRIORITY_CATEGORICAL_COLUMNS = ["Protocol", "Service", "Flag"]


    def load_csv(path):
        df = pd.read_csv(path, low_memory=False)
        df.columns = [col.strip() for col in df.columns]
        if "" in df.columns:
            df = df.drop(columns=[""])
        return df


    def load_datasets(kaggle_mode):
        insdn_frames = []
        print("Loading InSDN datasets...")
        for path in INSDN_FILES:
            if not os.path.exists(path):
                print(f"  WARNING: missing {path}")
                continue
            frame = load_csv(path)
            print(f"  {os.path.basename(path)}: {frame.shape}")
            insdn_frames.append(frame)

        if not insdn_frames:
            raise FileNotFoundError("No InSDN files could be loaded.")

        insdn_df = pd.concat(insdn_frames, ignore_index=True)
        print(f"Merged InSDN shape: {insdn_df.shape}")

        kaggle_df = None
        kaggle_path = KAGGLE_FILES[kaggle_mode]
        if os.path.exists(kaggle_path):
            kaggle_df = load_csv(kaggle_path)
            print(f"Loaded Kaggle ({kaggle_mode}) shape: {kaggle_df.shape}")
        else:
            print(f"WARNING: Kaggle dataset not found: {kaggle_path}")

        return insdn_df, kaggle_df


    def build_label(y_raw):
        y_text = y_raw.astype(str).str.strip().str.lower()
        return (y_text != "normal").astype(int)


    def clean_dataframe(df, name):
        """Remove duplicates and missing values (Algorithm 1 data cleaning)."""
        before = len(df)
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.drop_duplicates()
        deduped = len(df)
        df = df.dropna()
        cleaned = len(df)

        print(
            f"{name} cleaning: removed_duplicates={before - deduped}, "
            f"removed_missing={deduped - cleaned}, remaining={cleaned}"
        )
        return df


    def prepare_feature_table(df):
        if "Label" not in df.columns:
            raise ValueError("Dataset must include 'Label' column.")

        y = build_label(df["Label"])
        X = df.drop(columns=["Label"]).copy()

        drop_cols = [c for c in IRRELEVANT_COLUMNS if c in X.columns]
        if drop_cols:
            X = X.drop(columns=drop_cols)
            print(f"Feature selection: dropped columns {drop_cols}")

        return X, y


    def fit_one_hot_transform(X_train):
        """Fit one-hot schema on training data only."""
        cat_cols = [c for c in PRIORITY_CATEGORICAL_COLUMNS if c in X_train.columns]
        remaining_obj = [
            c
            for c in X_train.select_dtypes(include=["object", "category"]).columns.tolist()
            if c not in cat_cols
        ]
        cat_cols.extend(remaining_obj)

        if cat_cols:
            X_train = X_train.copy()
            for col in cat_cols:
                X_train[col] = X_train[col].astype(str).str.strip().fillna("unknown")
            X_train = pd.get_dummies(X_train, columns=cat_cols)
        else:
            X_train = X_train.apply(pd.to_numeric, errors="coerce")

        X_train = X_train.apply(pd.to_numeric, errors="coerce").fillna(0)
        return X_train, X_train.columns.tolist(), cat_cols


    def transform_with_one_hot_schema(X, feature_columns, cat_cols):
        X = X.copy()
        for col in cat_cols:
            if col in X.columns:
                X[col] = X[col].astype(str).str.strip().fillna("unknown")
        X = pd.get_dummies(X, columns=[c for c in cat_cols if c in X.columns])
        X = X.reindex(columns=feature_columns, fill_value=0)
        X = X.apply(pd.to_numeric, errors="coerce").fillna(0)
        return X


    def preprocess_dataset(kaggle_mode):
        print("=" * 72)
        print("Step 1: Load datasets")
        print("=" * 72)
        insdn_df, kaggle_df = load_datasets(kaggle_mode)

        print("\n" + "=" * 72)
        print("Step 2: Data cleaning (null/missing/duplicates)")
        print("=" * 72)
        insdn_df = clean_dataframe(insdn_df, "InSDN")
        if kaggle_df is not None:
            kaggle_df = clean_dataframe(kaggle_df, "Kaggle")

        print("\n" + "=" * 72)
        print("Step 3: Feature selection + labels")
        print("=" * 72)
        X_insdn, y_insdn = prepare_feature_table(insdn_df)
        if len(X_insdn.columns) != 84:
            print(f"WARNING: feature count after selection is {len(X_insdn.columns)} (expected around 84).")
        else:
            print("Feature count check: 84 base features detected.")

        X_kaggle = None
        y_kaggle = None
        if kaggle_df is not None:
            X_kaggle, y_kaggle = prepare_feature_table(kaggle_df)
            # Keep exact same base columns as InSDN.
            X_kaggle = X_kaggle.reindex(columns=X_insdn.columns, fill_value=0)

        print("\n" + "=" * 72)
        print("Step 4: Shuffle and split InSDN train/test (80/20)")
        print("=" * 72)
        shuffled = X_insdn.copy()
        shuffled["Label"] = y_insdn.values
        shuffled = shuffled.sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)

        X_insdn = shuffled.drop(columns=["Label"])
        y_insdn = shuffled["Label"].astype(int)

        X_train_base, X_test_base, y_train, y_test = train_test_split(
            X_insdn,
            y_insdn.values,
            test_size=TEST_SIZE,
            random_state=RANDOM_SEED,
            shuffle=True,
            stratify=y_insdn.values,
        )

        print("\n" + "=" * 72)
        print("Step 5: One-Hot Encoding (categorical -> numeric)")
        print("=" * 72)
        X_train_enc, encoded_feature_names, cat_cols = fit_one_hot_transform(X_train_base)
        X_test_enc = transform_with_one_hot_schema(X_test_base, encoded_feature_names, cat_cols)

        X_kaggle_enc = None
        if X_kaggle is not None:
            X_kaggle_enc = transform_with_one_hot_schema(X_kaggle, encoded_feature_names, cat_cols)

        print(f"Encoded feature count: {len(encoded_feature_names)}")

        print("\n" + "=" * 72)
        print("Step 6: Normalize features (StandardScaler)")
        print("=" * 72)
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train_enc)
        X_test = scaler.transform(X_test_enc)
        X_external_test = scaler.transform(X_kaggle_enc) if X_kaggle_enc is not None else None

        print(f"Train shape:         {X_train.shape}, labels: {y_train.shape}")
        print(f"Test shape (80/20):  {X_test.shape}, labels: {y_test.shape}")
        if X_external_test is not None and y_kaggle is not None:
            print(f"External Kaggle:     {X_external_test.shape}, labels: {y_kaggle.shape}")

        print("\n" + "=" * 72)
        print("Step 7: Save artifacts")
        print("=" * 72)
        os.makedirs(OUTPUT_DIR, exist_ok=True)

        np.save(os.path.join(OUTPUT_DIR, "X_train.npy"), X_train)
        np.save(os.path.join(OUTPUT_DIR, "X_test.npy"), X_test)
        np.save(os.path.join(OUTPUT_DIR, "y_train.npy"), y_train)
        np.save(os.path.join(OUTPUT_DIR, "y_test.npy"), y_test)

        if X_external_test is not None and y_kaggle is not None:
            np.save(os.path.join(OUTPUT_DIR, "X_external_test.npy"), X_external_test)
            np.save(os.path.join(OUTPUT_DIR, "y_external_test.npy"), y_kaggle.values)

        np.save(os.path.join(OUTPUT_DIR, "feature_names.npy"), np.array(encoded_feature_names))
        joblib.dump(scaler, os.path.join(OUTPUT_DIR, "scaler.pkl"))

        metadata = {
            "algorithm": "Algorithm-1 style preprocessing",
            "train_source": "InSDN",
            "internal_split": "80/20",
            "external_test_source": f"Kaggle-{kaggle_mode}" if kaggle_df is not None else None,
            "base_feature_count": int(X_train_base.shape[1]),
            "encoded_feature_count": len(encoded_feature_names),
            "categorical_encoded_columns": cat_cols,
        }
        with open(os.path.join(OUTPUT_DIR, "preprocess_metadata.json"), "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

        print("Saved preprocessing artifacts under datasets/.")


    def parse_args():
        parser = argparse.ArgumentParser(description="Algorithm-1 style DDoS preprocessing")
        parser.add_argument(
            "--kaggle-mode",
            choices=["balanced", "imbalanced"],
            default="balanced",
            help="Kaggle variant to transform as external test set.",
        )
        return parser.parse_args()


    if __name__ == "__main__":
        args = parse_args()
        preprocess_dataset(kaggle_mode=args.kaggle_mode)
