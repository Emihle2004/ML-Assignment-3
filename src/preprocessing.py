import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder, RobustScaler
from imblearn.combine import SMOTETomek
from pathlib import Path


# Project root directory (parent of src/)
DATA_DIR = PROJECT_ROOT / "data"


# ============================================================
# Dataset-specific loaders
# ============================================================

def load_iris(path=DATA_DIR / "classification" / "Iris.csv", test_size=0.3, random_state=42):
    """
    Load and preprocess Iris dataset.
    
    Preprocessing decisions:
    - Drop 'Id' column
    - Remove duplicates
    - Handle outliers in SepalWidthCm using IQR method
    - Standardize features
    - One-hot encode target (3 classes)
    - Stratified split
    """
    df = pd.read_csv(path)

    # Drop Id column 
    df = df.drop(columns=['Id'])

    # Drop duplicates
    df = df.drop_duplicates()

    # Handle outliers (SepalWidthCm) using IQR
    Q1 = df["SepalWidthCm"].quantile(0.25)
    Q3 = df["SepalWidthCm"].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    df = df[(df["SepalWidthCm"] >= lower_bound) & (df["SepalWidthCm"] <= upper_bound)]

    # Features & target
    X = df.drop(columns=["Species"]).values
    y = df["Species"].values  # Keep as 1D for stratify

    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train/test split (stratified on original labels to preserve balance)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=test_size,
        random_state=random_state, stratify=y
    )

    # One-hot encode target labels AFTER split
    encoder = OneHotEncoder(sparse_output=False)
    y_train_encoded = encoder.fit_transform(y_train.reshape(-1, 1))
    y_test_encoded = encoder.transform(y_test.reshape(-1, 1))

    return X_train, X_test, y_train_encoded, y_test_encoded

def load_breast_cancer(path=DATA_DIR / "classification" / "breast_cancer.csv", 
                       test_size=0.3, random_state=42, corr_threshold=0.9):
    """
    Load and preprocess the Breast Cancer Wisconsin dataset.
    Steps:
    - Encode target labels
    - Handle redundant features (remove highly correlated ones)
    - Standardize features
    - Stratified train/test split
    """
    df = pd.read_csv(path)

    # --- Encode target labels (B=0, M=1) ---
    y = df['diagnosis'].values
    encoder = LabelEncoder()
    y = encoder.fit_transform(y)   # benign=0, malignant=1

    # Drop target column from features
    X_df = df.drop(columns=['diagnosis'])

    # --- Remove redundant features based on correlation ---
    corr_matrix = X_df.corr().abs()
    upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

    # Drop features with correlation above threshold
    to_drop = [column for column in upper_tri.columns if any(upper_tri[column] > corr_threshold)]
    X_df_reduced = X_df.drop(columns=to_drop)

    # --- Standardize features ---
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_df_reduced)

    # --- Stratified train/test split ---
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=test_size, random_state=random_state, stratify=y
    )

    y_train = y_train.reshape(-1, 1)
    y_test  = y_test.reshape(-1, 1)

    return X_train, X_test, y_train, y_test



def load_creditcard(path=DATA_DIR / "classification" / "creditcard.csv",
                    test_size=0.3, random_state=42):
    """
    Load and preprocess the Credit Card Fraud dataset.
    
    Steps:
    - Drop 'Time' column (not informative for fraud detection).
    - Scale 'Amount' using RobustScaler (to handle skew and outliers).
    - Keep PCA-transformed features (V1-V28) as-is (already standardized).
    - Handle severe class imbalance with stratified split.
    - Apply resampling (SMOTETomek).

    """

    df = pd.read_csv(path)

    # --- Separate features and target ---
    y = df["Class"].values
    X = df.drop(columns=["Class", "Time"])  # drop Class & Time

    # --- Scale 'Amount' using RobustScaler ---
    if "Amount" in X.columns:
        scaler = RobustScaler()
        X["Amount"] = scaler.fit_transform(X[["Amount"]])

    # Convert to numpy
    X = X.values

    # --- Stratified Train/Test Split ---
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )


    smt = SMOTETomek(random_state=random_state)
    X_train_resampled, y_train_resampled = smt.fit_resample(X_train, y_train)
    y_train_resampled = y_train_resampled.reshape(-1, 1)
    y_test = y_test.reshape(-1, 1)
        
    return X_train_resampled, X_test, y_train_resampled, y_test




def load_housing(path=DATA_DIR / "regression" / "housing.csv", 
                 test_size=0.3, random_state=42):
    """
    Load and preprocess the Boston Housing dataset.

    Steps:
    - Standardize continuous features (z-score normalization).
    - Keep outliers (both features and target) but note presence.
    - Train/test split for regression.
    """
    column_names = ['CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', 'AGE','DIS',
                'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT', 'MEDV']
    df = pd.read_csv(path, header=None, 
                      delim_whitespace=True, names=column_names)

    # --- Features and target ---
    X_df = df.drop(columns=["MEDV"])
    y = df["MEDV"].values

    # --- Standardize features ---
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_df)

    # --- Train/test split ---
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=test_size, random_state=random_state
    )
    
    y_train = y_train.reshape(-1, 1)
    y_test  = y_test.reshape(-1, 1)

    return X_train, X_test, y_train, y_test


def load_concrete(path=DATA_DIR / "regression" / "concrete_data.csv", 
                  test_size=0.3, random_state=42):
    """
    Load and preprocess the Concrete Compressive Strength dataset.

    Steps:
    - Drop duplicate rows (25 found in dataset).
    - Standardize all features (z-score scaling).
    - Keep outliers, but note their presence.
    - Train/test split for regression task.
    """

    df = pd.read_csv(path)

    # --- Drop duplicates ---
    df = df.drop_duplicates()

    # --- Features and target ---
    X = df.drop(columns=["concrete_compressive_strength"]).values
    y = df["concrete_compressive_strength"].values

    # --- Standardize features ---
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # --- Train/test split ---
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=test_size, random_state=random_state
    )

    y_train = y_train.reshape(-1, 1)
    y_test  = y_test.reshape(-1, 1)

    return X_train, X_test, y_train, y_test



def load_bike_sharing(path=DATA_DIR / "regression" / "hour.csv", 
                      test_size=0.3):
    """
    Load and preprocess the Bike Sharing (hourly) dataset.

    Steps:
    - Drop irrelevant/redundant features ('instant', 'dteday', 'casual', 'registered').
    - Encode cyclical temporal features (hr, weekday, mnth, season, yr) using sine/cosine.
    - Preserve already normalized features (temp, atemp, hum, windspeed).
    - Apply log1p transform to target 'cnt' .
    - Chronological split into train/test (not shuffled).
    """

    df = pd.read_csv(path)

    # --- Drop irrelevant/redundant features ---
    drop_cols = ["instant", "dteday", "casual", "registered"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    # --- Cyclical encoding for temporal features ---
    def encode_cyclical(series, max_val):
        return np.sin(2 * np.pi * series / max_val), np.cos(2 * np.pi * series / max_val)

    # hr (0–23)
    df["hr_sin"], df["hr_cos"] = encode_cyclical(df["hr"], 23)
    df = df.drop(columns=["hr"])

    # weekday (0–6)
    df["weekday_sin"], df["weekday_cos"] = encode_cyclical(df["weekday"], 6)
    df = df.drop(columns=["weekday"])

    # month (1–12)
    df["mnth_sin"], df["mnth_cos"] = encode_cyclical(df["mnth"], 12)
    df = df.drop(columns=["mnth"])

    # season (1–4)
    df["season_sin"], df["season_cos"] = encode_cyclical(df["season"], 4)
    df = df.drop(columns=["season"])

    # year (0 or 1)
    # not cyclical, will keep as is

    # --- Target variable ---
    y = df["cnt"].values

    y = np.log1p(y)  # log-transform target to handle skew

    X = df.drop(columns=["cnt"]).values

    # --- Chronological split (not random shuffle) ---
    split_index = int(len(df) * (1 - test_size))
    X_train, X_test = X[:split_index], X[split_index:]
    y_train, y_test = y[:split_index], y[split_index:]

    y_train = y_train.reshape(-1, 1)
    y_test  = y_test.reshape(-1, 1)

    return X_train, X_test, y_train, y_test


# ============================================================
# Utility Functions
# ============================================================

def get_dataset_info():
    """
    Return summary information about all datasets
    """
    info = {
        'Iris': {
            'type': 'Classification',
            'original_samples': 150,
            'features': 4,
            'classes': 3,
            'complexity': 'Easy',
            'preprocessing': ['Outlier removal', 'Standardization', 'One-hot encoding']
        },
        'Breast Cancer': {
            'type': 'Classification',
            'original_samples': 569,
            'features': '30 → ~10-15 (after correlation filter)',
            'classes': 2,
            'complexity': 'Medium',
            'preprocessing': ['Feature correlation filter', 'Standardization', 'Binary encoding']
        },
        'Credit Card': {
            'type': 'Classification',
            'original_samples': 284807,
            'features': 29,
            'classes': 2,
            'complexity': 'Hard',
            'preprocessing': ['Drop Time', 'RobustScaler for Amount', 'SMOTE balancing']
        },
        'Boston Housing': {
            'type': 'Regression',
            'original_samples': 506,
            'features': 13,
            'classes': 'Continuous',
            'complexity': 'Easy',
            'preprocessing': ['Standardization', 'Optional log transform']
        },
        'Concrete': {
            'type': 'Regression',
            'original_samples': 1030,
            'features': 8,
            'classes': 'Continuous',
            'complexity': 'Medium',
            'preprocessing': ['Duplicate removal', 'Standardization']
        },
        'Bike Sharing': {
            'type': 'Regression',
            'original_samples': 17379,
            'features': '~16 (after cyclical encoding)',
            'classes': 'Continuous',
            'complexity': 'Hard',
            'preprocessing': ['Cyclical encoding', 'Log1p transform', 'Chronological split']
        }
    }
    return info


def verify_preprocessing():
    """
    Quick verification that all datasets load correctly.
    Tests the preprocessing pipeline for each dataset.
    """
    print("="*70)
    print("PREPROCESSING VERIFICATION")
    print("="*70)
    
    datasets = [
        ('Iris', load_iris, True),
        ('Breast Cancer', load_breast_cancer, True),
        ('Credit Card', load_creditcard, True),
        ('Boston Housing', load_housing, False),
        ('Concrete', load_concrete, False),
        ('Bike Sharing', load_bike_sharing, False)
    ]
    
    results = []
    
    for name, loader, is_classification in datasets:
        print(f"\n{'='*70}")
        print(f"Testing: {name}")
        print(f"{'='*70}")
        try:
            X_train, X_test, y_train, y_test = loader()
            
            print(f"\n✓ {name} loaded successfully!")
            print(f"  Train: X{X_train.shape}, y{y_train.shape}")
            print(f"  Test:  X{X_test.shape}, y{y_test.shape}")
            print(f"  Feature stats - mean: {X_train.mean():.4f}, std: {X_train.std():.4f}")
            
            if is_classification:
                if len(y_train.shape) > 1 and y_train.shape[1] > 1:
                    print(f"  Target: One-hot encoded with {y_train.shape[1]} classes")
                else:
                    print(f"  Target: Binary encoded (0/1)")
                    # Flatten to 1D for bincount
                    y_train_flat = y_train.flatten()
                    print(f"  Class distribution - Train: {np.bincount(y_train_flat)}")

            
            results.append((name, 'PASS', X_train.shape, X_test.shape))
            
        except Exception as e:
            print(f"\n✗ {name} FAILED")
            print(f"  ERROR: {str(e)}")
            import traceback
            traceback.print_exc()
            results.append((name, 'FAIL', None, None))
    
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    
    for name, status, train_shape, test_shape in results:
        status_symbol = "✓" if status == "PASS" else "✗"
        print(f"{status_symbol} {name:25s} - {status}")
        if train_shape:
            print(f"  {'':27s} Train: {train_shape}, Test: {test_shape}")
    
    print("="*70)
    
    passed = sum(1 for _, status, _, _ in results if status == "PASS")
    total = len(results)
    print(f"\nPassed: {passed}/{total}")
    
    if passed == total:
        print("✓ All preprocessing pipelines working correctly!")
    else:
        print("✗ Some preprocessing pipelines need fixing")
    
    print("="*70)


# ============================================================
# Main execution
# ============================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print("CS441 Assignment 3 - Preprocessing Module")
    print("="*70 + "\n")
    
    # Run verification
    verify_preprocessing()
    
    # Print dataset information
    print("\n\n" + "="*70)
    print("DATASET INFORMATION SUMMARY")
    print("="*70)
    info = get_dataset_info()
    for name, details in info.items():
        print(f"\n{name}:")
        for key, value in details.items():
            if isinstance(value, list):
                print(f"  {key.capitalize()}:")
                for item in value:
                    print(f"    - {item}")
            else:
                print(f"  {key.capitalize()}: {value}")

