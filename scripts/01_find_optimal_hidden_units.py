import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

import numpy as np
import yaml
from pathlib import Path
from sklearn.model_selection import KFold, train_test_split
from src.preprocessing import (
    load_iris, load_breast_cancer, load_creditcard,
    load_housing, load_concrete, load_bike_sharing
)

from src.models import NeuralNetwork
from src.optimizers import SGD
import pandas as pd
import os

# Project root
CONFIG_DIR = PROJECT_ROOT / "configs"
RESULTS_DIR = PROJECT_ROOT / "results" / "hidden_units"

# Ensure results directory exists
os.makedirs(RESULTS_DIR, exist_ok=True)

# Load configuration
with open(CONFIG_DIR / "architectures.yaml", "r") as f:
    arch_config = yaml.safe_load(f)
HIDDEN_UNITS_SEARCH = arch_config["hidden_units_search"]

# Dataset loaders
DATASET_LOADERS = {
    "iris": load_iris,
    "breast_cancer": load_breast_cancer,
    "creditcard": load_creditcard,
    "housing": load_housing,
    "concrete": load_concrete,
    "bike": load_bike_sharing
}

# Dataset metadata
DATASET_INFO = {
    "iris": {"task": "classification", "output_dim": 3, "is_small": True},
    "breast_cancer": {"task": "classification", "output_dim": 1, "is_small": True},
    "creditcard": {"task": "classification", "output_dim": 1, "is_small": False},
    "housing": {"task": "regression", "output_dim": 1, "is_small": True},
    "concrete": {"task": "regression", "output_dim": 1, "is_small": True},
    "bike": {"task": "regression", "output_dim": 1, "is_small": False}
}

def find_optimal_hidden_units(dataset_name, loader, task, output_dim, is_small, random_state=42):
    """
    Find optimal number of hidden units for a dataset using k-fold CV (small datasets)
    or validation split (large datasets).
    
    Args:
        dataset_name: Name of the dataset
        loader: Function to load and preprocess the dataset
        task: "classification" or "regression"
        output_dim: Number of output units
        is_small: Whether to use k-fold CV (True) or validation split (False)
        random_state: Random seed for reproducibility
    
    Returns:
        dict: Results with validation losses and optimal hidden units
    """
    print(f"\nProcessing dataset: {dataset_name}")
    
    # Load data
    X_train, X_test, y_train, y_test = loader()
    
    results = []
    
    for hidden_units in HIDDEN_UNITS_SEARCH:
        print(f"  Testing hidden units: {hidden_units}")
        
        if is_small:
            # K-fold cross-validation for small datasets
            kf = KFold(n_splits=5, shuffle=True, random_state=random_state)
            val_losses = []
            
            for fold, (train_idx, val_idx) in enumerate(kf.split(X_train)):
                X_tr, X_val = X_train[train_idx], X_train[val_idx]
                y_tr, y_val = y_train[train_idx], y_train[val_idx]
                
                # Initialize model
                model = NeuralNetwork(
                    input_dim=X_tr.shape[1],
                    hidden_units=[hidden_units],
                    output_dim=output_dim,
                    task=task
                )
                
                # Train with SGD (default parameters)
                optimizer = SGD(model, learning_rate=0.01, momentum=0.9, batch_size=32)
                history = optimizer.train(
                    X_tr, y_tr, X_val, y_val,
                    max_epochs=500, patience=50
                )
                
                # Record minimum validation loss
                val_losses.append(min(history["val_loss"]))
            
            # Average validation loss across folds
            avg_val_loss = np.mean(val_losses)
            std_val_loss = np.std(val_losses)
        
        else:
            # Single validation split for large datasets
            X_tr, X_val, y_tr, y_val = train_test_split(
                X_train, y_train, test_size=0.2, random_state=random_state,
                stratify=y_train if task == "classification" else None
            )
            
            # Initialize model
            model = NeuralNetwork(
                input_dim=X_tr.shape[1],
                hidden_units=[hidden_units],
                output_dim=output_dim,
                task=task
            )
            
            # Train with SGD
            optimizer = SGD(model, learning_rate=0.01, momentum=0.9, batch_size=32)
            history = optimizer.train(
                X_tr, y_tr, X_val, y_val,
                max_epochs=500, patience=50
            )
            
            # Record minimum validation loss
            avg_val_loss = min(history["val_loss"])
            std_val_loss = 0.0  # No std for single split
        
        results.append({
            "hidden_units": hidden_units,
            "avg_val_loss": avg_val_loss,
            "std_val_loss": std_val_loss
        })
    
    # Find optimal hidden units
    optimal_result = min(results, key=lambda x: x["avg_val_loss"])
    optimal_hidden_units = optimal_result["hidden_units"]
    
    # Save results to CSV
    results_df = pd.DataFrame(results)
    results_df.to_csv(RESULTS_DIR / f"{dataset_name}_hidden_units.csv", index=False)
    
    return {
        "dataset": dataset_name,
        "results": results,
        "optimal_hidden_units": optimal_hidden_units,
        "optimal_val_loss": optimal_result["avg_val_loss"]
    }

def verify_hidden_units_search():
    """
    Verify the hidden units search process for all datasets.
    """
    print("="*70)
    print("HIDDEN UNITS SEARCH VERIFICATION")
    print("="*70)
    
    results = []
    
    for dataset_name, loader in DATASET_LOADERS.items():
        print(f"\n{'='*70}")
        print(f"Testing: {dataset_name}")
        print(f"{'='*70}")
        
        try:
            info = DATASET_INFO[dataset_name]
            result = find_optimal_hidden_units(
                dataset_name=dataset_name,
                loader=loader,
                task=info["task"],
                output_dim=info["output_dim"],
                is_small=info["is_small"]
            )
            
            print(f"\n✓ {dataset_name} processed successfully!")
            print(f"  Optimal hidden units: {result['optimal_hidden_units']}")
            print(f"  Optimal validation loss: {result['optimal_val_loss']:.6f}")
            print(f"  Results saved to: {RESULTS_DIR / f'{dataset_name}_hidden_units.csv'}")
            
            results.append((dataset_name, "PASS", result["optimal_hidden_units"]))
            
        except Exception as e:
            print(f"\n✗ {dataset_name} FAILED")
            print(f"  ERROR: {str(e)}")
            import traceback
            traceback.print_exc()
            results.append((dataset_name, "FAIL", None))
    
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    
    for name, status, optimal_units in results:
        status_symbol = "✓" if status == "PASS" else "✗"
        print(f"{status_symbol} {name:25s} - {status}")
        if status == "PASS":
            print(f"  {'':27s} Optimal hidden units: {optimal_units}")
    
    print("="*70)
    
    passed = sum(1 for _, status, _ in results if status == "PASS")
    total = len(results)
    print(f"\nPassed: {passed}/{total}")
    
    if passed == total:
        print("✓ All hidden units searches completed successfully!")
    else:
        print("✗ Some searches need fixing")
    
    print("="*70)
    
    # Update architectures.yaml with optimal hidden units
    if passed == total:
        with open(CONFIG_DIR / "architectures.yaml", "r") as f:
            config = yaml.safe_load(f)
        
        for name, _, optimal_units in results:
            config["optimal_hidden_units"][name] = optimal_units
        
        with open(CONFIG_DIR / "architectures.yaml", "w") as f:
            yaml.safe_dump(config, f)
        print(f"Updated {CONFIG_DIR / 'architectures.yaml'} with optimal hidden units")

if __name__ == "__main__":
    print("\n" + "="*70)
    print("CS441 Assignment 3 - Hidden Units Search")
    print("="*70 + "\n")
    
    verify_hidden_units_search()