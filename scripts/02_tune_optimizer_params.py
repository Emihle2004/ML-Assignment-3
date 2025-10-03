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
from src.optimizers import SGD, SCG, LeapFrog
import pandas as pd
import os
import itertools

# Project root
CONFIG_DIR = PROJECT_ROOT / "configs"
RESULTS_DIR = PROJECT_ROOT / "results" / "hyperparameter_tuning"

# Ensure results directory exists
os.makedirs(RESULTS_DIR, exist_ok=True)

# Load configurations
with open(CONFIG_DIR / "architectures.yaml", "r") as f:
    arch_config = yaml.safe_load(f)
with open(CONFIG_DIR / "optimizers.yaml", "r") as f:
    opt_config = yaml.safe_load(f)

# Optimal hidden units
OPTIMAL_HIDDEN_UNITS = arch_config["optimal_hidden_units"]

# Optimizer search spaces
SGD_SEARCH_SPACE = opt_config["sgd"]["search_space"]
SCG_SEARCH_SPACE = opt_config["scg"]["search_space"]
LEAPFROG_SEARCH_SPACE = opt_config["leapfrog"]["search_space"]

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

def generate_param_combinations(search_space):
    """
    Generate all combinations of hyperparameters from the search space.
    
    Args:
        search_space: Dict with lists of parameter values.
    
    Returns:
        List of dicts, each containing a combination of parameters.
    """
    keys = search_space.keys()
    values = [search_space[key] for key in keys]
    combinations = [dict(zip(keys, combo)) for combo in itertools.product(*values)]
    return combinations

def tune_optimizer_params(dataset_name, loader, task, output_dim, hidden_units, is_small, random_state=42):
    """
    Tune optimizer parameters for a dataset using k-fold CV (small datasets) or validation split (large datasets).
    
    Args:
        dataset_name: Name of the dataset
        loader: Function to load and preprocess the dataset
        task: "classification" or "regression"
        output_dim: Number of output units
        hidden_units: Optimal number of hidden units
        is_small: Whether to use k-fold CV (True) or validation split (False)
        random_state: Random seed for reproducibility
    
    Returns:
        dict: Results with validation losses and optimal parameters for each optimizer
    """
    print(f"\nProcessing dataset: {dataset_name}")
    
    # Load data
    X_train, X_test, y_train, y_test = loader()
    
    results = {"SGD": [], "SCG": [], "LeapFrog": []}
    optimal_params = {}
    
    # Optimizer configurations
    optimizers = [
        ("SGD", SGD, generate_param_combinations(SGD_SEARCH_SPACE)),
        ("SCG", SCG, generate_param_combinations(SCG_SEARCH_SPACE)),
        ("LeapFrog", LeapFrog, generate_param_combinations(LEAPFROG_SEARCH_SPACE))
    ]
    
    for opt_name, opt_class, param_grid in optimizers:
        print(f"  Tuning {opt_name}")
        
        best_val_loss = float("inf")
        best_params = None
        
        for params in param_grid:
            print(f"    Testing parameters: {params}")
            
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
                        hidden_units=hidden_units,
                        output_dim=output_dim,
                        task=task
                    )
                    
                    # Train with optimizer
                    optimizer = opt_class(model, **params)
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
                    hidden_units=hidden_units,
                    output_dim=output_dim,
                    task=task
                )
                
                # Train with optimizer
                optimizer = opt_class(model, **params)
                history = optimizer.train(
                    X_tr, y_tr, X_val, y_val,
                    max_epochs=500, patience=50
                )
                
                # Record minimum validation loss
                avg_val_loss = min(history["val_loss"])
                std_val_loss = 0.0  # No std for single split
            
            results[opt_name].append({
                "params": params,
                "avg_val_loss": avg_val_loss,
                "std_val_loss": std_val_loss
            })
            
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                best_params = params
        
        optimal_params[opt_name] = {
            "params": best_params,
            "val_loss": best_val_loss
        }
    
    # Save results to CSV
    for opt_name, opt_results in results.items():
        results_df = pd.DataFrame([
            {**res["params"], "avg_val_loss": res["avg_val_loss"], "std_val_loss": res["std_val_loss"]}
            for res in opt_results
        ])
        results_df.to_csv(RESULTS_DIR / f"{dataset_name}_{opt_name}_params.csv", index=False)
    
    return {
        "dataset": dataset_name,
        "results": results,
        "optimal_params": optimal_params
    }

def verify_optimizer_tuning():
    """
    Verify the optimizer parameter tuning process for all datasets.
    """
    print("="*70)
    print("OPTIMIZER PARAMETER TUNING VERIFICATION")
    print("="*70)
    
    results = []
    
    for dataset_name, loader in DATASET_LOADERS.items():
        print(f"\n{'='*70}")
        print(f"Testing: {dataset_name}")
        print(f"{'='*70}")
        
        try:
            info = DATASET_INFO[dataset_name]
            hidden_units = OPTIMAL_HIDDEN_UNITS[dataset_name]
            result = tune_optimizer_params(
                dataset_name=dataset_name,
                loader=loader,
                task=info["task"],
                output_dim=info["output_dim"],
                hidden_units=hidden_units,
                is_small=info["is_small"]
            )
            
            print(f"\n✓ {dataset_name} processed successfully!")
            for opt_name, opt_info in result["optimal_params"].items():
                print(f"  {opt_name}:")
                print(f"    Optimal params: {opt_info['params']}")
                print(f"    Validation loss: {opt_info['val_loss']:.6f}")
            print(f"  Results saved to:")
            for opt_name in result["results"]:
                print(f"    {RESULTS_DIR / f'{dataset_name}_{opt_name}_params.csv'}")
            
            results.append((dataset_name, "PASS", result["optimal_params"]))
            
        except Exception as e:
            print(f"\n✗ {dataset_name} FAILED")
            print(f"  ERROR: {str(e)}")
            import traceback
            traceback.print_exc()
            results.append((dataset_name, "FAIL", None))
    
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    
    for name, status, optimal_params in results:
        status_symbol = "✓" if status == "PASS" else "✗"
        print(f"{status_symbol} {name:25s} - {status}")
        if status == "PASS":
            print(f"  {'':27s} Optimal parameters:")
            for opt_name, opt_info in optimal_params.items():
                print(f"  {'':27s} {opt_name}: {opt_info['params']}")
    
    print("="*70)
    
    passed = sum(1 for _, status, _ in results if status == "PASS")
    total = len(results)
    print(f"\nPassed: {passed}/{total}")
    
    if passed == total:
        print("✓ All optimizer parameter tuning completed successfully!")
        # Update optimizers.yaml with optimal parameters
        with open(CONFIG_DIR / "optimizers.yaml", "r") as f:
            config = yaml.safe_load(f)
        
        for name, _, optimal_params in results:
            for opt_name, opt_info in optimal_params.items():
                config[opt_name.lower()]["optimal_params"][name] = opt_info["params"]
        
        with open(CONFIG_DIR / "optimizers.yaml", "w") as f:
            yaml.safe_dump(config, f)
        print(f"Updated {CONFIG_DIR / 'optimizers.yaml'} with optimal parameters")
    else:
        print("✗ Some tuning processes need fixing")
    
    print("="*70)

if __name__ == "__main__":
    print("\n" + "="*70)
    print("CS441 Assignment 3 - Optimizer Parameter Tuning")
    print("="*70 + "\n")
    
    verify_optimizer_tuning()