import sys
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
import os
from sklearn.model_selection import KFold, train_test_split
from scipy.stats import friedmanchisquare, wilcoxon
from src.preprocessing import (
    load_iris, load_breast_cancer, load_creditcard,
    load_housing, load_concrete, load_bike_sharing
)
from src.models import NeuralNetwork
from src.optimizers import SGD, SCG, LeapFrog

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

# Directories
CONFIG_DIR = PROJECT_ROOT / "configs"
RESULTS_DIR = PROJECT_ROOT / "results" / "final_results"

# Ensure results directory exists
os.makedirs(RESULTS_DIR, exist_ok=True)

# Load configurations
with open(CONFIG_DIR / "architectures.yaml", "r") as f:
    arch_config = yaml.safe_load(f)
with open(CONFIG_DIR / "optimizers.yaml", "r") as f:
    opt_config = yaml.safe_load(f)

# Optimal hidden units and parameters
OPTIMAL_HIDDEN_UNITS = arch_config["optimal_hidden_units"]
OPTIMAL_PARAMS = {
    "sgd": opt_config["sgd"]["optimal_params"],
    "scg": opt_config["scg"]["optimal_params"],
    "leapfrog": opt_config["leapfrog"]["optimal_params"]
}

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
    "iris": {"task": "classification", "output_dim": 3, "is_small": True, "metric": "accuracy"},
    "breast_cancer": {"task": "classification", "output_dim": 1, "is_small": True, "metric": "accuracy"},
    "creditcard": {"task": "classification", "output_dim": 1, "is_small": False, "metric": "f1_score"},
    "housing": {"task": "regression", "output_dim": 1, "is_small": True, "metric": "rmse"},
    "concrete": {"task": "regression", "output_dim": 1, "is_small": True, "metric": "rmse"},
    "bike": {"task": "regression", "output_dim": 1, "is_small": False, "metric": "rmse"}
}

# Performance metrics
def accuracy(y_true, y_pred):
    if y_true.shape[1] > 1:  # Multi-class
        y_true = np.argmax(y_true, axis=1)
        y_pred = np.argmax(y_pred, axis=1)
    else:  # Binary
        y_pred = (y_pred > 0.5).astype(int).flatten()
        y_true = y_true.flatten()
    return np.mean(y_true == y_pred)

def f1_score(y_true, y_pred):
    y_pred = (y_pred > 0.5).astype(int).flatten()
    y_true = y_true.flatten()
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    precision = tp / (tp + fp + 1e-12)
    recall = tp / (tp + fn + 1e-12)
    return 2 * (precision * recall) / (precision + recall + 1e-12)

def rmse(y_true, y_pred):
    return np.sqrt(np.mean((y_true - y_pred) ** 2))

METRICS = {
    "accuracy": accuracy,
    "f1_score": f1_score,
    "rmse": rmse
}

def evaluate_model(dataset_name, loader, task, output_dim, hidden_units, is_small, random_state=42):
    """
    Evaluate optimizers on a dataset using optimal parameters.
    
    Args:
        dataset_name: Name of the dataset
        loader: Function to load and preprocess the dataset
        task: "classification" or "regression"
        output_dim: Number of output units
        hidden_units: Optimal number of hidden units
        is_small: Whether to use k-fold CV (True) or validation split (False)
        random_state: Random seed for reproducibility
    
    Returns:
        dict: Results with performance metrics for each optimizer
    """
    print(f"\nProcessing dataset: {dataset_name}")
    
    # Load data
    X_train, X_test, y_train, y_test = loader()
    
    results = {"SGD": [], "SCG": [], "LeapFrog": []}
    metric_name = DATASET_INFO[dataset_name]["metric"]
    metric_func = METRICS[metric_name]
    
    optimizers = [
        ("SGD", SGD, OPTIMAL_PARAMS["sgd"][dataset_name]),
        ("SCG", SCG, OPTIMAL_PARAMS["scg"][dataset_name]),
        ("LeapFrog", LeapFrog, OPTIMAL_PARAMS["leapfrog"][dataset_name])
    ]
    
    for opt_name, opt_class, params in optimizers:
        print(f"  Evaluating {opt_name}")
        
        if is_small:
            # K-fold cross-validation for small datasets
            kf = KFold(n_splits=5, shuffle=True, random_state=random_state)
            metric_scores = []
            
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
                
                # Train with optimizer
                optimizer = opt_class(model, **params)
                history = optimizer.train(
                    X_tr, y_tr, X_val, y_val,
                    max_epochs=500, patience=50
                )
                
                # Evaluate on test set
                y_pred = model.forward(X_test)
                score = metric_func(y_test, y_pred)
                metric_scores.append(score)
            
            # Average and std of metric
            avg_score = np.mean(metric_scores)
            std_score = np.std(metric_scores)
        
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
            
            # Train with optimizer
            optimizer = opt_class(model, **params)
            history = optimizer.train(
                X_tr, y_tr, X_val, y_val,
                max_epochs=500, patience=50
            )
            
            # Evaluate on test set
            y_pred = model.forward(X_test)
            avg_score = metric_func(y_test, y_pred)
            std_score = 0.0  # No std for single split
        
        results[opt_name] = {
            "avg_score": avg_score,
            "std_score": std_score,
            "params": params
        }
    
    # Save results to CSV
    results_df = pd.DataFrame([
        {
            "optimizer": opt_name,
            "metric": metric_name,
            "avg_score": res["avg_score"],
            "std_score": res["std_score"],
            **res["params"]
        }
        for opt_name, res in results.items()
    ])
    results_df.to_csv(RESULTS_DIR / f"{dataset_name}_final_results.csv", index=False)
    
    return {
        "dataset": dataset_name,
        "results": results,
        "metric": metric_name
    }

def perform_statistical_tests(results_all):
    """
    Perform statistical tests to compare optimizer performance.
    
    Args:
        results_all: List of dicts containing results for each dataset
    
    Returns:
        dict: Statistical test results
    """
    print("\nPerforming statistical tests")
    
    stat_results = {}
    
    # Collect scores for each optimizer across datasets
    sgd_scores = []
    scg_scores = []
    leapfrog_scores = []
    dataset_names = []
    
    for res in results_all:
        dataset = res["dataset"]
        dataset_names.append(dataset)
        metric = res["metric"]
        factor = -1 if metric in ["accuracy", "f1_score"] else 1  # Minimize for accuracy/f1, maximize for rmse
        
        sgd_scores.append(factor * res["results"]["SGD"]["avg_score"])
        scg_scores.append(factor * res["results"]["SCG"]["avg_score"])
        leapfrog_scores.append(factor * res["results"]["LeapFrog"]["avg_score"])
    
    # Friedman test
    stat, p_value = friedmanchisquare(sgd_scores, scg_scores, leapfrog_scores)
    stat_results["friedman"] = {"statistic": stat, "p_value": p_value}
    
    # Wilcoxon signed-rank tests (pairwise comparisons)
    wilcoxon_results = {}
    pairs = [("SGD vs SCG", sgd_scores, scg_scores),
             ("SGD vs LeapFrog", sgd_scores, leapfrog_scores),
             ("SCG vs LeapFrog", scg_scores, leapfrog_scores)]
    
    for pair_name, scores1, scores2 in pairs:
        stat, p_value = wilcoxon(scores1, scores2)
        wilcoxon_results[pair_name] = {"statistic": stat, "p_value": p_value}
    
    stat_results["wilcoxon"] = wilcoxon_results
    
    # Save statistical test results
    stat_df = pd.DataFrame([
        {"test": "Friedman", "statistic": stat_results["friedman"]["statistic"], "p_value": stat_results["friedman"]["p_value"]}
    ])
    for pair_name, res in stat_results["wilcoxon"].items():
        stat_df = pd.concat([stat_df, pd.DataFrame([{
            "test": pair_name,
            "statistic": res["statistic"],
            "p_value": res["p_value"]
        }])], ignore_index=True)
    
    stat_df.to_csv(RESULTS_DIR / "statistical_tests.csv", index=False)
    
    return stat_results

def verify_final_comparison():
    """
    Verify the final comparison process for all datasets.
    """
    print("="*70)
    print("FINAL COMPARISON VERIFICATION")
    print("="*70)
    
    results_all = []
    
    for dataset_name, loader in DATASET_LOADERS.items():
        print(f"\n{'='*70}")
        print(f"Testing: {dataset_name}")
        print(f"{'='*70}")
        
        try:
            info = DATASET_INFO[dataset_name]
            hidden_units = OPTIMAL_HIDDEN_UNITS[dataset_name]
            result = evaluate_model(
                dataset_name=dataset_name,
                loader=loader,
                task=info["task"],
                output_dim=info["output_dim"],
                hidden_units=hidden_units,
                is_small=info["is_small"]
            )
            
            print(f"\n✓ {dataset_name} processed successfully!")
            print(f"  Metric: {result['metric']}")
            for opt_name, opt_info in result["results"].items():
                print(f"  {opt_name}:")
                print(f"    Avg {result['metric']}: {opt_info['avg_score']:.6f}")
                print(f"    Std {result['metric']}: {opt_info['std_score']:.6f}")
                print(f"    Parameters: {opt_info['params']}")
            print(f"  Results saved to: {RESULTS_DIR / f'{dataset_name}_final_results.csv'}")
            
            results_all.append(result)
            
        except Exception as e:
            print(f"\n✗ {dataset_name} FAILED")
            print(f"  ERROR: {str(e)}")
            import traceback
            traceback.print_exc()
    
    # Perform statistical tests
    stat_results = perform_statistical_tests(results_all)
    
    print("\n" + "="*70)
    print("STATISTICAL TEST RESULTS")
    print("="*70)
    print(f"Friedman Test: statistic={stat_results['friedman']['statistic']:.3f}, p-value={stat_results['friedman']['p_value']:.3e}")
    for pair_name, res in stat_results["wilcoxon"].items():
        print(f"Wilcoxon {pair_name}: statistic={res['statistic']:.3f}, p-value={res['p_value']:.3e}")
    print(f"Results saved to: {RESULTS_DIR / 'statistical_tests.csv'}")
    
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    
    passed = len(results_all)
    total = len(DATASET_LOADERS)
    print(f"\nPassed: {passed}/{total}")
    
    if passed == total:
        print("✓ All final comparisons completed successfully!")
    else:
        print("✗ Some comparisons need fixing")
    
    print("="*70)

if __name__ == "__main__":
    print("\n" + "="*70)
    print("CS441 Assignment 3 - Final Optimizer Comparison")
    print("="*70 + "\n")
    
    verify_final_comparison()