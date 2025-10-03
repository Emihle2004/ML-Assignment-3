import json
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    mean_squared_error, mean_absolute_error, r2_score
)
from scipy.stats import friedmanchisquare, rankdata
from math import sqrt
from itertools import combinations

# ============================================================
# Save / Load Results
# ============================================================
def save_results(results_dict, filepath):
    """Save results to JSON file."""
    with open(filepath, "w") as f:
        json.dump(results_dict, f, indent=4)


def load_results(filepath):
    """Load results from JSON file."""
    with open(filepath, "r") as f:
        return json.load(f)


# ============================================================
# Metrics
# ============================================================
def compute_metrics(y_true, y_pred, problem_type="classification"):
    """
    Compute metrics for classification or regression tasks.
    """
    metrics = {}

    if problem_type == "classification":
        # Convert probabilities → labels
        if y_pred.ndim > 1 and y_pred.shape[1] > 1:
            y_pred_labels = np.argmax(y_pred, axis=1)
        else:
            y_pred_labels = (y_pred > 0.5).astype(int)

        y_true_labels = np.argmax(y_true, axis=1) if y_true.ndim > 1 else y_true

        metrics["accuracy"] = accuracy_score(y_true_labels, y_pred_labels)
        metrics["precision"] = precision_score(y_true_labels, y_pred_labels, average="weighted", zero_division=0)
        metrics["recall"] = recall_score(y_true_labels, y_pred_labels, average="weighted", zero_division=0)
        metrics["f1"] = f1_score(y_true_labels, y_pred_labels, average="weighted", zero_division=0)

    else:  # regression
        mse_val = mean_squared_error(y_true, y_pred)
        metrics["mse"] = mse_val
        metrics["rmse"] = np.sqrt(mse_val)
        metrics["mae"] = mean_absolute_error(y_true, y_pred)
        metrics["r2"] = r2_score(y_true, y_pred)

    return metrics


# ============================================================
# Statistical Comparison
# ============================================================
def statistical_comparison(results_list, alpha=0.05):
    """
    Perform Friedman test and optional Nemenyi post-hoc test.
    
    Args:
        results_list: list of lists with scores [method][dataset]
        alpha: significance level
    """
    scores = np.array(results_list)
    n_methods, n_datasets = scores.shape

    # Friedman test
    stat, p_val = friedmanchisquare(*scores.T)

    # Compute ranks (higher score = better)
    ranks = np.array([rankdata(-scores[:, d]) for d in range(n_datasets)])
    avg_ranks = np.mean(ranks, axis=0)

    result = {
        "friedman_stat": stat,
        "p_value": p_val,
        "avg_ranks": avg_ranks.tolist()
    }

    # If significant, run Nemenyi post-hoc test
    if p_val < alpha:
        q_alpha = 2.569  # for alpha=0.05, large samples (Nemenyi critical value)
        cd = q_alpha * sqrt(n_methods * (n_methods + 1) / (6.0 * n_datasets))

        significant_pairs = []
        for i, j in combinations(range(n_methods), 2):
            if abs(avg_ranks[i] - avg_ranks[j]) > cd:
                significant_pairs.append((i, j))

        result["nemenyi_cd"] = cd
        result["nemenyi_significant_pairs"] = significant_pairs

    return result
