import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path
import os
import numpy as np

# Project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results" / "final_results"
OUTPUT_DIR = PROJECT_ROOT / "results" / "report_tables"
CONFIG_DIR = PROJECT_ROOT / "configs"

# Ensure output directory exists
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Dataset names
DATASETS = ["iris", "breast_cancer", "creditcard", "housing", "concrete", "bike"]

# Dataset metadata
DATASET_INFO = {
    "iris": {"task": "classification", "metric": "accuracy", "is_small": True},
    "breast_cancer": {"task": "classification", "metric": "accuracy", "is_small": True},
    "creditcard": {"task": "classification", "metric": "f1_score", "is_small": False},
    "housing": {"task": "regression", "metric": "rmse", "is_small": True},
    "concrete": {"task": "regression", "metric": "rmse", "is_small": True},
    "bike": {"task": "regression", "metric": "rmse", "is_small": False}
}

def generate_summary_table():
    """
    Generate a summary table of optimizer performance across all datasets.
    """
    summary_data = []
    
    for dataset in DATASETS:
        try:
            # Load results
            df = pd.read_csv(RESULTS_DIR / f"{dataset}_final_results.csv")
            metric = DATASET_INFO[dataset]["metric"]
            task = DATASET_INFO[dataset]["task"]
            
            for _, row in df.iterrows():
                params = {k: v for k, v in row.items() if k not in ["optimizer", "metric", "avg_score", "std_score"]}
                summary_data.append({
                    "Dataset": dataset.capitalize(),
                    "Task": task.capitalize(),
                    "Optimizer": row["optimizer"],
                    "Metric": metric.upper(),
                    "Average Score": f"{row['avg_score']:.4f}",
                    "Std Score": f"{row['std_score']:.4f}" if row["std_score"] > 0 else "N/A",
                    "Parameters": ", ".join([f"{k}: {v}" for k, v in params.items()])
                })
        except Exception as e:
            print(f"Error processing {dataset}: {str(e)}")
    
    # Create DataFrame
    summary_df = pd.DataFrame(summary_data)
    
    # Save to CSV
    summary_df.to_csv(OUTPUT_DIR / "summary_table.csv", index=False)
    
    # Save to LaTeX
    with open(OUTPUT_DIR / "summary_table.tex", "w") as f:
        f.write("\\begin{tabular}{llclrrl}\n")
        f.write("\\hline\n")
        f.write("Dataset & Task & Optimizer & Metric & Avg Score & Std Score & Parameters \\\\\n")
        f.write("\\hline\n")
        for _, row in summary_df.iterrows():
            f.write(f"{row['Dataset']} & {row['Task']} & {row['Optimizer']} & {row['Metric']} & "
                    f"{row['Average Score']} & {row['Std Score']} & {row['Parameters']} \\\\\n")
        f.write("\\hline\n")
        f.write("\\end{tabular}\n")
    
    return summary_df

def generate_statistical_table():
    """
    Generate a table of statistical test results.
    """
    try:
        stat_df = pd.read_csv(RESULTS_DIR / "statistical_tests.csv")
        
        # Format p-values to scientific notation
        stat_df["p_value"] = stat_df["p_value"].apply(lambda x: f"{x:.2e}")
        stat_df["statistic"] = stat_df["statistic"].apply(lambda x: f"{x:.2f}")
        
        # Save to CSV
        stat_df.to_csv(OUTPUT_DIR / "statistical_tests_table.csv", index=False)
        
        # Save to LaTeX
        with open(OUTPUT_DIR / "statistical_tests_table.tex", "w") as f:
            f.write("\\begin{tabular}{lrr}\n")
            f.write("\\hline\n")
            f.write("Test & Statistic & P-value \\\\\n")
            f.write("\\hline\n")
            for _, row in stat_df.iterrows():
                f.write(f"{row['test']} & {row['statistic']} & {row['p_value']} \\\\\n")
            f.write("\\hline\n")
            f.write("\\end{tabular}\n")
        
        return stat_df
    except Exception as e:
        print(f"Error processing statistical tests: {str(e)}")
        return None

def generate_performance_bar_plot(summary_df):
    """
    Generate a bar plot comparing optimizer performance across datasets.
    """
    plt.figure(figsize=(10, 6))
    # Convert Average Score to float for plotting
    summary_df["Average Score"] = summary_df["Average Score"].astype(float)
    sns.barplot(data=summary_df, x="Dataset", y="Average Score", hue="Optimizer")
    plt.title("Optimizer Performance Comparison")
    plt.xticks(rotation=45)
    plt.ylabel("Score (Accuracy/F1 Score for Classification, RMSE for Regression)")
    plt.legend(title="Optimizer")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "optimizer_performance_bar.png", dpi=300)
    plt.close()

def generate_box_plot():
    """
    Generate a box plot of performance variability for small datasets.
    """
    small_datasets = [d for d in DATASETS if DATASET_INFO[d]["is_small"]]
    box_data = []
    
    for dataset in small_datasets:
        try:
            df = pd.read_csv(RESULTS_DIR / f"{dataset}_final_results.csv")
            metric = DATASET_INFO[dataset]["metric"]
            for _, row in df.iterrows():
                box_data.append({
                    "Dataset": dataset.capitalize(),
                    "Optimizer": row["optimizer"],
                    "Score": row["avg_score"],
                    "Metric": metric.upper()
                })
        except Exception as e:
            print(f"Error processing {dataset} for box plot: {str(e)}")
    
    box_df = pd.DataFrame(box_data)
    
    plt.figure(figsize=(10, 6))
    sns.boxplot(data=box_df, x="Dataset", y="Score", hue="Optimizer")
    plt.title("Performance Variability for Small Datasets")
    plt.xticks(rotation=45)
    plt.ylabel("Score (Accuracy for Classification, RMSE for Regression)")
    plt.legend(title="Optimizer")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "performance_variability_box.png", dpi=300)
    plt.close()

def generate_statistical_pvalue_plot():
    """
    Generate a bar plot of p-values from statistical tests.
    """
    try:
        stat_df = pd.read_csv(RESULTS_DIR / "statistical_tests.csv")
        stat_df["p_value"] = stat_df["p_value"].astype(float)
        
        plt.figure(figsize=(8, 5))
        sns.barplot(data=stat_df, x="test", y="p_value")
        plt.axhline(y=0.05, color='r', linestyle='--', label='Significance Threshold (0.05)')
        plt.title("P-Values from Statistical Tests")
        plt.xticks(rotation=45)
        plt.ylabel("P-Value")
        plt.legend()
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "statistical_pvalues.png", dpi=300)
        plt.close()
    except Exception as e:
        print(f"Error generating p-value plot: {str(e)}")

def verify_report_tables():
    """
    Verify the generation of report tables and visualizations.
    """
    print("="*70)
    print("REPORT TABLES AND VISUALIZATIONS VERIFICATION")
    print("="*70)
    
    # Generate summary table
    print("\nGenerating summary table...")
    try:
        summary_df = generate_summary_table()
        print(f"✓ Summary table generated successfully!")
        print(f"  Saved to: {OUTPUT_DIR / 'summary_table.csv'}")
        print(f"  Saved to: {OUTPUT_DIR / 'summary_table.tex'}")
    except Exception as e:
        print(f"✗ Summary table generation failed: {str(e)}")
        import traceback
        traceback.print_exc()
    
    # Generate statistical table
    print("\nGenerating statistical tests table...")
    try:
        stat_df = generate_statistical_table()
        if stat_df is not None:
            print(f"✓ Statistical tests table generated successfully!")
            print(f"  Saved to: {OUTPUT_DIR / 'statistical_tests_table.csv'}")
            print(f"  Saved to: {OUTPUT_DIR / 'statistical_tests_table.tex'}")
        else:
            print("✗ Statistical tests table generation failed")
    except Exception as e:
        print(f"✗ Statistical tests table generation failed: {str(e)}")
        import traceback
        traceback.print_exc()
    
    # Generate performance bar plot
    print("\nGenerating performance bar plot...")
    try:
        generate_performance_bar_plot(summary_df)
        print(f"✓ Performance bar plot generated successfully!")
        print(f"  Saved to: {OUTPUT_DIR / 'optimizer_performance_bar.png'}")
    except Exception as e:
        print(f"✗ Performance bar plot generation failed: {str(e)}")
        import traceback
        traceback.print_exc()
    
    # Generate box plot for small datasets
    print("\nGenerating performance variability box plot...")
    try:
        generate_box_plot()
        print(f"✓ Performance variability box plot generated successfully!")
        print(f"  Saved to: {OUTPUT_DIR / 'performance_variability_box.png'}")
    except Exception as e:
        print(f"✗ Performance variability box plot generation failed: {str(e)}")
        import traceback
        traceback.print_exc()
    
    # Generate statistical p-value plot
    print("\nGenerating statistical p-value plot...")
    try:
        generate_statistical_pvalue_plot()
        print(f"✓ Statistical p-value plot generated successfully!")
        print(f"  Saved to: {OUTPUT_DIR / 'statistical_pvalues.png'}")
    except Exception as e:
        print(f"✗ Statistical p-value plot generation failed: {str(e)}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    
    print("\nVerification complete!")

if __name__ == "__main__":
    print("\n" + "="*70)
    print("CS441 Assignment 3 - Report Tables and Visualizations Generation")
    print("="*70 + "\n")
    
    verify_report_tables()