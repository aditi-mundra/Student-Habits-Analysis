import pandas as pd
import numpy as np
from scipy.stats import moment

def compute_academic_metrics(df: pd.DataFrame) -> dict:
    """Computes comprehensive summary statistics and statistical moments for core variables."""
    metrics = {
        "gpa": {
            "mean": df['gpa'].mean(),
            "median": df['gpa'].median(),
            "variance": df['gpa'].var(),
            "std_dev": df['gpa'].std(),
            "skewness": df['gpa'].skew(),
            "kurtosis": df['gpa'].kurtosis(),
            "moments": [moment(df['gpa'], moment=i) for i in [2, 3, 4]]
        },
        "study_hours": {
            "mean": df['study ( hrs weekly)'].mean(),
            "median": df['study ( hrs weekly)'].median(),
            "variance": df['study ( hrs weekly)'].var(),
            "std_dev": df['study ( hrs weekly)'].std(),
        },
        "modes": {
            "study_location": df['study_location'].mode()[0] if 'study_location' in df.columns else None,
            "group_participation": df['study_group_participation'].mode()[0] if 'study_group_participation' in df.columns else None
        }
    }
    
    # Calculate Coefficient of Variation (CV = std / mean)
    metrics["gpa"]["cv"] = metrics["gpa"]["std_dev"] / metrics["gpa"]["mean"]
    metrics["study_hours"]["cv"] = metrics["study_hours"]["std_dev"] / metrics["study_hours"]["mean"]
    
    return metrics

def run_sampling_simulation(df: pd.DataFrame, target_col: str, n_samples: int = 1000, sample_size: int = 50):
    """Simulates a sampling distribution to demonstrate the Central Limit Theorem."""
    sample_means = [df[target_col].sample(n=sample_size).mean() for _ in range(n_samples)]
    return np.mean(sample_means), np.std(sample_means), sample_means