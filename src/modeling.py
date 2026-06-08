import pandas as pd
from sklearn.linear_model import LinearRegression
from scipy.stats import spearmanr

def analyze_correlation(df: pd.DataFrame, col1: str, col2: str) -> tuple:
    """Calculates both linear (Pearson) and rank-based (Spearman) correlation coefficients."""
    pearson = df[col1].corr(df[col2])
    spearman, _ = spearmanr(df[col1], df[col2])
    return pearson, spearman

def fit_linear_regression(df: pd.DataFrame, feature: str, target: str) -> tuple:
    """Fits a simple linear regression model and returns the intercept and slope."""
    X = df[[feature]]
    y = df[target]
    
    model = LinearRegression()
    model.fit(X, y)
    
    return model.intercept_, model.coef_[0], model