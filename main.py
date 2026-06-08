import os
import matplotlib.pyplot as plt
import seaborn as sns
from src.data_loader import load_and_validate_data
from src.descriptive_stats import compute_academic_metrics, run_sampling_simulation
from src.modeling import analyze_correlation, fit_linear_regression

def main():
    # Paths
    data_path = os.path.join("data", "enhanced_student_dataset_.csv")
    
    # 1. Load Data
    df = load_and_validate_data(data_path)
    
    # 2. Statistical Analysis
    metrics = compute_academic_metrics(df)
    print(f"\n--- Statistical Summary ---")
    print(f"Mean GPA: {metrics['gpa']['mean']:.2f} (CV: {metrics['gpa']['cv']:.2f})")
    print(f"Mean Weekly Study Hours: {metrics['study_hours']['mean']:.2f}")
    print(f"Most Common Study Location: {metrics['modes']['study_location']}")
    
    # 3. Correlation & Regression
    p_corr, s_corr = analyze_correlation(df, 'study ( hrs weekly)', 'gpa')
    intercept, slope, model = fit_linear_regression(df, 'study ( hrs weekly)', 'gpa')
    print(f"\n--- Modeling ---")
    print(f"Pearson Corr: {p_corr:.2f} | Spearman Corr: {s_corr:.2f}")
    print(f"Regression Line: GPA = {intercept:.2f} + ({slope:.2f} * Study Hours)")

    # 4. Generate & Save a Sample Plot (demonstrating clean visualization pipeline)
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x='study ( hrs weekly)', y='gpa', data=df, label='Actual Data', alpha=0.6)
    plt.plot(df['study ( hrs weekly)'], model.predict(df[['study ( hrs weekly)']]), color='red', label='Regression Line')
    plt.title('Academic Performance vs Study Commitment')
    plt.xlabel('Study Hours per Week')
    plt.ylabel('GPA')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    
    os.makedirs("outputs", exist_ok=True)
    plt.savefig("outputs/gpa_vs_study_hours.png", dpi=300)
    print("\nProcessing complete. Key regression plot saved to 'outputs/' directory.")

if __name__ == "__main__":
    main()