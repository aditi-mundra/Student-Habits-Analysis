# Impact of Student Habits on Academic Performance

An exploratory data science and statistical modeling pipeline investigating how lifestyle choices—ranging from weekly study hours to sleep and attendance patterns—influence undergraduate GPA outcomes.

## 📖 The Story Behind the Project

This project started during a late-night study session mid-semester. Looking around the university campus library, I noticed a stark contrast in student approaches: some peers pulled consecutive all-nighters fueled by caffeine, others relied strictly on structured study groups, and a few seemed to balance high GPAs effortlessly alongside sports and active social lives. 

As a student developer learning Python, I wanted to move past arbitrary intuition and let the data speak. I compiled and enhanced an academic behavior dataset to mathematically test the conventional wisdom surrounding academic success. Is sleep truly sacrificed for high marks? Does raw study duration trump attendance? 

What started as a simple curiosity became my sandbox for mastering statistical moments, testing the Central Limit Theorem through empirical simulation, and building predictive models.

## 🚀 Key Features & Statistical Methods

- **Data Validation & Integrity Checks:** Automated profiling for missing records and data type anomalies using `pandas`.
- **Higher-Order Statistical Moments:** Evaluated distributions beyond the mean and variance, exploring the **Skewness** (3rd moment) and **Kurtosis** (4th moment) of student performance.
- **Central Limit Theorem (CLT) Simulation:** Created a simulation generating 1,000 bootstrap samples to plot the sampling distribution of the mean, visually validating asymptotic normality.
- **Predictive Modeling:** Built and evaluated a bivariate `Scikit-Learn` linear regression pipeline mapping baseline study time to GPA trajectories, supported by non-linear rank correlations (Spearman's $\rho$).

## 📁 Repository Structure

```text
├── data/               # Raw dataset storage
├── src/                # Modular application source code
│   ├── data_loader.py  # Validation pipelines
│   ├── descriptive.py # Advanced metrics and CLT simulations
│   └── modeling.py    # Regression & correlation engines
├── outputs/            # Generated analytical plots and figures
├── main.py             # Pipeline execution entry point
└── requirements.txt    # Application dependencies
```
## 📊 Dataset Note & Standalone Execution
Because the original historical dataset is archived, this repository features an **automatic synthetic data fallback engine** located in `src/data_loader.py`. 

If the script does not detect the raw CSV file on execution, it autonomously simulates a matching dataset utilizing randomized normal and uniform distributions with intrinsic variables constraints. **This means the entire pipeline can be cloned and executed immediately with zero setup.**

## 📊 Sample Insight Highlight
Through the implementation of this statistical pipeline, the script yields foundational comparative metrics, such as evaluating structural trends between linear relationships (Pearson) and non-linear monotonic associations (Spearman) to determine if academic returns begin diminishing past a certain weekly hour threshold.