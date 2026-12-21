# -*- coding: utf-8 -*-
"""
Created on Sat Oct 17 22:26:48 2026

@author: DELL
"""

# BUSINESS UNDERSTANDING

'''
Business problem: Heart disease is a leading cause of death.
 Early detection makes treatment easier and cheaper. 
 Can we predict whether a patient has
 heart disease from basic medical test results?

Business objectives:

Detect heart disease early.
Identify the key risk factors (e.g. chest pain type, max 
heart rate, ST depression, exercise-induced angina).
Flag high-risk patients so doctors can prioritise them.

Stakeholders: doctors and cardiologists, hospitals, health 
insurers, public health departments, patients.

Data mining goal: binary classification (disease / no disease) 
using 13 clinical features (age, sex, cp, trestbps, chol, 
fbs, restecg, thalach, exang, oldpeak, slope, ca, thal).

Success criteria:

High recall, because missing a sick patient is costly.
Also check accuracy, precision, F1 and ROC-AUC.
The model should be easy to explain (e.g. Logistic Regression or a decision tree).

'''

# ============================================================
# EDA on Heart Disease dataset (heart_disease.csv)
# Goal: find which factors are linked with heart disease
# ============================================================

# 1. IMPORT LIBRARIES
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

sns.set_theme(style="whitegrid")
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)

# 2. LOAD DATA
df = pd.read_csv("heart disease.csv")
print("Dataset shape:", df.shape)
print("\nFirst 5 rows:\n", df.head())

# 3. DATA QUALITY
print("\nMissing values:\n", df.isnull().sum())
print("\nDuplicate rows:", df.duplicated().sum())
df = df.drop_duplicates().copy()

# 4. CREATE TARGET
# Common UCI-style datasets use target=1 for disease and target=0 for no disease.
# Verify the target coding in your CSV before using this line.
df["Disease"] = df["target"]  # 1 = disease, 0 = no disease

# 5. DEFINE NUMERIC AND CATEGORICAL COLUMNS
num_cols = ["age", "trestbps", "chol", "thalach", "oldpeak"]
cat_cols = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
'''
 trestbps =	Resting Blood Pressure
chol =	Cholesterol
fbs	 =  Fasting Blood Sugar
restecg	= Resting ECG Results
thalach	 = Maximum Heart Rate
exang =	Exercise-Induced Angina
oldpeak	ST = Depression
slope	ST = Segment Slope
ca	= Major Vessels by Fluoroscopy
thal =	Thalassemia Test Result
target	= Original Target Label

'''

# 6. TARGET BALANCE
print("\nDisease counts (0 = no disease, 1 = disease):\n",
      df["Disease"].value_counts().sort_index())

sns.countplot(data=df, x="Disease", hue="Disease",
              palette=["#8da0cb", "#fc8d62"], legend=False)
plt.title("Disease Count (0 = No Disease, 1 = Disease)")
plt.tight_layout()
plt.show()
'''
Inference: Inference: The dataset contains more patients
with heart disease (1) than without heart disease (0). 
This indicates a slight imbalance in the target classes.
'''

# 7. NUMERIC SUMMARY: CENTRAL TENDENCY AND SPREAD
summary = pd.DataFrame({
    "Mean": df[num_cols].mean(),
    "Median": df[num_cols].median(),
    "Mode": df[num_cols].mode().iloc[0],
    "Variance": df[num_cols].var(),  # sample variance (ddof=1)
    "Standard Deviation": df[num_cols].std(),  # sample SD (ddof=1)
    "Skewness": df[num_cols].skew(),
    "Minimum": df[num_cols].min(),
    "Maximum": df[num_cols].max()
})
print("\nNumeric Summary:\n", summary.round(2))

'''
Inference:  age (Mean = 54.42)
highest variability in cholesterol (SD = 51.75)
highest skewness in oldpeak (Skewness = 1.27).
'''
# 8. OUTLIERS USING IQR
print("\nOutlier counts (IQR method):")
for col in num_cols:
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1
    count = ((df[col] < q1 - 1.5 * iqr) |
             (df[col] > q3 + 1.5 * iqr)).sum()
    print(f"{col}: {count}")

# 9. PDF AND CDF
for col in num_cols:
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))

    # PDF 
    sns.kdeplot(data=df, x=col, fill=True, color="blue", ax=ax[0])
    ax[0].set_title(f"PDF / KDE of {col}")
    ax[0].set_ylabel("Density")

    #  CDF
    sorted_vals = np.sort(df[col].dropna())
    y_vals = np.arange(1, len(sorted_vals) + 1) / len(sorted_vals)
    ax[1].plot(sorted_vals, y_vals, marker=".", linestyle="none",
               color="green")
    ax[1].set_title(f"CDF of {col}")
    ax[1].set_xlabel(col)
    ax[1].set_ylabel("Cumulative Probability")

    plt.tight_layout()
    plt.show()
    
'''
Age: Most patients are aged 55–60 years.
Resting BP: Most values are between 120–140 mmHg.
Cholesterol: Most values are between 200–300 mg/dL, with a 
few high values.
Maximum Heart Rate: Most values are between 140–180 bpm.
Oldpeak: Most values are between 0–2, showing right-skewness.
'''

# 10. NUMERIC FEATURES VS DISEASE
fig, axes = plt.subplots(1, len(num_cols), figsize=(20, 4))
for ax, col in zip(axes, num_cols):
    sns.boxplot(data=df, x="Disease", y=col, hue="Disease",
                palette=["#8da0cb", "#fc8d62"], legend=False, ax=ax)
    ax.set_title(f"{col} vs Disease")
plt.tight_layout()
plt.show()
'''
Age: Disease group has a lower median age (52 years) 
than the no-disease group (58 years).
Resting BP: Both groups have a similar median 
(130 mmHg), with some outliers.
Cholesterol: Both groups have similar cholesterol 
levels, with a few high outliers.
Maximum Heart Rate: Disease patients show a 
higher median maximum heart rate (about 160 bpm).
Oldpeak: Disease patients have lower median oldpeak 
(about 0.2) than the no-disease group (about 1.4).
'''
print("\nNumeric means by Disease:\n",
      df.groupby("Disease")[num_cols].mean().round(2))
print("\nNumeric medians by Disease:\n",
      df.groupby("Disease")[num_cols].median().round(2))


# 11. CATEGORICAL FEATURES VS DISEASE
print("\nCategorical feature tests and disease rates:")
for col in cat_cols:
    table = pd.crosstab(df[col], df["Disease"])
    chi2, p_value, _, _ = stats.chi2_contingency(table)
    rates = df.groupby(col, observed=True)["Disease"].mean().round(2).to_dict()
    print(f"{col}: chi-square p={p_value:.3g}, disease rate={rates}")

fig, axes = plt.subplots(2, 4, figsize=(18, 8))
for ax, col in zip(axes.ravel(), cat_cols):
    rates = df.groupby(col, observed=True)["Disease"].mean().reset_index()
    sns.barplot(data=rates, x=col, y="Disease", ax=ax,
                color="#66c2a5", errorbar=None)
    ax.set_title(f"Disease Rate by {col}")
    ax.set_ylabel("Disease rate")
plt.tight_layout()
plt.show()
'''
Sex: Category 0 has a higher disease rate  than category 1 .
Chest Pain (cp): Category 1 has the highest disease rate .
Fasting Blood Sugar (fbs): Both categories show similar disease rates.
Resting ECG (restecg): Category 1 has the highest disease rate .
Exercise Angina (exang): Category 0 has a higher disease rate than category .
Slope: Category 2 has the highest disease rate.
Major Vessels (ca): Categories 0 and 4 show the highest rates .
Thal: Category 2 has the highest disease rate.
'''

# 12. CORRELATION
corr_cols = num_cols + cat_cols + ["Disease"]
corr = df[corr_cols].corr(numeric_only=True)
print("\nCorrelation with Disease:\n",
      corr["Disease"].sort_values(ascending=False).round(2))

plt.figure(figsize=(11, 8))
sns.heatmap(corr, annot=True, cmap="coolwarm", center=0, fmt=".2f")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()

'''
Inference: thalach, cp, exang, oldpeak, and ca 
show the strongest correlations with Disease in 
this dataset. These values indicate associations, 
not causation.
'''

# 13. AGE GROUP ANALYSIS
df["Age_Group"] = pd.cut(df["age"], bins=[28, 40, 50, 60, 80],
                         include_lowest=True)
print("\nDisease rate by age group:\n",
      df.groupby("Age_Group", observed=True)["Disease"]
        .agg(["mean", "count"]).round(2))

# 14. PAIRPLOT
sns.pairplot(df[num_cols + ["Disease"]], hue="Disease",
             palette=["#8da0cb", "#fc8d62"], corner=True,
             plot_kws={"alpha": 0.6, "s": 20})
plt.show()
'''
Inference: 
Positive correlation:thalach = 0.42 and cp =0.43 are positively correlated with Disease.
Negative correlation: exang = -0.44, oldpeak =-0.43, and ca = -0.41show negative correlations 
with Disease.
Weak correlation: chol= -0.08 and fbs = -0.03 have very weak correlations with Disease.
Disease and non-disease groups show differences in 
maximum heart rate (thalach) and ST depression (oldpeak).
Most patients have cholesterol levels around 200–300, while oldpeak 
is right-skewed with a few high values.
'''

