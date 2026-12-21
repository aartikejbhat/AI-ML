# ============================================================
# EDA + PDF/CDF on Advertising dataset
# Goal: understand which users click on an ad
# ============================================================

# ---------- 1. IMPORTS ----------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

sns.set_theme(style="whitegrid")

# ---------- 2. LOAD & CLEAN COLUMN NAMES ----------
df = pd.read_csv("advertising.csv")
df.columns = ["Time_on_Site", "Age", "Area_Income", "Internet_Usage",
              "Ad_Topic", "City", "Male", "Country", "Timestamp", "Clicked"]
num_cols = ["Time_on_Site", "Age", "Area_Income", "Internet_Usage"]

# ---------- 3. BASIC CHECKS ----------
print("Shape:", df.shape)
print("\nMissing values:\n", df.isnull().sum())
print("\nDuplicates:", df.duplicated().sum())
print("\nTarget balance:\n", df["Clicked"].value_counts())
print("\nSummary:\n", df[num_cols].describe().round(2))
print("\nSkewness:\n", df[num_cols].skew().round(3))

# ---------- 4. OUTLIERS (IQR METHOD) ----------
print("\nOutliers per column:")
for col in num_cols:
    q1, q3 = df[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    n_out = ((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum()
    print(f"  {col}: {n_out}")

# ---------- 5. PDF & CDF (one figure per column) ----------
for col in num_cols:
    plt.figure(figsize=(12, 5))

    # PDF: smooth density curve (KDE)
    plt.subplot(1, 2, 1)
    sns.kdeplot(df[col], fill=True, color='blue')
    plt.title(f'PDF of {col}')
    plt.xlabel(col)
    plt.ylabel('Density')

    # CDF: sort values, y = rank / total count (goes 0 -> 1)
    plt.subplot(1, 2, 2)
    sorted_vals = np.sort(df[col])
    y_vals = np.arange(1, len(sorted_vals) + 1) / float(len(sorted_vals))
    plt.plot(sorted_vals, y_vals, marker='.', linestyle='none', color='green')
    plt.title(f'CDF of {col}')
    plt.xlabel(col)
    plt.ylabel('Cumulative Probability')

    plt.tight_layout()
    plt.show()

# ---------- 6. BOXPLOT: CLICKED vs NOT CLICKED ----------
fig, ax = plt.subplots(1, 4, figsize=(20, 4))
for i, col in enumerate(num_cols):
    sns.boxplot(data=df, x="Clicked", y=col, hue="Clicked",
                palette=["#8da0cb", "#fc8d62"], legend=False, ax=ax[i])
    ax[i].set_title(f"{col} vs Clicked")
plt.tight_layout()
plt.show()

# ---------- 7. CORRELATION ----------
corr = df[num_cols + ["Male", "Clicked"]].corr()
print("\nCorrelation with Clicked:\n", corr["Clicked"].round(3))
plt.figure(figsize=(8, 6))
sns.heatmap(corr, annot=True, cmap="coolwarm", center=0, fmt=".2f")
plt.title("Correlation heatmap")
plt.show()

# ---------- 8. SIGNIFICANCE TESTS ----------
# t-test: is the mean different for clickers vs non-clickers? (p < 0.05 = yes)
print("\nT-test (clicked vs not clicked):")
for col in num_cols:
    t, p = stats.ttest_ind(df[df.Clicked == 1][col],
                           df[df.Clicked == 0][col], equal_var=False)
    print(f"  {col}: p = {p:.3g}")

# chi-square: is Male related to Clicked?
chi2, p, _, _ = stats.chi2_contingency(pd.crosstab(df["Male"], df["Clicked"]))
print(f"Chi-square Male vs Clicked: p = {p:.3f}")

# ---------- 9. CLICK RATE BY GROUPS ----------
df["Age_Group"] = pd.cut(df["Age"], bins=[18, 25, 35, 45, 55, 70])
df["Income_Q"] = pd.qcut(df["Area_Income"], 4)
df["Time_Q"] = pd.qcut(df["Time_on_Site"], 4)
df["Internet_Q"] = pd.qcut(df["Internet_Usage"], 4)

for g in ["Age_Group", "Income_Q", "Time_Q", "Internet_Q"]:
    print(f"\nClick rate by {g}:")
    print(df.groupby(g, observed=True)["Clicked"].mean().round(3))

df.groupby("Age_Group", observed=True)["Clicked"].mean().plot(
    kind="bar", color="#66c2a5", title="Click rate by age group")
plt.ylabel("Click rate")
plt.show()

# ---------- 10. TIME PATTERNS (needs Timestamp conversion first) ----------
df["Timestamp"] = pd.to_datetime(df["Timestamp"], dayfirst=True)
print("\nClick rate by Month:\n", df.groupby(df.Timestamp.dt.month)["Clicked"].mean().round(3))
print("\nClick rate by Hour block:\n", df.groupby(df.Timestamp.dt.hour // 3 * 3)["Clicked"].mean().round(3))

# ============================================================
# INFERENCE
# 1. Data is clean: 1000 rows, no missing values, no duplicates,
#    target is balanced (500 clicked / 500 not clicked).
# 2. Strongest predictors (correlation with click):
#    Internet_Usage -0.79, Time_on_Site -0.75, Age +0.49, Area_Income -0.48.
# 3. Click profile: older user, light internet usage, short time on site,
#    lower-income area.
# 4. Lowest Internet_Usage quartile clicks ~100%, highest only ~6%.
#    Click rate rises with age: 21% (18-25) -> 90% (45-55).
# 5. Gender has no significant effect (52% vs 48%, p = 0.25).
#    Month / hour of day show no clear pattern (all around 45-55%).
# 6. PDF: Internet_Usage and Time_on_Site have two peaks (two groups mixed:
#    clickers and non-clickers). Area_Income is left-skewed with 9 low outliers.
# 7. CDF medians (y = 0.5): Internet_Usage ~183, Time_on_Site ~68,
#    Age 35, Area_Income ~57k.
# 8. Features are not normal -> scale for Logistic Regression,
#    or use Random Forest.
# 9. Next step: drop Ad_Topic, City, Country, Timestamp, Male
#    and build a classification model.
# ============================================================
