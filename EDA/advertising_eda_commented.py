# ============================================================
# EDA on Advertising dataset (advertising.csv)
# Goal: understand which users click on an ad (Clicked_on_Ad)
# ============================================================

# ---------- 1. IMPORT LIBRARIES ----------
import pandas as pd                 # data handling
import numpy as np                  # numeric helpers
import matplotlib.pyplot as plt     # basic plotting
import seaborn as sns               # nicer statistical plots
from scipy import stats             # statistical tests (t-test, chi-square)

sns.set_theme(style="whitegrid")    # clean plot style
pd.set_option("display.width", 200) # print wide tables properly
pd.set_option("display.max_columns", 50)

# ---------- 2. LOAD DATA ----------
# Keep advertising.csv in the same folder as this script
df = pd.read_csv("advertising.csv")

# ---------- 3. CLEAN COLUMN NAMES ----------
# Original names have spaces / odd characters, so rename them to short names
df.columns = [
    "Time_on_Site",   # Daily time spent on site (minutes)
    "Age",
    "Area_Income",    # average income of the user's area
    "Internet_Usage", # daily internet usage (minutes)
    "Ad_Topic",
    "City",
    "Male",           # 1 = male, 0 = female
    "Country",
    "Timestamp",
    "Clicked",        # TARGET: 1 = clicked the ad, 0 = did not
]

# ---------- 4. BASIC INFORMATION ----------
print("Shape (rows, columns):", df.shape)
print("\nFirst 5 rows:\n", df.head())
print("\nData types:\n", df.dtypes)
print("\nMissing values per column:\n", df.isnull().sum())
print("\nDuplicate rows:", df.duplicated().sum())

# ---------- 5. FIX DATE COLUMN & CREATE TIME FEATURES ----------
# Dates look like 27-03-2016 00:53 (day first), so dayfirst=True
df["Timestamp"] = pd.to_datetime(df["Timestamp"], dayfirst=True)
df["Hour"] = df["Timestamp"].dt.hour
df["Month"] = df["Timestamp"].dt.month
df["Day_of_Week"] = df["Timestamp"].dt.day_name()
print("\nDate range:", df["Timestamp"].min(), "to", df["Timestamp"].max())

# Lists of columns we will use again and again
num_cols = ["Time_on_Site", "Age", "Area_Income", "Internet_Usage"]

# ---------- 6. SUMMARY STATISTICS ----------
print("\nSummary statistics:\n", df[num_cols + ["Male", "Clicked"]].describe().round(2))

# Skewness: 0 = symmetric, >0 right tail, <0 left tail
print("\nSkewness:\n", df[num_cols].skew().round(3))

# ---------- 7. TARGET BALANCE ----------
# Check if clicked / not clicked classes are equal (important for modelling)
print("\nTarget balance:\n", df["Clicked"].value_counts())

# ---------- 8. OUTLIER CHECK (IQR METHOD) ----------
# A value is an outlier if it is below Q1 - 1.5*IQR or above Q3 + 1.5*IQR
print("\nOutliers per numeric column:")
for col in num_cols:
    q1, q3 = df[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n_out = ((df[col] < low) | (df[col] > high)).sum()
    print(f"  {col}: {n_out}")

# ---------- 9. UNIVARIATE ANALYSIS (ONE COLUMN AT A TIME) ----------
# Top row: histogram + KDE shows the shape of each feature
# Bottom row: boxplot split by Clicked shows how clickers differ
fig, ax = plt.subplots(2, 4, figsize=(20, 9))
for i, col in enumerate(num_cols):
    sns.histplot(df[col], kde=True, ax=ax[0, i], color="#4C72B0")
    ax[0, i].set_title(f"{col} distribution")

    sns.boxplot(data=df, x="Clicked", y=col, hue="Clicked",
                palette=["#8da0cb", "#fc8d62"], legend=False, ax=ax[1, i])
    ax[1, i].set_title(f"{col} vs Clicked")
plt.tight_layout()
plt.show()

# ---------- 10. CORRELATION ANALYSIS ----------
# Correlation shows linear relationship between numeric columns (-1 to +1)
corr = df[num_cols + ["Male", "Clicked"]].corr()
print("\nCorrelation with Clicked:\n", corr["Clicked"].round(3))

plt.figure(figsize=(8, 6))
sns.heatmap(corr, annot=True, cmap="coolwarm", center=0, fmt=".2f")
plt.title("Correlation heatmap")
plt.show()

# ---------- 11. COMPARE CLICKERS vs NON-CLICKERS ----------
# Average of each feature for the two groups
print("\nGroup means by Clicked:\n", df.groupby("Clicked")[num_cols].mean().round(2))

# Welch t-test: is the difference in means statistically significant?
# Small p-value (< 0.05) = real difference, not by chance
print("\nT-test results (clicked vs not clicked):")
for col in num_cols:
    clicked = df[df["Clicked"] == 1][col]
    not_clicked = df[df["Clicked"] == 0][col]
    t, p = stats.ttest_ind(clicked, not_clicked, equal_var=False)
    print(f"  {col}: t = {t:.2f}, p = {p:.3g}")

# Chi-square test for a categorical column (Male vs Clicked)
table = pd.crosstab(df["Male"], df["Clicked"])
chi2, p, _, _ = stats.chi2_contingency(table)
print(f"\nChi-square (Male vs Clicked): p = {p:.3f}  -> p > 0.05 means no significant link")

# ---------- 12. CLICK RATE BY GROUPS (BINNING) ----------
# Convert continuous columns into groups and see the click rate in each
df["Age_Group"] = pd.cut(df["Age"], bins=[18, 25, 35, 45, 55, 70])
df["Income_Quartile"] = pd.qcut(df["Area_Income"], 4)
df["Time_Quartile"] = pd.qcut(df["Time_on_Site"], 4)
df["Internet_Quartile"] = pd.qcut(df["Internet_Usage"], 4)

for group_col in ["Age_Group", "Income_Quartile", "Time_Quartile", "Internet_Quartile"]:
    print(f"\nClick rate by {group_col}:")
    print(df.groupby(group_col, observed=True)["Clicked"].agg(["mean", "count"]).round(3))

# Bar charts: target balance and click rate by age group
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
df["Clicked"].value_counts().plot(kind="bar", ax=ax[0], color=["#8da0cb", "#fc8d62"])
ax[0].set_title("Target balance")
ax[0].set_xticklabels(["No click", "Clicked"], rotation=0)

df.groupby("Age_Group", observed=True)["Clicked"].mean().plot(kind="bar", ax=ax[1], color="#66c2a5")
ax[1].set_title("Click rate by age group")
ax[1].set_ylabel("Click rate")
plt.tight_layout()
plt.show()

# ---------- 13. TIME PATTERNS ----------
# If all values are near 0.5, time of ad has no real effect
print("\nClick rate by Month:\n", df.groupby("Month")["Clicked"].mean().round(3))
print("\nClick rate by Day of Week:\n", df.groupby("Day_of_Week")["Clicked"].mean().round(3))
print("\nClick rate by Hour (3-hour blocks):\n", df.groupby(df["Hour"] // 3 * 3)["Clicked"].mean().round(3))

# ---------- 14. HIGH-CARDINALITY TEXT COLUMNS ----------
# Columns with almost all unique values are useless for a model directly
print("\nUnique values -> Ad_Topic:", df["Ad_Topic"].nunique(),
      "| City:", df["City"].nunique(),
      "| Country:", df["Country"].nunique())

# ---------- 15. PAIRPLOT (ALL RELATIONSHIPS TOGETHER) ----------
# Scatter plots of every pair of features, coloured by Clicked
sns.pairplot(df[num_cols + ["Clicked"]], hue="Clicked",
             palette=["#8da0cb", "#fc8d62"], corner=True,
             plot_kws={"alpha": 0.5, "s": 18})
plt.show()

# ============================================================
# KEY TAKEAWAYS
# - Data is clean: no missing values, no duplicates, balanced target
# - Internet_Usage and Time_on_Site are the strongest predictors (negative)
# - Older users and lower-income areas click more
# - Gender and time of day have almost no effect
# - Next step: drop text columns and build Logistic Regression / Random Forest
# ============================================================
