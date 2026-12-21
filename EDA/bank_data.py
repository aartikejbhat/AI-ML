# -*- coding: utf-8 -*-
"""
Created on Mon Oct 19 10:37:59 2026

@author: DELL
"""

# ============================================================
# Business Understanding
# ============================================================
# This is the UCI Bank Marketing dataset, 
# which comes from phone-based direct marketing 
# campaigns run by a Portuguese bank. The bank calls
# customers and offers a term deposit. Calling 
# everyone is expensive and most calls fail: 
# only 11.7% of customers in this data subscribed.

# Business problem
# which customers are most likely to subscribe, 
# so the bank can spend its calling effort on them

# Stakeholder
# Marketing team
# Call-centre management
# Product / management Team

# Business objectives
# Increase the subscription rate per call.
# Reduce the cost of unsuccessful calls.
# Find the customer segments that respond best.

# Data understanding
# Size: 45,211 rows and 32 columns. There are no
# missing values and 1 duplicate row
# Target: y, with 5,289 yes (11.7%) and 39,921 no,
# so the classes are heavily imbalanced.

# Success criteria
# The model should find subscribers at a clearly
# higher rate than random calling (the baseline is 11.7%). 
# For example, the top 20% of customers by score should hold 
# well over 20% of all subscribers (lift above 1).
# It should reach most subscribers with far fewer calls.

# ---------- 1. IMPORTS ----------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

sns.set_theme(style="whitegrid")
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)

# ---------- 2. LOAD DATA ----------
df = pd.read_csv("bank_data(1).csv")
print("Shape:", df.shape)
print(df.head())

# ---------- 3. DATA QUALITY ----------
print("\nMissing values:", df.isnull().sum().sum())
print("Duplicate rows:", df.duplicated().sum())
df = df.drop_duplicates()                      # remove duplicate row(s)

# ---------- 4. RE-BUILD CATEGORICAL COLUMNS FROM ONE-HOT COLUMNS ----------
def from_dummies(cols, prefix=""):
    return df[cols].idxmax(axis=1).str.replace(prefix, "", regex=False)

job_cols = [c for c in df.columns if c.startswith("jo")]
con_cols = [c for c in df.columns if c.startswith("con_")]
pout_cols = [c for c in df.columns if c.startswith("pout")]
mar_cols = ["divorced", "married", "single"]

df["job"] = from_dummies(job_cols, "jo")
df["contact"] = from_dummies(con_cols, "con_")
df["poutcome"] = from_dummies(pout_cols, "pout")
df["marital"] = from_dummies(mar_cols)

# ---------- 5. SPLIT COLUMNS BY TYPE ----------
num_cols = ["age", "balance", "duration", "campaign", "pdays", "previous"]
flag_cols = ["default", "housing", "loan"]               # binary yes/no
cat_cols = ["job", "marital", "contact", "poutcome"] + flag_cols

# ---------- 6. TARGET BALANCE ----------
print("\nTarget balance:\n", df["y"].value_counts())
print("Subscription rate: {:.1%}".format(df["y"].mean()))
sns.countplot(x="y", data=df, hue="y", palette=["#8da0cb", "#fc8d62"], legend=False)
plt.title("Target balance (0 = no, 1 = subscribed)")
plt.show()
'''
Inference:
The bar chart shows that the dataset is imbalanced.
Approximately 40,000 customers (0) did not subscribe, 
while only 5,000 customers (1) subscribed. This indicates 
that the majority of customers did not subscribe to the
service.
'''
# ---------- 7. NUMERIC: SUMMARY, CENTRAL TENDENCY, SKEW, OUTLIERS ----------
print("\nSummary:\n", df[num_cols].describe().round(2))

central = pd.DataFrame({"Mean": df[num_cols].mean(),
                        "Median": df[num_cols].median(),
                        "Mode": df[num_cols].mode().iloc[0]})
print("\nCentral tendency:\n", central.round(2))

print("\nSkewness:\n", df[num_cols].skew().round(2))
print("\nKurtosis:\n", df[num_cols].kurt().round(2))

# IQR outliers: below Q1 - 1.5*IQR or above Q3 + 1.5*IQR
print("\nOutliers (IQR method):")
for col in num_cols:
    q1, q3 = df[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    n_out = ((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum()
    print(f"  {col}: {n_out} ({n_out / len(df):.1%})")

# ---------- 8. PDF & CDF (one figure per numeric column) ----------
for col in num_cols:
    plt.figure(figsize=(12, 5))

    # PDF: smooth density curve
    plt.subplot(1, 2, 1)
    sns.kdeplot(df[col], fill=True, color='blue')
    plt.title(f'PDF of {col}')
    plt.xlabel(col)
    plt.ylabel('Density')

    # CDF: sort values, y = rank / total count
    plt.subplot(1, 2, 2)
    sorted_vals = np.sort(df[col])
    y_vals = np.arange(1, len(sorted_vals) + 1) / float(len(sorted_vals))
    plt.plot(sorted_vals, y_vals, linestyle='-', color='green')
    plt.title(f'CDF of {col}')
    plt.xlabel(col)
    plt.ylabel('Cumulative Probability')

    plt.tight_layout()
    plt.show()
'''
Age: Most customers are between 25 and 60 years old.
Balance: Most customers have low balances, with a few 
having very high balances.
Duration: Most calls are short, with a few very long calls.
Campaign: Most customers were contacted only a few times.
Pdays: Most values are concentrated at zero, with some larger 
values.
Previous: Most customers had no previous contacts.
'''
# ---------- 9. LOG TRANSFORM FOR SKEWED COLUMNS ----------

fig, ax = plt.subplots(2, 2, figsize=(12, 8))
for i, col in enumerate(["duration", "campaign"]):
    sns.histplot(df[col], kde=True, ax=ax[0, i], color="#4C72B0")
    ax[0, i].set_title(f"{col} (original, skew = {df[col].skew():.2f})")
    logged = np.log1p(df[col])
    sns.histplot(logged, kde=True, ax=ax[1, i], color="#66c2a5")
    ax[1, i].set_title(f"log1p({col}) (skew = {logged.skew():.2f})")
plt.tight_layout()
plt.show()
'''
Inferences
1. Duration (Original): Highly right-skewed, with a few very long calls.
2. Campaign (Original): Strongly right-skewed; most customers were 
   contacted only a few times.
3. Duration (Log Transformation): Skewness reduced from
 3.14 to -0.45, making the distribution more balanced.
4. Campaign (Log Transformation): Skewness reduced from 
  4.90 to 1.33, but the distribution remains right-skewed.
'''
# ---------- 10. CATEGORICAL: COUNT PLOTS ----------
fig, ax = plt.subplots(2, 4, figsize=(22, 9))
for a, col in zip(ax.ravel(), cat_cols):
    order = df[col].value_counts().index
    sns.countplot(x=col, data=df, order=order, ax=a, color="#4C72B0")
    a.set_title(f"Count of {col}")
    a.tick_params(axis="x", rotation=45)
ax.ravel()[-1].axis("off")                         # hide the empty 8th plot
plt.tight_layout()
plt.show()
'''
Inferences
1. Duration (Original): Highly right-skewed, with a few very long calls.
2. Campaign (Original): Strongly right-skewed; most customers were 
contacted only a few times.
3. Duration (Log Transformation): Skewness reduced from 
3.14 to -0.45, making the distribution more balanced.
4. Campaign (Log Transformation): Skewness reduced from
 4.90 to 1.33, but the distribution remains right-skewed.
'''
# ---------- 11. NUMERIC vs TARGET ----------
print("\nMean by y:\n", df.groupby("y")[num_cols].mean().round(2))
print("\nMedian by y:\n", df.groupby("y")[num_cols].median().round(2))

# Boxplots (fliers hidden so the boxes are readable on skewed data)
fig, ax = plt.subplots(1, 6, figsize=(24, 4))
for a, col in zip(ax, num_cols):
    sns.boxplot(data=df, x="y", y=col, hue="y", palette=["#8da0cb", "#fc8d62"],
                legend=False, showfliers=False, ax=a)
    a.set_title(f"{col} vs y")
plt.tight_layout()
plt.show()
'''
Inference:
Age: The age distribution is similar for both groups (0 and 1).
Balance: Customers in group 1 generally have a higher median balance and wider variation.
Duration: Group 1 has a higher median call duration, suggesting 
longer calls are associated with subscription.
Campaign: Both groups have similar median contact counts.
Pdays: Group 0 values are concentrated near zero, while
 group 1 shows greater variation.
Previous: Group 0 mostly has zero previous contacts, 
while group 1 shows more variation.
'''

# ---------- 12. CATEGORICAL vs TARGET ----------
# Subscription rate per category + chi-square + Cramer's V (strength 0 to 1)
def cramers_v(ct):
    chi2 = stats.chi2_contingency(ct)[0]
    n = ct.values.sum()
    return np.sqrt(chi2 / (n * (min(ct.shape) - 1)))

print("\nCategorical vs y:")
for col in cat_cols:
    ct = pd.crosstab(df[col], df["y"])
    p = stats.chi2_contingency(ct)[1]
    print(f"  {col}: chi-square p = {p:.3g}, Cramer's V = {cramers_v(ct):.3f}")
    print("   ", df.groupby(col)["y"].mean().round(3).to_dict())

fig, ax = plt.subplots(2, 4, figsize=(22, 9))
for a, col in zip(ax.ravel(), cat_cols):
    rate = df.groupby(col)["y"].mean().sort_values(ascending=False)
    sns.barplot(x=rate.index, y=rate.values, ax=a, color="#66c2a5")
    a.axhline(df["y"].mean(), color="red", linestyle="--", lw=1)   # overall rate
    a.set_title(f"Subscription rate by {col}")
    a.tick_params(axis="x", rotation=45)
ax.ravel()[-1].axis("off")
plt.tight_layout()
plt.show()
'''
Inference:
Job: Students have the highest subscription rate,
 while blue-collar workers have the lowest.
Marital: Single customers have a higher subscription
 rate than divorced and married customers.
Contact: Cellular contact has the highest 
subscription rate, while unknown contact has the lowest.
Poutcome: Customers with a previous successful campaign 
outcome have the highest subscription rate.
Default: Customers without credit in default have a
 higher subscription rate.
Housing: Customers without a housing loan are more 
likely to subscribe.
Loan: Customers without a personal loan have a higher 
subscription rate.
'''
# ---------- 13. CORRELATION ----------
# Pearson for numeric/binary columns. For a binary target this is point-biserial.
corr_cols = num_cols + flag_cols + ["y"]
corr = df[corr_cols].corr()
print("\nCorrelation with y:\n", corr["y"].sort_values().round(3))

plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, cmap="coolwarm", center=0, fmt=".2f")
plt.title("Correlation heatmap")
plt.show()
'''
uration has the strongest positive correlation with 
subscription (y). However, correlation does not prove causation.
'''

# Spearman (rank based) is better for skewed data like balance and duration
print("\nSpearman correlation with y:\n",
      df[corr_cols].corr(method="spearman")["y"].sort_values().round(3))

# ---------- 14. BINNING: RATE BY GROUPS ----------
df["Age_Group"] = pd.cut(df["age"], bins=[17, 25, 35, 45, 55, 65, 100])
df["Balance_Q"] = pd.qcut(df["balance"], 4)
df["Duration_Bin"] = pd.cut(df["duration"], bins=[-1, 100, 200, 300, 500, 1000, 5000])

for g in ["Age_Group", "Balance_Q", "Duration_Bin"]:
    print(f"\nSubscription rate by {g}:")
    print(df.groupby(g, observed=True)["y"].agg(["mean", "count"]).round(3))

fig, ax = plt.subplots(1, 3, figsize=(18, 4))
for a, g in zip(ax, ["Age_Group", "Balance_Q", "Duration_Bin"]):
    df.groupby(g, observed=True)["y"].mean().plot(kind="bar", ax=a, color="#fc8d62")
    a.set_title(f"Subscription rate by {g}")
    a.set_ylabel("Rate")
plt.tight_layout()
plt.show()

'''
Age Group: Customers above 65 years have the highest 
subscription rate, while those aged 35–55 have lower rates.
Balance: Subscription rates increase as account balance 
increases.
Duration: Longer call durations are associated with 
higher subscription rates. Calls lasting 1,000–5,000 seconds
 have the highest rate.
'''

# ---------- 15. MULTIVARIATE: PIVOT TABLE & PAIRPLOT ----------
# Subscription rate by job and housing loan
print("\nRate by job and housing:\n",
      df.pivot_table(values="y", index="job", columns="housing", aggfunc="mean").round(3))

# Pairplot on a sample (45k points would be too slow)
sample = df[num_cols + ["y"]].sample(2000, random_state=42)
sns.pairplot(sample, hue="y", palette=["#8da0cb", "#fc8d62"], corner=True,
             plot_kws={"alpha": 0.5, "s": 15})
plt.show()
'''
Balance: Most customers have low balances,
 with a few high-balance outliers.
Duration: Subscribers (1) tend to have longer 
call durations than non-subscribers (0).
Campaign: Most customers received only a few contacts.
Pdays: Many customers have values near zero,
 with some larger values.
Previous: Most customers have few or no previous contacts.
Overall: The two groups overlap considerably, but call duration 
shows a noticeable difference between subscribers and 
non-subscribers.
'''
