# -*- coding: utf-8 -*-
"""
Created on Sat Oct 17 11:24:39 2026

@author: DELL
"""
# ===============================================================
# Business Understanding
# ===============================================================
'''
Business Problem Statement
Online advertising companies spend money to display 
advertisements, but not every user clicks on them. 
Understanding user behavior can help identify which 
factors are associated with ad clicks and improve
advertising effectiveness.
'''
# Goal
'''
To analyze user demographic and browsing data to 
understand which factors are associated with clicking 
on an advertisement (Clicked).
'''

# Data Understanding
'''
The dataset contains information about users, 
including their age, area income, internet usage, time spent 
on the website, and advertisement click status.
The target column is called Clicked.
Zero means the user did not click the advertisement, 
and one means the user clicked the advertisement.
'''

# Stakeholders
'''
Digital marketing companies
Advertisers and marketing managers
Website owners
Data analysts
'''
# ======================================================
# Business Objectives
# ======================================================
'''
Analyze user characteristics such as age, gender, and area income.
Understand the relationship between time spent on the site, internet usage, 
and ad clicks.
Identify patterns in users who click and do not click advertisements.
Examine click rates across different age groups and income levels.
Detect missing values, duplicate records, and outliers.
Identify important features for predicting whether a user will click an 
advertisement.

'''
# Success Criteria

'''1. Data Quality: Identify and handle missing values and duplicate records.
2. Pattern Identification: Discover meaningful relationships between user
   features and ad clicks.
3. Feature Selection: Identify the most useful features for predicting 
   ad clicks.
4. Model Performance: If a prediction model is developed, evaluate it 
   using accuracy, precision, recall, F1-score, and ROC-AUC.
5. Business Value: Provide insights that help advertisers improve ad targeting and campaign effectiveness.
'''

# ============================================================
# EDA on Advertising dataset
# Goal: understand which users click on an ad (Clicked_on_Ad)
# ============================================================

# ---------- 1. IMPORT LIBRARIES ----------
import pandas as pd                 
import numpy as np                  
import matplotlib.pyplot as plt   
import seaborn as sns               
from scipy import stats             

sns.set_theme(style="whitegrid")    # clean plot style
pd.set_option("display.width", 200) # print wide tables properly
pd.set_option("display.max_columns", 50)

# ---------- 2. LOAD DATA ----------
df = pd.read_csv("advertising.csv")

# ---------- 3. CLEAN COLUMN NAMES ----------
# Original names have spaces / odd characters, so rename 
df.columns = [
    "Time_on_Site",   
    "Age",
    "Area_Income",    
    "Internet_Usage", 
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
'''
Inferences:
1. Time on Site: Users who clicked ads generally spent 
  less time on the site than non-clickers.
2. Age: Users who clicked ads tend to be older than 
  non-clickers.
3. Area Income: Ad clickers generally belong to
 lower-income areas.
4. Internet Usage: Users who clicked ads have lower 
 internet usage than non-clickers.
'''

# ---------- 10. CORRELATION ANALYSIS ----------
# Correlation shows linear relationship between numeric columns (-1 to +1)
corr = df[num_cols + ["Male", "Clicked"]].corr()
print("\nCorrelation with Clicked:\n", corr["Clicked"].round(3))

plt.figure(figsize=(8, 6))
sns.heatmap(corr, annot=True, cmap="coolwarm", center=0, fmt=".2f")
plt.title("Correlation heatmap")
plt.show()
'''
Inference: Age, Internet Usage, Time on Site, and Area 
Income show stronger relationships with ad clicks, 
while gender has almost no linear correlation.
'''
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

'''
Inference:
Target Balance: The dataset is balanced, with 500 users who clicked and 500 who did not click.
Click Rate by Age: Click rate increases with age, reaching 100% in the 55–70 age group.
'''
# ---------- 15. PAIRPLOT (ALL RELATIONSHIPS TOGETHER) ----------
# Scatter plots of every pair of features, coloured by Clicked
sns.pairplot(df[num_cols + ["Clicked"]], hue="Clicked",
             palette=["#8da0cb", "#fc8d62"], corner=True,
             plot_kws={"alpha": 0.5, "s": 18})
plt.show()
'''
nference:
Age: Older users are more likely to click ads.
Area Income: Users from lower-income areas show more ad clicks.
Internet Usage: Users with lower internet usage click ads more frequently.
Time on Site: Users who spend less time on the site show more ad clicks.
'''

# ---------------Important  Findings -------------
'''
- Internet Usage: Click rate decreases from 100% in the 
  lowest usage group to 6% in the highest usage group.
- Age Group: The click rate increases from approximately
  21% for ages 18–25 to 100% for ages 55–70.
- Area Income: Lower-income groups show higher click rates 
  than higher-income groups.
- Data Distribution: Age is right-skewed, while internet 
  usage has a bimodal distribution, showing two 
  main concentration areas.
'''