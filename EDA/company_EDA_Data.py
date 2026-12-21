# -*- coding: utf-8 -*-
"""
Created on Fri Oct 30 22:41:26 2026

@author: DELL
"""

# STEP 1: Understand the Problem and the Data
# 1. Does sales decrease when the product price increases?
# 2. Do sales increase when more money is spent on advertising?
# 3. Is product shelf placement related to sales?
# 4. How do sales vary across different stores?

# STEP 2: Import and Inspect the Data

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Read the dataset using pandas
df = pd.read_csv("Company_Data(1).csv")
df.head()
'''
This dataset contains information about sales across different 
stores, product prices, advertising expenses, 
the income of people living in the surrounding 
areas, and other related factors.

Company_Data – Role of Each Column

| Column Name | Role |
|---|---|
| 1. Sales | Target Variable – Sales prediction |
| 2. CompPrice | Feature – Competitor's price |
| 3. Income | Feature – Income of the local population |
| 4. Advertising | Feature – Advertising expenditure |
| 5. Population | Feature – Population of the area |
| 6. Price | Feature – Product price |
| 7. ShelveLoc | Categorical Feature – Shelf location quality |
| 8. Age | Feature – Age-related information |
| 9. Education | Feature – Education-related information |
| 10. Urban | Categorical Feature – Urban or non-urban location |
| 11. US | Categorical Feature – Whether the store is in the US |
'''
# Target Column Is 'Sales'
# STEP 3: Data Understanding
# Getting insights About the dataset
df.shape        # rows=400, columns=11
df.info()       # float64(1), int64(7), object(3)
df.tail()
df.columns()
df.dtypes()
df.nunique()
df.describe()

# STEP 4: Data Cleaning
df.isnull().sum()
df.duplicated().sum()

# STEP 3: Univariant Analysis
print(df.mean(numeric_only=True))
print(df.median(numeric_only=True))
print(df.mode().iloc[0])
print(df.skew(numeric_only=True))

df.hist(figsize=(12, 8))
plt.tight_layout()
plt.show()

'''
Inference :
1. Sales: Most Sales values are between 5 and 10, with a peak 
around 7–8. Very low and very high Sales values are less common.
2. CompPrice: Competitor prices are mainly concentrated 
between 110 and 140, with a peak around 120–130.
3. Income: Income values are spread across the range of 
approximately 20–120, showing variation in the income levels 
of different areas.
4. Advertising: Most observations have low advertising 
expenditure. The distribution is right-skewed, with fewer
observations having high advertising expenditure.
5. Population: Population values are distributed across
a wide range, with no single strong peak.
6. Price: Most product prices fall between 90 and 140, 
with a peak around 110–125. Very low and very high prices are less common.
7. Age: Age values are spread across approximately 25–80, 
with relatively higher frequencies around 60 and 78.
8. Education: Education values are discrete and range from 
10 to 18. The distribution has relatively higher frequencies around
10–12 and 16–17.
'''

sns.boxplot(data=df.select_dtypes(include="number"))
plt.xticks(rotation=45)
plt.show()

'''
Inference :
1. Sales: Most values are concentrated in a small range,
 with a few potential outliers at the lower and upper ends.
2. CompPrice: Most competitor prices are between 
approximately 115 and 135. A few potential outliers are 
present.
3. Income: Income values show considerable variation,
 with no obvious outliers.
4. Advertising: Most observations have low advertising 
expenditure, while a few have higher values. The distribution 
is right-skewed.
5. Population: Population has a wide spread, indicating
 substantial differences between areas. No obvious outliers are visible.
6. Price: Most product prices fall between approximately 
100 and 130. Several potential outliers appear at both ends.
7. Age: Age values show moderate variation, with no obvious 
outliers.
8. Education: Education values have a relatively small spread,
 with no obvious outliers.
'''

# STEP 5. Bivariate Analysis

num_cols = df.select_dtypes(include="number").columns

for col in num_cols:
     if col !='Sales':
         sns.scatterplot(data=df, x=col, y="Sales")
         plt.show()
         
         
for col in ["ShelveLoc", "Urban", "US"]:
    sns.barplot(data=df, x=col, y="Sales")
    plt.show() 
'''
 Inference:
ShelveLoc:** Stores with a *Good* shelf location have the 
highest average Sales, 
while *Bad* shelf locations have the lowest.
Urban:** Sales are slightly higher in urban stores 
than in non-urban stores.
Outliers:** Several potential outliers are 
present, especially in the Bad shelf category.
Yes: The store is located in an urban (city) area.
No: The store is not located in an urban area 
(non-urban area).
'''
# STEP 6. Multivariate Analysis

for col in num_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    outliers = df[(df[col] < Q1-1.5*IQR) |
                  (df[col] > Q3 + 1.5*IQR)]
    print(col, "outliers:", len(outliers))
    
# STEP 9. Sales Analysis

print(df.groupby("ShelveLoc")["Sales"].mean())
print(df.groupby("Urban")["Sales"].mean())
print(df.groupby("US")["Sales"].mean())

# STEP 10. Feature Relationships
print(df.corr(numeric_only=True)["Sales"].sort_values(
    ascending=False))

# STEP 11. PDF & CDF
# Select Numerical Columns
num_cols = df.select_dtypes(include=np.number).columns

# PDF and CDF
for col in num_cols:
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))

    # PDF
    sns.kdeplot(data=df, x=col, fill=True, ax=ax[0])
    ax[0].set_title(f"PDF of {col}")
    ax[0].set_ylabel("Density")

    # CDF
    
    sorted_values = np.sort(df[col].dropna())
    y = np.arange(1, len(sorted_values) + 1) / len(sorted_values)

    ax[1].plot(sorted_values, y, marker=".", linestyle="-")
    ax[1].set_title(f"CDF of {col}")
    ax[1].set_ylabel("Cumulative Probability")
    ax[1].set_xlabel(col)

    plt.tight_layout()
    plt.show()
num_cols = df.select_dtypes(include=np.number).columns

# PDF and CDF
for col in num_cols:
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))

    # PDF
    sns.kdeplot(data=df, x=col, fill=True, ax=ax[0])
    ax[0].set_title(f"PDF of {col}")
    ax[0].set_ylabel("Density")

    # CDF
    sorted_values = np.sort(df[col].dropna())
    y = np.arange(1, len(sorted_values) + 1) / len(sorted_values)

    ax[1].plot(sorted_values, y, marker=".", linestyle="-")
    ax[1].set_title(f"CDF of {col}")
    ax[1].set_ylabel("Cumulative Probability")
    ax[1].set_xlabel(col)

    plt.tight_layout()
    plt.show()
    
    '''
    Overall Insights 
1. Sales Distribution: Average Sales are approximately 
7.50, with values ranging from 0 to 16.27.
2. Price vs Sales: Price has a moderate negative 
correlation with Sales (-0.445), indicating that
 higher prices tend to be associated with lower Sales.
3. Advertising vs Sales: Advertising has a positive
 correlation with Sales (0.270), suggesting that
 higher advertising expenditure is associated with
 higher Sales.
4. Shelf Location: Stores with a Good shelf location
 have the highest average Sales (10.21), while stores
 with a Bad shelf location have the lowest (5.52).
5. Urban vs Non-Urban: Non-urban stores have slightly 
higher average Sales (7.56) than urban stores (7.47).
6. US vs Non-US: US stores have higher average Sales
 (7.87) than non-US stores (6.82).
7. Outlier Analysis: Nine potential outliers were 
detected in Sales (2), CompPrice (2), and Price (5). 
8. Other Variables: Income, CompPrice, Population, and 
Education show very weak linear correlations with Sales, 
while Age has a weak negative correlation (-0.232).
Final Conclusion:
Price and shelf location appear to be important factors 
associated with Sales. Advertising also shows a positive 
relationship with Sales. Businesses could investigate 
pricing strategies, product placement, and advertising
 effectiveness to improve sales performance.
'''