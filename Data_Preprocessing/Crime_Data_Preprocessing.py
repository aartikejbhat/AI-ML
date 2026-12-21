# -*- coding: utf-8 -*-

# Import Libraries
import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler

# STEP 1: Load Dataset
df = pd.read_csv("crime_data.csv")

# STEP 2: Check Dataset
print("Shape:", df.shape)
print(df.head())
print(df.dtypes)

# STEP 3: Check Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# STEP 4: Check Duplicates
print("\nDuplicate Rows:", df.duplicated().sum())
df = df.drop_duplicates().copy()

# STEP 5: Rename State Column
df.rename(columns={'Unnamed: 0': 'State'}, inplace=True)

# STEP 6: Separate State Names
states = df['State']

# STEP 7: Select Numerical Features
X = df[['Murder', 'Assault', 'UrbanPop', 'Rape']].copy()

# STEP 8: Check Skewness
print("\nSkewness:")
print(X.skew())

# STEP 9: Check Potential Outliers using IQR
for col in X.columns:
    Q1 = X[col].quantile(0.25)
    Q3 = X[col].quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    count = ((X[col] < lower) | (X[col] > upper)).sum()
    print(col, "Potential Outliers:", count)

# STEP 10: Standardization
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Convert to DataFrame
X_scaled = pd.DataFrame(
    X_scaled,
    columns=X.columns,
    index=X.index
)

print("\nStandardized Data:")
print(X_scaled.head())




