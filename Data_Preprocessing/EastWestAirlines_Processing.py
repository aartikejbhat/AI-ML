# -*- coding: utf-8 -*-

# ==========================================
# EAST WEST AIRLINES - DATA PREPROCESSING
# ==========================================

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

# STEP 1: Load Excel Dataset
df = pd.read_excel("EastWestAirlines(1).xlsx")

print("Dataset Shape:", df.shape)
print(df.head())

# STEP 2: Check Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# STEP 3: Check and Remove Duplicates
print("\nDuplicate Rows:", df.duplicated().sum())
df = df.drop_duplicates().copy()

# STEP 4: Remove Customer ID
# ID is an identifier, not a customer behaviour feature.
X = df.drop(columns=['ID#']).copy()

# STEP 5: Check Data Types
print("\nData Types:")
print(X.dtypes)

# STEP 6: Check Skewness
print("\nSkewness:")
print(X.skew())

# STEP 7: Check Potential Outliers using IQR
for col in X.columns:
    Q1 = X[col].quantile(0.25)
    Q3 = X[col].quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    count = ((X[col] < lower) | (X[col] > upper)).sum()
    print(col, "Potential Outliers:", count)

# STEP 8: Separate Award Target/Flag
# Keep Award? separate if it is used to describe customers.
award = X['Award?'].copy()
X = X.drop(columns=['Award?'])

# STEP 9: Standardization
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_scaled = pd.DataFrame(
    X_scaled,
    columns=X.columns,
    index=X.index
)

print("\nStandardized Data:")
print(X_scaled.head())

print("\nFinal Shape:", X_scaled.shape)
print("Preprocessing Completed!")


