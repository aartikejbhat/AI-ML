
# ==========================================
# MTCARS - DATA PREPROCESSING
# ==========================================

import pandas as pd
import numpy as np
from scipy.stats import zscore
from sklearn.preprocessing import StandardScaler

# STEP 1: Load Dataset
df = pd.read_csv("mtcars(1).csv")
print("Dataset Shape:", df.shape)

# STEP 2: Check Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# STEP 3: Check and Remove Duplicates
print("\nDuplicate Rows:", df.duplicated().sum())
df = df.drop_duplicates().copy()

# STEP 4: Check Data Types
print("\nData Types:")
print(df.dtypes)

# STEP 5: Separate Numerical and Categorical Features
categorical_cols = ['cyl', 'vs', 'am', 'gear', 'carb']
numeric_cols = [
    col for col in df.columns
    if col not in categorical_cols
]

# STEP 6: Check Skewness
print("\nSkewness:")
print(df[numeric_cols].skew())

# STEP 7: Check Potential Outliers using Z-score
for col in numeric_cols:
    values = df[col].dropna()

    if values.std() != 0:
        z = zscore(values)
        print(col, "Potential Outliers:", (abs(z) > 3).sum())

# STEP 8: Standardization
scaler = StandardScaler()

df_scaled = df.copy()
df_scaled[numeric_cols] = scaler.fit_transform(df[numeric_cols])

print("\nStandardized Data:")
print(df_scaled.head())

print("\nFinal Shape:", df_scaled.shape)
print("Preprocessing Completed!")


