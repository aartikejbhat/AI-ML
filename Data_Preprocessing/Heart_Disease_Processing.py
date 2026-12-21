# -*- coding: utf-8 -*-

# ==========================================
# HEART DISEASE - DATA PREPROCESSING
# ==========================================

import pandas as pd
import numpy as np
from scipy.stats import zscore
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# STEP 1: Load Dataset
df = pd.read_csv("heart disease(1).csv")
print("Dataset Shape:", df.shape)

# STEP 2: Check Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# STEP 3: Remove Duplicate Rows
print("\nDuplicate Rows:", df.duplicated().sum())
df = df.drop_duplicates().copy()

# STEP 4: Separate Features and Target
X = df.drop(columns=['target'])
y = df['target']

# STEP 5: Check Class Balance
print("\nTarget Distribution:")
print(y.value_counts())

# STEP 6: Check Skewness
print("\nSkewness:")
print(X.skew().sort_values(ascending=False))

# STEP 7: Check Potential Outliers using Z-score
for col in X.select_dtypes(include=np.number).columns:
    values = X[col].dropna()

    if values.std() != 0:
        z = zscore(values)
        print(col, "Potential Outliers:", (abs(z) > 3).sum())

# STEP 8: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# STEP 9: Standardization
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Convert Training Data into DataFrame
X_train_scaled = pd.DataFrame(
    X_train_scaled,          # Standardized training data
    columns=X.columns,       #  original column names
    index=X_train.index      #  original training index
)

# Convert Testing Data into DataFrame
X_test_scaled = pd.DataFrame(
    X_test_scaled,           # Standardized testing data
    columns=X.columns,       # original column names
    index=X_test.index       # original testing index
)
print("\nTraining Data Shape:", X_train_scaled.shape)
print("Testing Data Shape:", X_test_scaled.shape)



