# -*- coding: utf-8 -*-

# ==========================================
# COMPANY DATA - DATA PREPROCESSING
# ==========================================

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# STEP 1: Load Dataset
df = pd.read_csv("Company_Data(1).csv")

print("Dataset Shape:", df.shape)

# STEP 2: Check Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# STEP 3: Check and Remove Duplicates
print("\nDuplicate Rows:", df.duplicated().sum())

df = df.drop_duplicates().copy()

# STEP 4: Separate Features and Target
# Sales is the target variable
X = df.drop(columns=['Sales'])
y = df['Sales']

# STEP 5: Identify Numerical and Categorical Columns
numeric_cols = X.select_dtypes(include=np.number).columns.tolist()

categorical_cols = X.select_dtypes(
    include=['object', 'category']
).columns.tolist()

print("\nNumerical Columns:", numeric_cols)
print("\nCategorical Columns:", categorical_cols)

# STEP 6: Check Skewness
print("\nNumerical Skewness:")
print(X[numeric_cols].skew())

'''
The Advertising column has a skewness value of
 0.64, which indicates positive skewness. The distribution 
 may have a longer tail on the right side.
'''

# STEP 7: Check Potential Outliers Using IQR
for col in numeric_cols:
    Q1 = X[col].quantile(0.25)
    Q3 = X[col].quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    count = ((X[col] < lower) | (X[col] > upper)).sum()
    print(col, "Potential Outliers:", count)

# STEP 8: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# STEP 9: Numerical Preprocessing
numeric_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# STEP 10: Categorical Preprocessing
categorical_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

# STEP 11: Combine Preprocessing
preprocessor = ColumnTransformer([
    ('num', numeric_pipeline, numeric_cols),
    ('cat', categorical_pipeline, categorical_cols)
])

# STEP 12: Fit on Training Data and Transform Both Sets
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)
# This helps prevent data leakage.
print("\nOriginal Training Shape:", X_train.shape)
print("Processed Training Shape:", X_train_processed.shape)

print("\nOriginal Testing Shape:", X_test.shape)
print("Processed Testing Shape:", X_test_processed.shape)




