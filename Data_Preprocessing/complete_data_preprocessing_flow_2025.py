# -*- coding: utf-8 -*-
"""
Created on Fri Aug  1 05:15:48 2025

@author: user
"""
#pip install sklearn
# Import necessary libraries
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, MinMaxScaler, PowerTransformer
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from imblearn.over_sampling import SMOTE

# Load the Titanic dataset
df = sns.load_dataset('titanic')
print("Initial Shape:", df.shape)
df.head()

# Check missing values
print("Missing values:\n", df.isnull().sum())

# Drop columns with too many missing values
df.drop(columns=['deck'], inplace=True)

# Fill categorical missing values with mode, numerical with mean
cat_cols = df.select_dtypes(include='object').columns
num_cols = df.select_dtypes(include=['int64', 'float64']).columns

for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])
'''
If there are multiple modes:
  df['embarked'].mode() returns 
0    S
1    C
dtype: object
Why [0] is required?
fillna() needs ONE single value
[0] selects the first most frequent value
Ensures the code always works, even if multiple modes exist

'''
for col in num_cols:
    df[col] = df[col].fillna(df[col].mean())
    
# Check missing values
print("Missing values:\n", df.isnull().sum())
#############################
#Removing duplicates
df.drop_duplicates(inplace=True)
print("After removing duplicates:", df.shape)
############
#Outlier treatment
# Plot boxplots for each numeric column
sns.boxplot(df.age)
sns.boxplot(df.fare)
from feature_engine.outliers import Winsorizer

winsor = Winsorizer(
    capping_method='iqr',
    tail='both',
    fold=1.5,
    variables=['age']
)

df_t=winsor.fit_transform(df[['age']])
sns.boxplot(df['age'])
sns.boxplot(df_t['age'])
#for fare
winsor = Winsorizer(
    capping_method='iqr',
    tail='both',
    fold=1.5,
    variables=['fare']
)

df_t=winsor.fit_transform(df[['fare']])
sns.boxplot(df['fare'])
sns.boxplot(df_t['fare'])
######################################
#Normalization and Standardization
# Make a copy for demonstration
df_scaled = df.copy()

# Standardization (mean = 0, std = 1)
scaler_std = StandardScaler()
df_scaled[num_cols] = scaler_std.fit_transform(df_scaled[num_cols])

# Normalization (min = 0, max = 1)
scaler_minmax = MinMaxScaler()
df_minmax = df.copy()
df_minmax[num_cols] = scaler_minmax.fit_transform(df_minmax[num_cols])
#########################
# Import skewness function to measure distribution asymmetry
from scipy.stats import skew

# Import PowerTransformer (not used directly here, but commonly used for Box-Cox)
from sklearn.preprocessing import PowerTransformer

# Calculate skewness of the 'fare' column
# dropna() removes missing values because skew() cannot work with NaNs
skew_value = skew(df['fare'].dropna())

# Print skew value for understanding (optional)
print("Skewness value:", skew_value)

# If skewness is greater than 0, data is positively (right) skewed
if skew_value > 0:
    
    # Inform user that right skew is detected
    print("Positive skew detected → Applying Log transform")
    
    # Apply log(1 + x) transformation
    # log1p is used to safely handle zero values
    # This compresses large values on the right side
    df['fare_transformed'] = np.log1p(df['fare'])

# If skewness is less than 0, data is negatively (left) skewed
elif skew_value < 0:
    
    # Inform user that left skew is detected
    print("Negative skew detected → Applying Reflection + Log")
    
    # Reflect the data to convert left skew into right skew
    # max() + 1 ensures all reflected values are positive
    reflected = df['fare'].max() + 1 - df['fare']
    
    # Apply log transformation after reflection
    df['fare_transformed'] = np.log1p(reflected)

# If skewness is approximately zero, data is already symmetric
else:
    
    # Inform user that no transformation is needed
    print("No significant skew → No transformation applied")
    
    # Keep original values unchanged
    df['fare_transformed'] = df['fare']

# Plot the final transformed distribution
# KDE curve helps visualize smooth distribution
sns.histplot(df['fare'],kde=True)
sns.histplot(df['fare_transformed'], kde=True)\
    .set_title("Final Transformed Fare")


################################################
# Zero Variance Feature Removal
# Create constant column to demonstrate
#What is a zero-variance feature?
#A feature (column) that has the same value for all rows:
df['constant'] = 1  # Manually adding a zero-variance column for demo

from sklearn.feature_selection import VarianceThreshold

# Create the VarianceThreshold object
selector = VarianceThreshold(threshold=0.0)  # Remove features with 0 variance

# Apply only to numeric features
df_var = selector.fit_transform(df.select_dtypes(include=['float64', 'int64']))


#selector.fit_transform(...) removes any column with variance = 0

#That includes the column we manually added: 'constant'
############################################
#Dummy Variables (One-Hot Encoding)
# Convert categorical variables into dummies
df_dummies = pd.get_dummies(df, drop_first=True)
print("Shape  of orginal dataframe:", df.shape)
print("Shape after dummies:", df_dummies.shape)

###########################
#SMOTE
# Split features and target
X = df_dummies.drop(columns='survived')
y = df_dummies['survived']

# Apply SMOTE
smote = SMOTE(random_state=42)
X_res, y_res = smote.fit_resample(X, y)

print("Before SMOTE:", y.value_counts())
print("After SMOTE:", pd.Series(y_res).value_counts())

'''

ValueError: Input X contains NaN.
SMOTE does not accept missing values encoded as NaN natively.

'''
from sklearn.impute import SimpleImputer
from imblearn.over_sampling import SMOTE

# Assuming X has some NaNs
imputer = SimpleImputer(strategy='mean')  # or 'median', 'most_frequent'
X_imputed = imputer.fit_transform(X)  # X should be numeric

# Then apply SMOTE
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_imputed, y)
print("Before SMOTE:", y.value_counts())
print("After SMOTE:", pd.Series(y_resampled).value_counts())
##########################
