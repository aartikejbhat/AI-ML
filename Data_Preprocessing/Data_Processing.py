# -*- coding: utf-8 -*-
"""
Created on Sat Oct  3 10:39:37 2026

@author: DELL
"""

#pip install scikit learn
#Import Nessary Libraris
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
print("Initial Shape:",df.shape)
df.head()

# Check missing values
print("Missing values:\n", df.isnull().sum())

#Drop columns with too many missing values
df.drop(columns=['deck'], inplace=True)

# Fil categorical missing values with mode, numerical with mean
cat_cols = df.select_dtypes(include='object').columns

num_cols = df.select_dtypes(include=['int64', 'float64']).columns

for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])
    
for col in num_cols:
    df[col] = df[col].fillna(df[col].mean())
    
# Check missing values
print("Missing values:\n",df.isnull().sum())
########################
#Removing duplicates
df.drop_duplicates(inplace=True)
print("After removing duplicates:",df.shape)
########

#06/10/2026
#Outlier Treatment
#In Anacoda propmt Pip Install Need TO feature_engine
sns.boxplot(df.age)
sns.boxplot(df.fare)
from feature_engine.outliers import Winsorizer

winsor = Winsorizer(
    capping_method= 'iqr',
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
)
df_t=winsor.fit_transform(df[['fare']])
sns.boxplot(df['fare'])
sns.boxplot(df_t['fare'])
###########################

#Normalization and Standardization
# Make a copy for demonstration
df_scaled = df.copy()

# Standardization (mean = 0, max=1)
scaler_std = StandardScaler()
df_scaled[num_cols] = scaler_std.fit_transform(df_scaled[num_cols])

# Normalization (min=0, max=1)
scaler_minmax = MinMaxScaler()
df_minmax = df.copy()
df_minmax[num_cols]=scaler_minmax.fit_transform(df_minmax[num_cols])
###########################################

#07/10/2026
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import skew

# Calculate skewness of the 'fare' column
# dropna() removes missing values
skew_value = skew(df['fare'].dropna())

# Print skewness value
print("Skewness value:", skew_value)

# If skewness is greater than 0 → right skewed
if skew_value > 0:

    print("Positively skewed detected -> Applying Log transformation")

    df['fare_transformed'] = np.log1p(df['fare'])

# If skewness is less than 0 → left skewed
elif skew_value < 0:

    print("Negatively skewed detected → Applying Reflection + Log transformation")

    # Reflect the data
    reflected = df['fare'].max() + 1 - df['fare']

    # Apply log transformation
    df['fare_transformed'] = np.log1p(reflected)

# If skewness is approximately zero
else:

    print("No significant skew → No transformation applied")

    df['fare_transformed'] = df['fare']


# Plot original and transformed distributions

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
sns.histplot(df['fare'].dropna(), kde=True)
plt.title("Original Fare")

plt.subplot(1, 2, 2)
sns.histplot(df['fare_transformed'].dropna(), kde=True)
plt.title("Transformed Fare")

plt.tight_layout()
plt.show()

# What is a zero variance feature

df['constant'] = 1 
from sklearn.feature_extraction import VarianceThreshold

# Create the VarianceThreshold object
selector = VarianceThreshold(threshold=0.0)

df_var = selector.fit_transform(df.select_dtypes(include=['float64', 'int64']))

# Dummy Variables (One-Hot Encoding)
#Convert categorical Variable into dummies
df_dummies = pd.get_dummies(df, drop_first=True)
print("Shape of original dataframe:", df.shape)
print("Shape after dummies:", df_dummies.shape)

#SMOTE (Synthetic Minority Over-sampling Technique)
# Split feature and target
x = df_dummies.drop(columns='survived')
y = df_dummies['survived']

# Apply SMOTE
smote = SMOTE(random_state=42)
x_res, y_res = smote.fit_resample(x, y)
#It is going to show an error
print("Before SMOTE:", y.value_counts())
print("After SMOTE:",pd.Series(y_res).value_counts())
