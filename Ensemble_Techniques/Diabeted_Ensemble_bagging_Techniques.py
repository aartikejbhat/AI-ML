# -*- coding: utf-8 -*-
"""
Created on Tue Dec  8 10:50:19 2026

@author: JS COMPUTERS
"""
'''
------Diabetes dataset Bagging Techniques------
'''
# ===============================================
# Bussiness Understanding
# ================================================

# 1. Business problem

# Diabetes is often found late, after it has 
# already caused damage to the heart, kidneys, 
# or eyes. Testing everyone in full is expensive.
# A hospital or health-screening program wants 
# a quick way to find people at high risk from
# simple routine checks, so it can send them for
# confirmatory tests and early treatment.

# 2. Business objective
# Build a model that predicts whether a patient
# is diabetic (YES/NO) from basic health measurements.
# The file name says "Ensemble," so the plan is to
# use ensemble methods such as Random Forest, Bagging, 
# Boosting, or Voting.

# 3.Stakeholders: 
# doctors, hospital and clinic management, 
# public-health programs, insurance companies, 
# and patients.

# 4.Success criteria
# Business: catch as many real diabetic patients as possible. 
# A missed diabetic (false negative) costs more 
# than an extra test for a healthy person 
# (false positive).
# Technical: focus on Recall and F1-score for 
# the YES class, plus ROC-AUC, not just accuracy.
# A reasonable target is recall above 75–80%.

# Constraints & Limitations:

# Small data:only 768 rows.
# Missing values:many impossible zeros.
# Imbalanced:65% NO, 35% YES.
# Limited group:only Pima women aged 21+.
# Old data:from around 1990.
# Few features:no lifestyle or HbA1c data.
# Outliers:some extreme values.
# Hard to explain:ensemble models are complex.
# Screening only:not a diagnosis.
# Privacy & bias:needs consent and local testing.

# ============================================================
# STEP 2: DATA UNDERSTANDING
# ============================================================

# | Column Name                  | Meaning                          | Business Relevance                         |
# |------------------------------|----------------------------------|--------------------------------------------|
# | Number of times pregnant     | Number of previous pregnancies   | Pregnancy history may affect diabetes risk |
# | Plasma glucose concentration | Blood sugar after 2-hour test     | High glucose indicates higher diabetes risk |
# | Diastolic blood pressure     | Lower BP reading (mm Hg)         | Related to cardiovascular and metabolic health |
# | Triceps skin fold thickness | Skin fold thickness (mm)         | Helps estimate body fat                    |
# | 2-Hour serum insulin         | Insulin level after 2 hours      | Helps understand insulin resistance        |
# | Body mass index (BMI)       | Weight in relation to height    | Higher BMI may increase diabetes risk     |
# | Diabetes pedigree function  | Family-history-based score       | Indicates genetic and family risk         |
# | Age                          | Age of the patient in years      | Diabetes risk can increase with age       |

# ============================================================
# STEP 3: EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 1. LOAD DATASET
df = pd.read_csv("C:/20-Ensemble_techniques/Diabeted_Ensemble.csv")

# Remove extra spaces from column names
df.columns = df.columns.str.strip()

# 2. BASIC INFORMATION
print("Dataset Shape:", df.shape)
# (768, 9)

print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())
# Inference:
# The dataset contains 768 patient records.
# Average pregnancy count is approximately 4.
# Average patient age is approximately 33 years.
# Pregnancy count ranges from 0 to 17.
# Patient age ranges from 21 to 81 years.
# Mean is greater than median for both variables, indicating possible right-skewness.

# 3. CHECK DATA TYPES
print("\nData Types:")
print(df.dtypes)

# 4. CHECK MISSING VALUES
print("\nMissing Values:")
print(df.isnull().sum()) # NaN

# 5. CHECK DUPLICATE VALUES
print("\nDuplicate Rows:")
print(df.duplicated().sum()) # 0

# 6. UNIQUE VALUES
print("\nUnique Values:")
for col in df.columns:
    print(col, ":", df[col].nunique())

# 7. TARGET VARIABLE ANALYSIS
print("\nClass Variable Count:")
print(df['Class variable'].value_counts())
# NO = 500
# YES = 268

print("\nClass Variable Percentage:")
print(df['Class variable'].value_counts(normalize=True) * 100)
# NO = 65.104167
# YES = 34.895833
sns.countplot(data=df, x='Class variable')
plt.title("Diabetes Class Distribution")
plt.show()
'''
The Class Variable Yes , No
Is Imabalaced
Low Patients have diabetes
'''
# 8. HISTOGRAM - DISTRIBUTION ANALYSIS
df.hist(figsize=(15, 12), bins=20)
plt.suptitle("Histogram of All Numerical Features")
plt.tight_layout()
plt.show()

'''
Inference:
1.Number of times pregnant: Most patients have 0–3 pregnancies.
  The distribution is right-skewed.
2.Plasma glucose concentration: Most glucose values lie between 90–130. 
  The distribution is approximately bell-shaped with a slight right tail.
3.Diastolic blood pressure: Most patients have blood pressure 
  between 60–85 mm Hg. Some zero values are present.
4.Triceps skin fold thickness: Most values are between 
  20–40 mm. Several zero values are observed.
5.2-Hour serum insulin: The distribution is highly 
  right-skewed, with some extreme values and many zero values.
6.Body Mass Index (BMI): Most patients have BMI between 25–35.
  Some zero and extreme values are present.
7.Diabetes pedigree function: The distribution 
  is right-skewed, with most values below 0.8.
8.Age (years): Most patients are between 21–40 years old.
  The distribution is right-skewed.
'''

# 9. KERNEL DENSITY PLOT
df.select_dtypes(include=np.number).plot(
    kind='density',
    subplots=True,
    layout=(4, 2),
    figsize=(12, 12),
    sharex=False
)
plt.tight_layout()
plt.show()

# 10. BOXPLOT - OUTLIER DETECTION
numerical_cols = df.select_dtypes(include=np.number).columns

for col in numerical_cols:
    plt.figure(figsize=(6, 3))
    sns.boxplot(x=df[col])
    plt.title("Boxplot of " + col)
    plt.show()

# 17. OUTLIER COUNT USING IQR
print("\nOutlier Count:")

for col in numerical_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    outliers = df[(df[col] < lower) | (df[col] > upper)]

    print(col, ":", len(outliers))

# ============================================================
# STEP 4: DATA UNDERSTANDING
# ============================================================

# COLUMN NAMES
print("\nColumn Names:")
print(df.columns)

# NUMERICAL COLUMNS
print("\nNumerical Columns:")
print(df.select_dtypes(include=np.number).columns.tolist())

# CATEGORICAL COLUMNS
print("\nCategorical Columns:")
print(df.select_dtypes(include='object').columns.tolist())

# ==============================================
# Step 5: Import Required Libraries
# ==============================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from scipy.stats import skew
from feature_engine.outliers import Winsorizer
from imblearn.over_sampling import SMOTE

# Step 2: Load Dataset
df = pd.read_csv("C:/20-Ensemble_techniques/Diabeted_Ensemble.csv")

df.columns = [
    "Pregnancies", "Glucose", "BP", "Skin_thickness",
    "Insulin", "BMI", "D_pedigree", "Age", "Outcome"
]

print("Initial Shape:", df.shape)
df.head()


# Step 3: Missing Value Analysis
print("Missing values:\n", df.isnull().sum())
'''
There are no NaNs, 
'''
# Step 6: Missing Value Imputation
num_cols = df.columns.drop('Outcome')

for col in num_cols:
    df[col].fillna(df[col].median(), inplace=True)
'''
Why Median?

Medical data is skewed

Median is robust to outliers

Inference:
All missing values handled without distorting distributions.
'''
# Step 7: Duplicate Removal
df.drop_duplicates(inplace=True)
print("After removing duplicates:", df.shape)
'''
 Inference:
Ensures data integrity and avoids biased learning.
'''
# Step 8: Outlier Detection (Boxplots)
plt.figure(figsize=(10,6))
sns.boxplot(data=df.drop(columns='Outcome'))
plt.title("Boxplot Before Outlier Treatment")
plt.show()
'''
 Observation:
Strong outliers in:
Insulin
Skin_thickness
BMI
BP
AGE
'''
# Step 9: Outlier Treatment using Winsorization
winsor = Winsorizer(
    capping_method='iqr',
    tail='both',
    fold=1.5,
    variables=['BP','Insulin', 'Skin_thickness', 'BMI','Age']
)

df[['BP','Insulin','Skin_thickness','BMI','AGE']] = winsor.fit_transform(
    df[['BP','Insulin','Skin_thickness','BMI','Age']]
)

sns.boxplot(data=df[['BP','Insulin','Skin_thickness','BMI']])
plt.title("Boxplot After Winsorization")
plt.show()

'''
 Inference:
Outliers capped
Medical extremes preserved
Model stability improved
'''
# Step 10: Skewness Detection & Transformation
skew_values = df[num_cols].apply(lambda x: skew(x))
skew_values

df['Insulin_log'] = np.log1p(df['Insulin'])
df['D_pedigree_log'] = np.log1p(df['D_pedigree'])
df['Age_log'] = np.log1p(df['Age'])

sns.histplot(df['Insulin'], kde=True)
sns.histplot(df['Insulin_log'], kde=True).set_title("Insulin After Log Transform")
sns.histplot(df['Age'], kde=True)
'''
 Inference:
Log transformation:
Reduces skew
Improves linear model performance

'''

# Inference:
'''
 If Winsorization Is Done, Do We Still Need Log Transformation?
 Short, Correct Answer
Not necessarily.
Winsorization and log transformation solve different problems.
Whether you need both depends on why you’re transforming the data.
 What Each Technique Actually Fixes
 Winsorization
Purpose:
Handles outliers (extreme values)
How it works:
Caps extreme values at IQR-based limits
Does not change the shape of the distribution much
Fixes:
 Extreme tails
 Skewness (mostly remains)
 Log Transformation
Purpose:
Handles skewness (asymmetry)
How it works:
Compresses large values
Pulls right tail closer to the center
Fixes:
 Right skew
 Extreme outliers (if they exist)
 So, Do We Need Log After Winsorization?
 Case 1: Tree-Based Models (DT, Bagging, RF, Boosting)
 NO — Log transformation is NOT required
Why?
Trees split on order, not distribution
They handle skewness naturally
Winsorization alone is enough (sometimes even that is optional)

 Recommended:
Winsorization → optional
Log transform → unnecessary
Case 2: Linear / Distance-Based Models
(Logistic Regression, SVM, KNN)
 YES — Often required
Why?
These models assume:
linear relationships
symmetric distributions
Even after winsorization, skewness may remain
Recommended:
Winsorization → Log Transformation → Scaling
'''   
#  Feature Scaling
# Standardization
'''
Standardization or normalization is NOT required for 
Decision Tree–based models such as Decision Trees, 
Bagging, Random Forest, and Gradient Boosting.
'''

# Step 11: Feature & Target Split
X = df.drop(columns='Outcome')
y = df['Outcome']

#STEP 12: Train–Test Split (Before SMOTE)
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# Why stratify?
#Preserves original class ratio in test set.

# STEP 13: Handle NaNs (SMOTE Requirement)
from sklearn.impute import SimpleImputer

imputer = SimpleImputer(strategy='median')

X_train_imputed = imputer.fit_transform(X_train)
X_test_imputed  = imputer.transform(X_test)

# Why fit only on training data?
#To avoid data leakage.

# STEP 14: Apply SMOTE (ONLY on Training Data)
from imblearn.over_sampling import SMOTE

smote = SMOTE(random_state=42)

X_train_smote, y_train_smote = smote.fit_resample(
    X_train_imputed, y_train
)

print("Before SMOTE:\n", y_train.value_counts())
print("After SMOTE:\n", pd.Series(y_train_smote).value_counts())

# Inference 

#Training data is now balanced

#Minority (Diabetic) class strengthened

#Test data remains real-world


# STEP 15: BAGGING MODEL (Using SMOTE Data)
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier
from sklearn.metrics import accuracy_score, classification_report

dt = DecisionTreeClassifier(
    random_state=42
)

bag_model = BaggingClassifier(
    estimator=dt,      # base_estimator -> estimator (new version)
    n_estimators=500,
    bootstrap=True,
    random_state=42,
    n_jobs=-1
)

bag_model.fit(X_train_smote, y_train_smote)

# STEP 5: Predictions
y_pred_train = bag_model.predict(X_train_smote)
y_pred_test = bag_model.predict(X_test_imputed)

print("Bagging Train Accuracy:",
      accuracy_score(y_train_smote, y_pred_train))

print("Bagging Test Accuracy:",
      accuracy_score(y_test, y_pred_test))

# STEP 6: Better Evalution (Model ML)
print("\nClassification Report (Test Data):\n")
print(classification_report(y_test, y_pred_test))
###############################

Optimaization

##############################
'''
Why Your Current Model Is Overfitting
What’s happening now
Train Accuracy → Very High (≈ 100%)
Test Accuracy  → Much Lower
Root causes
Decision Tree is unrestricted
max_depth=None
min_samples_leaf=1
Bagging amplifies complex trees
SMOTE introduces synthetic points
Deep trees memorize SMOTE samples
 Bagging reduces variance,
 but only if base trees are weak learners

 Golden Rule for Bagging (Very Important)

Bagging works best with shallow, constrained trees — not fully grown trees.

# STRATEGY TO FIX OVERFITTING

We will:
Regularize the Decision Tree
Optimize hyperparameters using GridSearchCV
Evaluate using test performance (not train)
'''
# STEP 1: Create a REGULARIZED DECISION  Tree
from sklearn.tree import DecisionTreeClassifier

dt = DecisionTreeClassifier(
    random_state=42,
    max_depth=5,      # limit tree depth
    min_samples_leaf=10,  # avoid tiny leaves
    min_samples_split=20) # avoid aggresssive splits

# STEP 2: Bagging with Controlled Trees
from sklearn.ensemble import BaggingClassifier

bag_model = BaggingClassifier(
    estimator=dt,
    n_estimators=200,
    bootstrap=True,
    max_samples=0.8,
    max_features=0.8,
    random_state=42,
    n_jobs=-1
)


# STEP 3: Train Model (SMOTE Data)
bag_model.fit(X_train_smote, y_train_smote)

# STEP 4: Predictions
from sklearn.metrics import accuracy_score, classification_report

y_pred_train = bag_model.predict(X_train_smote)
y_pred_test = bag_model.predict(X_test_imputed)

print("Bagging Train Accuracy:",
      accuracy_score(y_train_smote, y_pred_train))

print("Bagging Test Accuracy:",
      accuracy_score(y_test, y_pred_test))

print("\nClassification Report (Test Data):\n")
print(classification_report(y_test, y_pred_test))

# ====================================
# FINAL BUSINESS IMPACT
# =====================================
'''
- Ensemble models significantly improve diabetes prediction accuracy
- Bagging reduces variance and overfitting

Business Benefits:
- Early diabetes detection
- Better clinical decision support
- Reduced diagnostic errors
- Scalable ML-assisted healthcare analytics
'''