# -*- coding: utf-8 -*-
"""
Created on Wed Dec  2 10:24:37 2026

@author: DELL
"""
import pandas as pd
import numpy as np

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from imblearn.over_sampling import SMOTE

# ------------------------------------------------------------
# STEP 1: LOAD TRAIN AND TEST DATASETS
# ------------------------------------------------------------
train_df = pd.read_csv("C:/18-Naive_Bayes/SalaryData_Train.csv")
test_df  = pd.read_csv("C:/18-Naive_Bayes/SalaryData_Test.csv")

print("Train Shape:", train_df.shape)
print("Test Shape :", test_df.shape)

# ------------------------------------------------------------
# STEP 2: SEPARATE FEATURES AND TARGET
# ------------------------------------------------------------
X_train = train_df.drop(columns='Salary')
y_train = train_df['Salary']

X_test = test_df.drop(columns='Salary')
y_test = test_df['Salary']


# ------------------------------------------------------------
# STEP 3: WINSORIZATION (OUTLIER TREATMENT)
# ------------------------------------------------------------
from feature_engine.outliers import Winsorizer
import seaborn as sns
import matplotlib.pyplot as plt

winsor = Winsorizer(
    capping_method='iqr',
    tail='both',
    fold=1.5,
    variables=['age', 'hoursperweek', 'educationno']
)

# Fit on training data and transform
X_train[['age', 'hoursperweek', 'educationno']] = winsor.fit_transform(
    X_train[['age', 'hoursperweek', 'educationno']]
)

# Transform testing data using training limits
X_test[['age', 'hoursperweek', 'educationno']] = winsor.transform(
    X_test[['age', 'hoursperweek', 'educationno']]
)


# Boxplots after Winsorization
plt.figure(figsize=(12, 4))

for i, col in enumerate(['age', 'hoursperweek', 'educationno']):
    plt.subplot(1, 3, i+1)
    sns.boxplot(y=X_train[col])
    plt.title(col)

plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# STEP 3: HANDLE MISSING VALUES (TRAIN & TEST)
# ------------------------------------------------------------
cat_cols = X_train.select_dtypes(include='object').columns
num_cols = X_train.select_dtypes(include=['int64','float64']).columns

for col in cat_cols:
    X_train[col].fillna(X_train[col].mode()[0], inplace=True)
    X_test[col].fillna(X_train[col].mode()[0], inplace=True)

for col in num_cols:
    X_train[col].fillna(X_train[col].median(), inplace=True)
    X_test[col].fillna(X_train[col].median(), inplace=True)

# ------------------------------------------------------------
# STEP 4: ENCODE TARGET VARIABLE
# ------------------------------------------------------------
le = LabelEncoder()
y_train = le.fit_transform(y_train)   # fit only on train
y_test  = le.transform(y_test)

# <=50K → 0,  >50K → 1

# ------------------------------------------------------------
# STEP 5: ONE-HOT ENCODE CATEGORICAL FEATURES
# ------------------------------------------------------------
X_train = pd.get_dummies(X_train, drop_first=True)
X_test  = pd.get_dummies(X_test, drop_first=True)

# Align test columns with train
X_test = X_test.reindex(columns=X_train.columns, fill_value=0)


# ------------------------------------------------------------
# STEP 6: FEATURE SCALING
# ------------------------------------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)


# ------------------------------------------------------------
# STEP 7: HANDLE CLASS IMBALANCE (TRAIN ONLY)
# ------------------------------------------------------------
print("Before SMOTE:\n", pd.Series(y_train).value_counts())

smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train_scaled, y_train)

print("After SMOTE:\n", pd.Series(y_train_res).value_counts())

# ------------------------------------------------------------
# STEP 8: GAUSSIAN NAIVE BAYES MODEL
# ------------------------------------------------------------
nb_model = GaussianNB()
nb_model.fit(X_train_res, y_train_res)


# ------------------------------------------------------------
# STEP 9: PREDICTION
# ------------------------------------------------------------

y_test_pred = nb_model.predict(X_test_scaled)
y_train_pred = nb_model.predict(X_train_scaled)


# ------------------------------------------------------------
# STEP 10: MODEL EVALUATION - TEST DATA
# ------------------------------------------------------------

print("\nTest Accuracy:", accuracy_score(y_test,y_test_pred))
print("\nConfusion Matrix (Test):",confusion_matrix(y_test, y_test_pred))
print("\nclassification Report:",classification_report(y_test,y_test_pred))

# ------------------------------------------------------------
# STEP 10: MODEL EVALUATION - TRAIN DATA
# ------------------------------------------------------------

print("\nTrain Accuracy:", accuracy_score(y_train, y_train_pred))
print("\nConfusion Matrix (Train: \n", confusion_matrix(y_train, y_train_pred))


# ------------------------------------------------------------
# FINAL BUSINESS CONCLUSION
# ------------------------------------------------------------
'''
• Binary salary classification problem (<=50K vs >50K)
• Gaussian Naive Bayes suits continuous, scaled features
• SMOTE improves minority class (>50K) learning
• Test performance reflects real-world generalization
• Model acts as a fast, interpretable baseline for HR analytics
'''
#Why results are poor
Naive Bayes Assumption is Violated
Gaussian Naive Bayes assumes:
Features are independent
Features follow a normal distribution per class
In the Salary dataset:
Age, education, hoursperweek, capitalgain are strongly dependent
Distributions are highly skewed, not Gaussian
Result: Model cannot learn correct class boundaries.
Heavy Class Overlap
Even after SMOTE:
Many <=50K and >50K samples overlap heavily
Same age / education / hours → different salary classes
Result: Probabilistic separation becomes weak.

GaussianNB + One-Hot Encoding

One-hot encoding creates binary sparse features

GaussianNB is not ideal for binary dummy variables

 Result: Poor likelihood estimation.

SMOTE + GaussianNB Interaction

SMOTE generates synthetic continuous values

GaussianNB treats them as real distributions

Result: Probability density estimation becomes noisy.

Accuracy is a Weak Metric Here

With class imbalance:

Accuracy ≈ 50–60% can happen even with poor discrimination

Model may be predicting both classes almost randomly

Better metrics: Recall, F1-score, ROC-AUC
























