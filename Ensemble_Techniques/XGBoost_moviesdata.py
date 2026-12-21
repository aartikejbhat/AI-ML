# -*- coding: utf-8 -*-
"""
Created on Wed Dec 16 10:17:56 2026

@author: DELL
"""
# ============================================================
# MOVIES CLASSIFICATION USING ENSEMBLE LEARNING
# (XGGradient Boosting)
# ============================================================

# ------------------------------------------------------------
# BUSINESS UNDERSTANDING
# ------------------------------------------------------------

# 1. Business Problem Statement:
#
# The movie industry involves significant investments in
# production, marketing, actors, directors, and distribution.
#
# However, movie outcomes may vary depending on several
# factors such as production expenses, marketing strategies,
# actor ratings, director ratings, movie genre, trailer views,
# social media activity, and multiplex coverage.
#
# Production companies need to understand the factors
# associated with movie outcomes.
#
# Therefore, historical movie data can be analyzed to identify
# important factors and develop a classification model
# to predict the target variable Start_Tech_Oscar.

# 2. Business Objective:
#
# - Identify important factors associated with movie outcomes.
# - Analyze the relationship between movie features
#   and the target variable.
# - Understand the impact of marketing and production expenses.
# - Analyze the influence of actors, actresses, directors,
#   producers, and critics.
# - Study the relationship between trailer views
#   and movie collection.
# - Analyze the influence of movie genre and 3D availability.
# - Identify important features for classification.
# - Build a binary classification model using Gradient Boosting.
# - Evaluate and improve model performance.

# 3. Business Constraints:
#
# - Limited dataset size (506 observations).
# - Dataset contains numerical and categorical features.
# - Numerical features have different measurement scales.
# - Possible outliers in marketing and financial features.
# - Some numerical features have highly skewed distributions.
# - Highly correlated independent variables may create
#   multicollinearity.
# - Target variable contains two classes (0 and 1).
# - Target variable meaning needs confirmation.
# - Collection may cause data leakage if the objective
#   is to predict movie outcomes before release.
# - Measurement units are not specified in the dataset.

# 4. Success Criteria:

# Business Success:
#
# - Identify important movie-related factors.
# - Understand movie performance patterns.
# - Analyze marketing and production-related factors.
# - Generate useful insights for production companies.
#
# ML Success:
#
# - Build a reliable binary classification model.
# - Achieve good classification performance.
# - Compare different ensemble learning algorithms.
# - Evaluate models using Accuracy, Precision, Recall,
#   F1-score, Confusion Matrix, and ROC-AUC.
# - Identify the best-performing classification model.
# - Avoid overfitting and data leakage.

# ------------------------------------------------------------
# DATA UNDERSTANDING
# ------------------------------------------------------------

# 1. Dataset Information:
#
# | Feature Name          | Description                          | Type        | Business Relevance |
# |-----------------------|--------------------------------------|-------------|--------------------|
# | Marketing expense     | Money spent on movie promotion       | Numerical   | Analyze marketing investment |
# | Production expense    | Money spent on movie production     | Numerical   | Understand production cost |
# | Multiplex coverage    | Recorded multiplex coverage measure | Numerical   | Analyze multiplex coverage |
# | Budget                | Movie budget                         | Numerical   | Understand financial investment |
# | Movie_length          | Duration of the movie                | Numerical   | Analyze movie duration |
# | Lead_ Actor_Rating    | Rating of lead actor                 | Numerical   | Analyze lead actor ratings |
# | Lead_Actress_rating   | Rating of lead actress               | Numerical   | Analyze lead actress ratings |
# | Director_rating       | Rating of movie director             | Numerical   | Analyze director ratings |
# | Producer_rating       | Rating of movie producer             | Numerical   | Analyze producer ratings |
# | Critic_rating         | Rating given by movie critics        | Numerical   | Understand critical reception |
# | Trailer_views         | Number of movie trailer views        | Numerical   | Measure audience interest |
# | 3D_available          | Indicates 3D availability            | Categorical | Compare 3D and non-3D movies |
# | Time_taken            | Recorded time-related feature        | Numerical   | Investigate time-related patterns |
# | Twitter_hastags       | Twitter hashtag activity measure     | Numerical   | Analyze social media activity |
# | Genre                 | Category of movie                    | Categorical | Compare movie genres |
# | Avg_age_actors        | Average age of actors                | Numerical   | Analyze actor age patterns |
# | Num_multiplex         | Number of multiplexes                 | Numerical   | Analyze screening coverage |
# | Collection            | Movie collection amount              | Numerical   | Analyze financial performance |
# | Start_Tech_Oscar      | Binary target variable (0 or 1)      | Categorical | Target for classification |

# ------------------------------------------------------------
# 3. KEY DATASET INSIGHTS
# ------------------------------------------------------------

# - Dataset contains 506 observations and 19 columns.
# - There are 18 independent variables.
# - There is one dependent variable.
# - 16 independent variables are numerical.
# - 2 independent variables are categorical.
# - Genre and 3D_available are categorical features.
# - Start_Tech_Oscar is the target variable.
# - The target variable contains two classes: 0 and 1.
# - Marketing expense and Production expense represent
#   movie-related investment.
# - Budget and Collection represent financial information.
# - Actor, actress, director, producer, and critic ratings
#   represent movie-related ratings.
# - Trailer_views and Twitter_hastags represent
#   promotional and social media activity.
# - Multiplex coverage and Num_multiplex provide
#   information about multiplex coverage.

# ------------------------------------------------------------
# 4. TARGET VARIABLE UNDERSTANDING
# ------------------------------------------------------------

# Target Variable: Start_Tech_Oscar
#
# - Target variable contains two categories: 0 and 1.
# - Class 0 contains 230 observations (45.45%).
# - Class 1 contains 276 observations (54.55%).
# - Total observations are 506.
# - Both classes are reasonably balanced.
# - No severe class imbalance is observed.

# -----------------------------------
# Import Requred Libraris
# -----------------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load The Dataset
df = pd.read_csv("C:/20-Ensemble_techniques/movies_classification.csv")
print(df.head())
print(df.tail())
print("Shape:",df.shape) # 506, 19

#Dataset Information
print(df.info())

# DATA QUALITY CHECK
# Missing values
print("Total Missing Values:", df.isnull().sum().sum())
# Duplicate records
print("Duplicate Records:",df.duplicated().sum())

# Unique records
print("Unique Values:")
print(df.nunique())

# Target Distribution
print("Target Distribution:")
print(df['Start_Tech_Oscar'].value_counts())

# Categorical columns
cat_cols = df.select_dtypes(include='object').columns.tolist()

# Numerical columns
num_cols = df.select_dtypes(include=np.number).columns.tolist()

print("Categorical Columns:", cat_cols)
print("Numerical Columns:", num_cols)

# ------------------------
# EXPLORATORY DATA ANALYSIS (EDA)
# -------------------------

# UNIVARIATE ANALYSIS - HISTOGRAM
sns.histplot(df['Marketing expense'], kde=True)
plt.show()

# Boxplot
sns.boxplot(x=df['Marketing expense'])
plt.show()

# Countplot
sns.countplot(x=df['Genre'], data=df)
plt.show()

# Target Distribution
sns.countplot(x=df['Start_Tech_Oscar'],data=df)
plt.show()

# Bivariate Analysis
# Numerical vs Target
sns.boxenplot(x='Start_Tech_Oscar', y='Collection', data=df)
plt.show()

# Categorical vs Target
sns.countplot(X='Genre', hue='Start_Tech_Oscar', data=df)
plt.show() # error

# Genre vs Collection
sns.boxenplot(x='Genre', y='Collection', data=df)
plt.show()

# Marketing vs Collection
sns.scatterplot(x='Marketing expense', y='Collection', hue='Start_Tech_Oscar', data=df)
plt.show()

# Multivariate Analysis
# Correlation Heatmap

sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.show()

# Feature Correlation with Target
df.corr(numeric_only=True)['Start_Tech_Oscar'].drop('Start_Tech_Oscar').sort_values().plot(kind='barh')
plt.show()

# Outlier & Skewness Visualization
# Outlier Boxplot
sns.boxeplot(data=df.select_dtypes(include='number'))
plt.xticks(rotation=90)
plt.show()

# Data Preprocessing

# Check Missing Values
df.isnull().sum()
# Duplicate value
df.duplicated().sum()

# Separate Independent and Dependent Variables
x = df.drop('Start_Tech_Oscar', axis=1)
y = df['Start_Tech_Oscar']

# Identify Numerical and Categorical Columns

num_cols = x.select_dtypes(include=np.number).columns
cat_cols = x.select_dtypes(include='object').columns

# Train-Test split
from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42, stratify=y
)

# Handle Missing Values and Encode Categorical Columns
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

num_pipe = SimpleImputer(strategy='median')

cat_pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])
preprocessor = ColumnTransformer([
    ('num', num_pipe, num_cols),
    ('cat', cat_pipe, cat_cols)
])

# Apply Preprocessing

x_train = preprocessor.fit_transform(x_train)
x_test = preprocessor.transform(x_test)

# Final Shape
print("X_train:", x_train.shape)
print("X_test:", x_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)

# pip install xgboost
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.metrics import accuracy_score, classification_report,confusion_matrix
import xgboost as xgb
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

# 1. Load data (update path if needed)
path = "C:/20-Ensemble_techniques/movies_classification.csv"
df = pd.read_csv(path)

# 2. Basic checks
print("Shape:", df.shape)
print(df.head())
print(df.info())
print("Missing values per columns:\n", df.isnull().sum())
target_col = "Start_Tech_Oscar"
print("Target distribution:\n", df[target_col].value_counts())

# 3. Convert categorical columns safely '3D_available' and
cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
cols_to_dummy = list(set(cat_cols + [c for c in ['3D_available','Genre'] 
                                     if c in df.columns]))
print("Converting to dummies:", cols_to_dummy)
df = pd.get_dummies(df, columns=cols_to_dummy, drop_first=True)

# 4. Prepare X, y and split
X = df.drop(columns=[target_col])
y = df[target_col].astype(int) # ensure numeric
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)

# 5. Baseline model
baseline = xgb.XGBClassifier(use_lable_encoder=False, eval_metric='logloss',random_state=42, n_jobs=-1)

# 


baseline.fit(x_train, y_train)
y_pred_baseline = baseline.predict(x_test)
print("Baseline Accuaracy:", accuracy_score(y_test, y_pred_baseline))
print(classification_report(y_test, y_pred_baseline))
print("Confusion matrix:\n", confusion_matrix(y_test, y_pred_baseline))

# 6. Randomized search for tuning (ref presentation)
param_dist = {
    'n_estimators':    [100, 300, 500, 800, 1200],
    'max_depth':       [3, 4, 5, 6, 7, 9],
    'learining_rate':  [0.01, 0.03, 0.05, 0.08, 0.1],
    'gama':            [0, 0.05, 0.1, 0.2, 0.3],
    'subsample':       [0.6, 0.7, 0.8, 0.9, 1.0],
    'colsample_bytree':[0.6, 0.7, 0.8, 0.9, 1.0],
    'reg_alpha':       [0, 0.001, 0.01, 0.1, 1],
    'reg_lambda':      [0.1, 1, 5, 10]
}

xgb_clf = xgb.XGBClassifier(
    eval_metric='logloss',
    random_state=42,
    n_jobs=-1
)
cv = StratifiedKFold(n_splits=5,shuffle=True, random_state=42)

rs = RandomizedSearchCV(
    xgb_clf,
    param_distributions=param_dist,
    n_iter=60,
    scoring='f1',
    n_jobs=1,
    cv=cv,
    random_state=42,
    verbose=2
)
rs.fit(x_train, y_train)

print("Best params:", rs.best_params_)
print("Best CV f1:", rs.best_score_)

best = rs.best_estimator_
y_pred = best.predict(x_test)
print("Tuned Accuaracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))
print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))

# 7. Feature importances
plt.figure(figsize=(8,6))

plt.barh(fi['feature'].head(20)[::-1],
         fi['importance'].head(20)[::-1])

plt.xlabel('Importance')
plt.title('Top 20 Feature Importances (XGBoost)')

plt.tight_layout()
plt.show()

#########################

WHY ACCURACY IS STUCK AT 62%
1. All models are converging to the same accuracy
You already tried:
Logistic Regression
Random Forest
XGBoost (default)
XGBoost (tuned)
GridSearch
Randomized Search
CV scores
All these models giving 60–65% is the strongest possible evidence that:
The features simply do not contain enough information to predict the 
target reliably.
Machine learning cannot create signal where none exists.
2. Your dataset is very small
Only 506 rows
After splitting: ~400 train rows
Many categorical variables → converted to many dummy variables
High dimensionality + small dataset = low generalization ability
Small datasets simply do not support high accuracy unless the problem is trivially
separable.
3. Your target variable is extremely noisy
From the dataset:
Start_Tech_Oscar is influenced by:
Critics’ ratings
Technical innovation
Production quality, VFX quality
Real Oscar jury decisions
Industry factors (production house, director reputation)
Historical award patterns
But your dataset does NOT include any of these.
You only have:
Budget
Marketing budget
IMDb rating
Duration
Gross income
A few genre dummies
3D flag

These features do NOT determine whether a film wins a technical Oscar.

So your model is predicting a complex, subjective, external process — 
using incomplete information.

→ Accuracy will naturally saturate at ~60%.
4. Cross-validation accuracy ≈ Test accuracy
This tells us:
There is no overfitting issue
There is no underfitting issue
The dataset simply contains limited predictive signal
This is good science: the model is honest.