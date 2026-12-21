# -*- coding: utf-8 -*-
"""
Created on Mon Dec 14 10:07:05 2026

@author: DELL
"""

# ============================================================
# MOVIES CLASSIFICATION USING ENSEMBLE LEARNING
# ( GradientBoosting)
# ============================================================

# ------------------------------------------------------------
# BUSINESS UNDERSTANDING
# ------------------------------------------------------------

# 1. Business Problem Statement:
# The movie industry invests significant money in movie
# production, marketing, actors, directors, and distribution.
#
# However, movie outcomes can vary depending on production
# quality, marketing strategies, audience interest, movie
# genre, cast ratings, and distribution coverage.
#
# Production companies need to understand which factors
# are associated with successful movie outcomes.


# 2. Business Objective:
# - Identify important factors affecting movie outcomes.
# - Analyze the relationship between movie features
#   and the target variable.
# - Understand the impact of marketing and production expenses.
# - Analyze the influence of actors, directors, and critics.
# - Classify movies into two target categories.
# - Build an accurate classification model using
#   ensemble learning algorithms.

# 3. Constraints:
# - Mixed data types (numerical + categorical).
# - Different numerical feature scales.
# - Possible outliers in financial and marketing features.
# - Skewed numerical distributions.
# - Limited dataset size (506 observations).
# - Potential data leakage if post-release information
#   such as Collection is used for pre-release prediction.


# 4. Success Criteria:

# Business Success:
# - Identify important movie-related factors.
# - Understand movie performance patterns.
# - Generate useful insights for production companies.

# ML Success:
# - Achieve good classification accuracy.
# - Improve prediction performance using ensemble methods.
# - Compare Bagging, Boosting, Stacking, and Voting.
# - Evaluate models using Precision, Recall, F1-score,
#   Confusion Matrix, and ROC-AUC.


# ------------------------------------------------------------
# DATA UNDERSTANDING
# ------------------------------------------------------------

'''
| Feature Name          | Description                          | Type        | Business Relevance |
|-----------------------|--------------------------------------|-------------|--------------------|
| Marketing expense     | Money spent on movie promotion       | Numeric     | Helps analyze the impact of marketing investment |
| Production expense    | Money spent on movie production      | Numeric     | Helps understand production cost |
| Multiplex coverage    | Multiplex coverage measure           | Numeric     | Helps analyze movie distribution coverage |
| Budget                | Movie budget                         | Numeric     | Helps understand financial investment |
| Movie_length          | Duration of the movie                | Numeric     | Helps analyze the relationship between movie duration and outcome |
| Lead_ Actor_Rating    | Rating of lead actor                 | Numeric     | Helps evaluate the influence of lead actor ratings |
| Lead_Actress_rating   | Rating of lead actress               | Numeric     | Helps evaluate the influence of lead actress ratings |
| Director_rating       | Rating of movie director              | Numeric     | Helps analyze director-related influence |
| Producer_rating       | Rating of movie producer              | Numeric     | Helps analyze producer-related influence |
| Critic_rating         | Rating given by movie critics        | Numeric     | Helps understand critical reception |
| Trailer_views         | Number of movie trailer views        | Numeric     | Helps measure audience interest |
| 3D_available          | Indicates whether movie is in 3D     | Categorical | Helps compare 3D and non-3D movies |
| Time_taken            | Time-related recorded feature        | Numeric     | Helps investigate time-related patterns |
| Twitter_hastags       | Twitter hashtag activity measure     | Numeric     | Helps understand social media popularity |
| Genre                 | Category of movie                    | Categorical | Helps compare movie genre performance |
| Avg_age_actors        | Average age of actors                | Numeric     | Helps analyze actor age patterns |
| Num_multiplex         | Number of multiplexes                 | Numeric     | Helps analyze movie screening coverage |
| Collection            | Movie collection amount              | Numeric     | Helps evaluate financial performance |
| Start_Tech_Oscar      | Target classification variable       | Categorical*| Used to predict movie outcome category |
'''

# ------------------------------------------------------------
# KEY INSIGHTS
# ------------------------------------------------------------

# - Dataset contains 506 movie observations and 19 columns.
# - There are 18 independent variables and one dependent
#   variable (Start_Tech_Oscar).
# - Numerical and categorical features are available.
# - Genre and 3D_available are categorical features.
# - Marketing expense, Production expense, Budget,
#   Collection, and Trailer_views represent financial
#   and marketing-related information.
# - Actor, actress, director, producer, and critic ratings
#   provide information about movie-related ratings.
# - Start_Tech_Oscar is the target variable containing
#   two classes: 0 and 1.
# - Target distribution:
#       Class 0 = 230 records
#       Class 1 = 276 records
# - No missing values are present in the dataset.
# - No duplicate records are present in the dataset.
# - Marketing expense and Twitter_hastags show
#   strong positive skewness.
# - Collection has the highest positive correlation
#   among the numerical input features with the target
#   (approximately 0.155).
# - Possible outliers are present in some numerical features.
# - Supervised Binary Classification problem.
# - Ensemble Learning can be applied to improve
#   classification performance.

# ------------------------------------------------------------
# STEP 1: IMPORT REQUIRED LIBRARIES
# ------------------------------------------------------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix

# ------------------------------------------------------------
# STEP 2: LOAD THE DATASET
# ------------------------------------------------------------
df = pd.read_csv("C:/20-Ensemble_techniques/movies_classification.csv")

print(df.head())

# ------------------------------------------------------------
# STEP 3: BASIC EDA
# ------------------------------------------------------------
print("\nData Types:\n",df.dtypes)
print("\nSummary Statitics:\n",df.describe())

# ------------------------------------------------------------
# BUSINESS MOMENT DECISIONS
# ------------------------------------------------------------
print("\nMean:\n",df.mean(numeric_only=True))
'''
Inference: The dataset shows that movies have an 
average rating of around 8, average duration of 
142 minutes, and average collection of approximately 
45,058. Class 1 represents around 54.55% of 
observations
'''
print("\nVariance:\n",df.var(numeric_only=True))
'''
Inference: Budget, Collection, Trailer_views, and 
Marketing expense show high variance, indicating 
significant differences among movies.
Ratings and Multiplex coverage show comparatively 
low variance, indicating more consistent
values
'''
print("\nStd Dev:\n", df.std(numeric_only=True))
print("\nSkewness:\n", df.skew(numeric_only=True))
'''
Inference
- Marketing expense: High variation in marketing expenditure.
- Production expense: Low variation in production expenses.
- Multiplex coverage: Values are closely distributed.
- Budget: Moderate variation in movie budgets.
- Movie_length: Movies show variation in duration.
- Actor, Actress, Director and Producer ratings: Ratings show 
  relatively low variation.
- Critic_rating: Critic ratings are comparatively consistent.
- Trailer_views: Considerable variation in trailer views.
- Time_taken: Shows variation in recorded time.
- Twitter_hastags: Social media activity varies considerably.
- Avg_age_actors: Shows variation in actors' average age.
- Num_multiplex: Multiplex counts show considerable variation.
- Collection: Significant variation in movie collections.
- Start_Tech_Oscar: Shows variation between the two target classes.
Skewness 
- Marketing expense (5.22): Highly positively skewed.
- Production expense (0.29): Approximately symmetrical.
- Multiplex coverage (-0.73): Negatively skewed.
- Budget (0.40): Slightly positively skewed.
- Movie_length (-0.59): Negatively skewed.
- Actor, Actress, Director and Producer ratings: Negatively skewed.
- Critic_rating (0.17): Approximately symmetrical.
- Trailer_views (-0.84): Negatively skewed.
- Time_taken (-0.48): Negatively skewed.
- Twitter_hastags (13.79): Extremely positively skewed.
- Avg_age_actors (0.01): Approximately symmetrical.
- Num_multiplex (0.53): Positively skewed.
- Collection (1.11): Positively skewed.
- Start_Tech_Oscar (-0.18): Approximately symmetrical.

Marketing expense and Twitter_hastags show extreme positive 
skewness, while several rating features and Trailer_views show negative skewness.
Financial and marketing features have considerable variability.
'''
print("\nKurtosis:\n",df.kurtosis(numeric_only=True))
'''
Inference
1. Marketing expense (37.13): Extremely high positive kurtosis, 
   indicating heavy tails and possible extreme outliers.
2. Twitter_hastags (214.23): Extremely high kurtosis, 
   indicating extreme values and heavy tails.
3. Budget (1.89): Positive kurtosis, indicating 
   heavy tails.
4. Time_taken (1.21): Leptokurtic distribution with 
   possible extreme values.
5. Collection (1.52): Positive kurtosis, indicating
   heavy tails and possible outliers.

Overall : Marketing expense and Twitter_hastags 
show extremely high kurtosis, suggesting potential 
extreme outliers. These features need further 
investigation before model building.
'''

# ------------------------------------------------------------
# STEP 4: UNIVARIATE ANALYSIS
# ------------------------------------------------------------

plt.hist(df['Start_Tech_Oscar']); plt.title('Start_Tech_Oscar'); plt.show()

'''
Inference:The target variable `Start_Tech_Oscar` has two 
classes (0 and 1). Class 1 has slightly higher frequency 
than class 0, indicating a nearly balanced dataset.
'''

plt.hist(df['Genre']); plt.title('Genre'); plt.show()

plt.hist(df['Trailer_views']); plt.title('Trailer_views'); plt.show()
'''
Inference:The `Trailer_views` distribution is slightly 
negatively skewed. Most movies have trailer views 
between 400,000 and 520,000, with fewer movies having
lower views.
'''

# ==========================================================
#  Boxplot (Outlier Detection)
# ==========================================================
plt.boxplot(df['Twitter_hastags']); plt.title('Twitter_hastags'); plt.show()
plt.boxplot(df['Collection']); plt.title('Collection'); plt.show()
plt.boxplot(df['Budget']); plt.title('Budget'); plt.show()
plt.boxplot(df['Trailer_views']); plt.title('Trailer_views'); plt.show()
plt.boxplot(df['Time_taken']); plt.title('Time_taken'); plt.show()

# ==========================================================
# CORRELATION ANALYSIS
# ==========================================================

corr = df.corr(numeric_only=True)

plt.figure(figsize=(15,10))
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.show()

# ==========================================================
# DATA PREPROCESSING
# MISSING VALUE CHECK
# ==========================================================

print(df.isnull().sum())
print(df.isnull().sum().sum())

# Numerical columns - Median
for col in df.select_dtypes(include=['int64','float64']).columns:
    if col != 'Start_Tech_Oscar':
        df[col] = df[col].fillna(df[col].median())

# ==========================================================
# DUPLICATE VALUE CHECK
# ==========================================================

print("Duplicate values:", df.duplicated().sum())

df = df.drop_duplicates()

print("Shape:", df.shape)


# Categorical columns - Mode
for col in df.select_dtypes(include=['object']).columns:
    df[col] = df[col].fillna(df[col].mode()[0])

# ==========================================================
# LABEL ENCODING
# ==========================================================

df = pd.get_dummies(df, columns=['Genre', '3D_available'],
                    drop_first=True, dtype=int)

print(df.head())

# ==========================================================
# INPUT AND OUTPUT
# ==========================================================

X = df.drop('Start_Tech_Oscar', axis=1)

y = df['Start_Tech_Oscar']

print(X.shape)
print(y.shape)

# ==========================================================
# TRAIN TEST SPLIT
# ==========================================================

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(X_train.shape)
print(X_test.shape)

# ==========================================================
# STANDARD SCALER
# ==========================================================

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)
import pandas as pd
df=pd.read_csv("C:/20-Ensemble_techniques/movies_classification.csv")
df.head()
df.columns
df.dtypes
# There are two columns of object type
df=pd.get_dummies(df,columns=["3D_available","Genre"],drop_first=True)
#############
#Assign input and output
predictors=df.loc[:,df.columns!="Start_Tech_Oscar"]
target=df["Start_Tech_Oscar"]
#################
# train_test_split
from sklearn.model_selection import train_test_split
X_train,X_test,y_train,y_test=train_test_split(predictors,
                                               target,test_size=0.2,random_state=0)
from sklearn.ensemble import GradientBoostingClassifier
grand_boost=GradientBoostingClassifier()

grand_boost.fit(X_train,y_train) 

# Evalution of modle
pred1=grand_boost.predict(X_test)
from sklearn.metrics import accuracy_score,confusion_matrix
accuracy_score(y_test,pred1)
confusion_matrix(y_test,pred1)
##################
# Evalution of trainig data
pred2=grand_boost.predict(X_train)
accuracy_score(y_train,pred2)
################################
###let us change the hyper parameters
grand_boost1=GradientBoostingClassifier(learning_rate=0.2,
                                        n_estimators=5000,max_depth=1)
'''
learning_rate=0.02
Controls how much each new tree contributes to the overall prediction.
Lower value → slower learning, but potentially better accuracy.
Works well with larger n_estimators.
n_estimators=5000
Number of boosting rounds (or trees).
Since learning_rate is small, more trees are needed to fit the data.
max_depth=1
Each tree is a shallow tree (decision stump).
Learns only simple rules (1 split per tree).
This helps the model learn gradually and avoid overfitting.
'''

grand_boost1.fit(X_train,y_train)
'''
Trains the GradientBoostingClassifier on the features and target.
Each errors is built sequentially to correct
the error of previous model.
After 5000 trees, you get the final boosted model.
'''
##########################
from sklearn.metrics import accuracy_score,confusion_matrix
pred3=grand_boost1.predict(X_test)
accuracy_score(y_test,pred3)
confusion_matrix(y_test,pred3)
#####################
## Evalution on traing data
pred4=grand_boost1.predict(X_train)
accuracy_score(y_train,pred4)
###################################
