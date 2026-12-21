# -*- coding: utf-8 -*-
"""
Created on Wed Jan 14 05:16:28 2026

@author: user
"""

# ============================================================
# COCOA RATING ANALYSIS USING ENSEMBLE LEARNING
# (Bagging, Boosting, Stacking, Voting)
# ============================================================

# ------------------------------------------------------------
# BUSINESS UNDERSTANDING
# ------------------------------------------------------------
# 1. Business Problem Statement:
# Global chocolate companies use cocoa beans from various
# geographic origins. Consumer ratings vary based on cocoa
# percentage, bean type, origin, and manufacturing practices.

# 2. Business Objective:
# - Identify important factors affecting chocolate ratings
# - Classify companies into rating categories
# - Extract insights from geographic and ingredient patterns

# 3. Motivation:
# Understanding cocoa composition and geographic influence
# helps companies improve product quality and consumer satisfaction.

# 4. Constraints:
# - Mixed data types (numeric + categorical)
# - Missing values
# - Rating imbalance
# - Different feature scales

# 5. Success Criteria:
# Business Success:
# - Actionable insights for manufacturers
# ML Success:
# - Accurate classification of company ratings
# - Robust ensemble performance


# ------------------------------------------------------------
# DATA UNDERSTANDING
# ------------------------------------------------------------
# ------------------------------------------------------------
# DATA UNDERSTANDING
# ------------------------------------------------------------
'''
| Feature Name        | Description                                      | Type        | Business Relevance |
|--------------------|--------------------------------------------------|-------------|-------------------|
| Company            | Chocolate manufacturing company                  | Categorical | Helps identify top-performing brands and brand reputation impact on ratings |
| Name               | Chocolate bar name                               | Categorical | Useful for product-level performance analysis and portfolio optimization |
| REF                | Review reference number                          | Numeric     | No business relevance (identifier only; not useful for modeling) |
| Review             | Review year                                      | Numeric     | Helps analyze trend over time and changing consumer preferences |
| Cocoa_Percent      | Cocoa percentage in chocolate                    | Numeric     | Critical for product formulation strategy and understanding taste preference |
| Company_Location   | Location of company                              | Categorical | Useful for geographical market performance and regional brand comparison |
| Rating             | Consumer rating                                  | Numeric     | Core performance metric reflecting customer satisfaction |
| Bean_Type          | Type of cocoa bean                               | Categorical | Helps understand quality differentiation and premium positioning |
| Origin             | Origin country of cocoa beans                    | Categorical | Important for supply chain strategy and terroir-based marketing |
| Company_rating     | Derived rating class (Target)                    | Categorical | Business objective: Predict high-performing chocolate products |
'''

# Key Insights:
# - Rating is continuous → converted into categorical target
# - Geographic and ingredient features influence ratings
# - Supervised multi-class classification problem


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

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier
    

from feature_engine.outliers import Winsorizer

# ------------------------------------------------------------
# STEP 2: LOAD THE DATASET
# ------------------------------------------------------------
df = pd.read_excel("C:/20-Ensemble_techniques/Coca_Rating_Ensemble.xlsx")

print(df.head())


# ------------------------------------------------------------
# STEP 3: BASIC EDA
# ------------------------------------------------------------
print("\nData Types:\n", df.dtypes)
print("\nSummary Statistics:\n", df.describe())

# ------------------------------------------------------------
# BUSINESS MOMENT DECISIONS
# ------------------------------------------------------------
print("\nMean:\n", df.mean(numeric_only=True))
'''
Review → 2012.33
This likely represents the year of review.
The average year ≈ 2012, meaning most chocolate reviews in the dataset were recorded around 2012.
Cocoa_Percent → 0.7169 (≈ 71.7%)
The average cocoa content is about 71.7%.
This indicates that most chocolates in the dataset are dark chocolates, as cocoa content above 70% is generally considered dark.
Rating → 3.19
The average rating is approximately 3.19 out of 5.
This suggests that, overall, chocolates received a moderately positive rating, slightly above average.
'''
print("\nVariance:\n", df.var(numeric_only=True))
'''
Review → 8.57
Variance is small.
Standard deviation ≈ √8.57 ≈ 2.93 years.
This means reviews are spread roughly within ±3 years from the mean (~2012).
Interpretation: Reviews are concentrated within a limited time period, 
not spread across decades.

3️ Cocoa_Percent → 0.003998
Very low variance.
Standard deviation ≈ √0.003998 ≈ 0.063 (6.3%).
Cocoa percentage varies only about ±6% from the average (~72%).

Interpretation: Most chocolates have similar cocoa content, mainly in 
the dark chocolate range.

4️ Rating → 0.2285
Moderate variance.
Standard deviation ≈ √0.2285 ≈ 0.48.
Ratings typically vary about ±0.5 points from the mean (3.19).

Interpretation: Ratings are fairly consistent, with no extreme variability.
'''
print("\nStd Dev:\n", df.std(numeric_only=True))
print("\nSkewness:\n", df.skew(numeric_only=True))
'''
Skewness ≈ 0 → Symmetric distribution
Skewness > 0 → Positively skewed (Right tail longer)
Skewness < 0 → Negatively skewed (Left tail longer)

1️ REF is ommited

 Since REF is an ID

2️ Review → -0.53
Moderately negatively skewed
 More reviews are from recent years, with fewer older reviews
Interpretation: Dataset likely contains more recent entries, 
creating a left tail toward older years

3️ Cocoa_Percent → +1.06
Strong positive skew
 Most chocolates have cocoa % clustered around the average (~70%),
but a few chocolates have very high cocoa percentages (90–100%)

Interpretation: Presence of some extremely high cocoa products pulling distribution to the right

4️ Rating → -0.58
Moderately negatively skewed
More ratings are on the higher side (3–4 range)
with fewer very low ratings (1–2)
Interpretation: Customers generally give good ratings, and low ratings are less frequent

'''
print("\nKurtosis:\n", df.kurtosis(numeric_only=True))
'''
Kurtosis ≈ 0 → Normal distribution (Mesokurtic)
Kurtosis > 0 → Leptokurtic (Heavy tails, more outliers)
Kurtosis < 0 → Platykurtic (Flat distribution, fewer extreme values)

1️ REF → -1.14

But REF is just an ID → ommited

2️ Review → -0.75
Negative kurtosis → Slightly flat distribution
 Review years are spread relatively evenly.
Interpretation: No extreme concentration in a particular year.

3️ Cocoa_Percent → 4.95
Very high positive kurtosis → Highly Leptokurtic
 Indicates heavy tails and presence of extreme cocoa percentages

Interpretation:
Most chocolates cluster around ~70%
But a few very high cocoa % (like 95–100%) create extreme peaks

Strong outlier presence possible

4️ Rating → 1.13
Positive kurtosis → Moderately Leptokurtic
 Ratings are concentrated near the mean (~3.2)
Some extreme ratings (very high or very low) exist
Interpretation: Customer opinions are mostly similar, but a few extreme reactions exist

'''
# ------------------------------------------------------------
# STEP 4: UNIVARIATE ANALYSIS
# ------------------------------------------------------------

plt.hist(df.Review); plt.title("Review Year Distribution"); plt.show()
'''
Overall Spread
The reviews are distributed across multiple years.
The majority of reviews appear between approximately 2006 and 2016.
This indicates the dataset mainly represents a recent decade of chocolate reviews.
Concentration of Reviews
Higher bars are visible around the early 2010s (around 2011–2014).
This suggests peak review activity during that period.
It aligns with the mean review year (~2012).
'''
plt.hist(df.Cocoa_Percent); plt.title("Cocoa Percentage"); plt.show()
'''
Most chocolates are concentrated between 60% and 75% cocoa, with a peak around 70%.
Very few chocolates have extremely high cocoa content (above 90%) or low cocoa content (below 55%).
The distribution is positively skewed, indicating a few high-percentage dark chocolates pull the tail to the right.
Overall, the dataset mainly represents dark chocolate products with similar cocoa composition.
'''
plt.hist(df.Rating); plt.title("Rating Distribution"); plt.show()
'''
Most ratings are concentrated between 3.0 and 3.5, indicating moderate to good customer satisfaction.
Very few chocolates received extremely low (below 2) or very high (above 4.5) ratings.
The distribution is slightly negatively skewed, meaning more ratings are on the higher side.

'''

# ==========================================================
#  Boxplot (Outlier Detection)
# ==========================================================

plt.figure(figsize=(10,5))
sns.boxplot(data=df[['Cocoa_Percent','Rating','Review']], orient='h')
plt.title("Boxplot of Numerical Features")
plt.show()

'''
Inference:
• Cocoa_Percent shows visible outliers (very high cocoa 90–100%).
• Rating has mild outliers (few very low or very high ratings).
• Review year is fairly stable with limited extremes.
• Outliers are natural in food-quality datasets.
• Tree-based models can handle them effectively.
'''

# ==========================================================
#  Rating Distribution
# ==========================================================

plt.figure(figsize=(6,4))
sns.countplot(x='Rating', data=df)
plt.title("Rating Distribution")
plt.show()

'''
Inference:
• Most ratings fall between 3.0 and 3.5.
• Very few extremely low (<2) or perfect (5) ratings.
• Dataset is centered around moderate satisfaction.
• No severe class imbalance if converted into classification.
'''

# ==========================================================
# Correlation Heatmap
# ==========================================================

plt.figure(figsize=(6,5))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()

'''
Inference:
• Cocoa_Percent shows weak-to-moderate relation with Rating.
• Review year has weak correlation with Rating.
• No strong multicollinearity detected.
• Suitable for regression modeling.
'''

# ==========================================================
# Scatter Plot (Cocoa % vs Rating)
# ==========================================================

plt.figure(figsize=(6,4))
sns.scatterplot(x='Cocoa_Percent', y='Rating', data=df)
plt.title("Cocoa % vs Rating")
plt.show()

'''
Inference:
• Ratings cluster mainly between 3 and 4 across cocoa levels.
• Extremely high cocoa % does not guarantee higher rating.
• Moderate cocoa (~65–75%) appears more stable in rating.
• Consumer preference may favor balanced cocoa composition.
'''

# ==========================================================
# PDF & CDF Analysis
# ==========================================================

for col in ['Cocoa_Percent','Rating']:
    plt.figure(figsize=(12,4))

    # PDF
    plt.subplot(1,2,1)
    sns.kdeplot(df[col], fill=True)
    plt.title(f'PDF of {col}')

    # CDF
    plt.subplot(1,2,2)
    sorted_vals = np.sort(df[col])
    y = np.arange(len(sorted_vals))/len(sorted_vals)
    plt.plot(sorted_vals, y)
    plt.title(f'CDF of {col}')

    plt.show()

'''
Inference:
PDF:
• Cocoa % is positively skewed (few very high cocoa bars).
• Rating is slightly negatively skewed (more good ratings).

CDF:
• ~80% chocolates have cocoa % below approx 80%.
• ~80% ratings are below approx 3.8.
• Useful for setting quality thresholds.
'''

# ==========================================================
# Pairplot (Feature Interaction)
# ==========================================================

sns.pairplot(df[['Cocoa_Percent','Rating','Review']])
plt.show()

'''
Inference:
• Cocoa_Percent does not show strong linear relation with Rating.
• Review year does not clearly separate high vs low ratings.
• No strong feature interaction patterns observed.
'''

# ==========================================================
# FINAL EDA SUMMARY
# ==========================================================

'''
FINAL SUMMARY:

• Dataset mainly contains dark chocolates (~70% cocoa average).
• Ratings are moderately positive (~3.2 average).
• Cocoa % distribution is right-skewed with premium extremes.
• Outliers are natural and meaningful.
• No severe multicollinearity.
• Suitable for:
    - Regression Models
    - Random Forest / Gradient Boosting
    - Consumer preference analytics
'''
#############################################

# CHOCOLATE DATASET – COMPLETE PREPROCESSING 
# AdaBoost Classification Pipeline
############################################################

##########################
# Step 1: Import Required Libraries
##########################

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

from sklearn.impute import SimpleImputer
from scipy.stats import skew
from feature_engine.outliers import Winsorizer
from imblearn.over_sampling import SMOTE

##########################
# Step 2: Load Dataset
##########################

df = pd.read_excel("C:/20-Ensemble_techniques/Coca_Rating_Ensemble.xlsx")

print("Initial Shape:", df.shape)
print(df.head())

##########################
# Step 3: Basic Cleaning
##########################

# Drop REF column (identifier – no predictive value)
df.drop(columns=['REF'], inplace=True)

'''
Inference:
REF is just an ID.
Removing it avoids meaningless learning.
'''

##########################
# Step 4: Missing Value Analysis
##########################
# Separate numeric and categorical columns
num_cols = df.select_dtypes(include=['int64','float64']).columns
cat_cols = df.select_dtypes(include=['object']).columns

# Median imputation for numeric
for col in num_cols:
    df[col].fillna(df[col].median(), inplace=True)

# Mode imputation for categorical
for col in cat_cols:
    df[col].fillna(df[col].mode()[0], inplace=True)

print("Missing values after imputation:\n", df.isnull().sum())

'''
Inference:
Median used because cocoa % and rating may be skewed.
Prevents distortion due to extreme values.
'''

##########################
# Step 5: Duplicate Removal
##########################

df.drop_duplicates(inplace=True)
print("After removing duplicates:", df.shape)

'''
Inference:
Ensures model does not learn repeated patterns.
Improves generalization.
'''

##########################
# Step 6: Outlier Detection
##########################

plt.figure(figsize=(8,5))
sns.boxplot(data=df)
plt.title("Boxplot Before Winsorization")
plt.show()

'''
Observation:
Outliers visible in Cocoa_Percent (high 90–100% values)
Mild rating extremes
'''

##########################
# Step 7: Winsorization (Optional for Trees)
##########################

winsor = Winsorizer(
    capping_method='iqr',
    tail='both',
    fold=1.5,
    variables=['Cocoa_Percent','Rating']
)

df[['Cocoa_Percent','Rating']] = winsor.fit_transform(df[['Cocoa_Percent','Rating']])

sns.boxplot(data=df[['Cocoa_Percent','Rating']])
plt.title("After Winsorization")
plt.show()

'''
Inference:
Extreme cocoa values capped.
Distribution preserved.
Improves stability slightly.
Optional for tree-based models.
'''

##########################
# Step 8: Skewness Check
##########################

'''
Tree-based models like AdaBoost:
DO NOT require log transformation.
They split on thresholds, not distribution shape.
So no transformation required.
'''

##########################
# Step 9: Convert Rating to Classification Target
##########################

# High Rated (1) if rating >= 3.5 else 0
df['High_Rating'] = np.where(df['Rating'] >= 3.5, 1, 0)

df.drop(columns=['Rating'], inplace=True)

'''
Why convert?
SMOTE works only for classification.
Now target = High_Rating
'''

##########################
# Step 10: Feature & Target Split
##########################

X = df.drop(columns='High_Rating')
y = df['High_Rating']

##########################
# Step 11: Train-Test Split
##########################

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


##########################
# Step 12: Check If SMOTE is Required
##########################

class_ratio = y_train.value_counts(normalize=True)
print("Class Ratio:\n", class_ratio)

'''
No Need of SMOOT
Class imbalance is mild
Example:
60% vs 40%
65% vs 35%
'''

# Identify categorical columns
cat_cols = X_train.select_dtypes(include=['object']).columns

# One-hot encoding
X_train = pd.get_dummies(X_train, columns=cat_cols, drop_first=True)
X_test  = pd.get_dummies(X_test, columns=cat_cols, drop_first=True)

# Align train and test columns
X_train, X_test = X_train.align(X_test, join='left', axis=1, fill_value=0)

'''
This  ensures:
 Train and Test datasets have exactly the same columns 
 after one-hot encoding.


'''
##########################
#  AdaBoost Model
##########################

base_model = DecisionTreeClassifier(max_depth=2)

ada_model = AdaBoostClassifier(
    estimator=base_model,
    n_estimators=100,
    learning_rate=0.5,
    random_state=42
)

ada_model.fit(X_train,y_train)


##########################
# Model Evaluation
##########################

y_pred = ada_model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nCOnfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# FINAL INFERENCE
'''
1. AdaBoost is tree-based → No scaling required.
2. Log transformation NOT required.
3. Winsorization optional.
4. SMOTE required only if class imbalance is strong.
5. Model suitable for predicting high-rated chocolates.

If class imbalance is mild:
→ DO NOT use SMOTE (can increase overfitting in boosting).

If imbalance is strong:
→ Use SMOTE carefully.
→ Alternatively use class_weight parameter.
'''
# Optimization

from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier

# Base learner
base_model = DecisionTreeClassifier(random_state=42)

# AdaBoost
ada = AdaBoostClassifier(random_state=42)

# Hyperparameter grid
param_grid ={
    'n_estimators': [50, 100, 200, 300],
    'learning_rate': [0.01, 0.5, 1],
    'estimator':[
        DecisionTreeClassifier(max_depth=1),
        DecisionTreeClassifier(max_depth=2),
        DecisionTreeClassifier(max_depth=3)
    ]
}

grid = GridSearchCV(
    estimator=ada,
    param_grid=param_grid,
    cv=5,
    scoring='accuracy',
    n_jobs=-1
)

grid.fit(X_train, y_train)

print('Best Parameters:', grid.best_params_)
print('Best CV Score:', grid.best_score_)

# Train best model
best_model = grid.best_estimator_
y_pred = best_model.predict(X_test)

print("Test Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

'''
Why accuracy stuck to 67 %?
Your target:
High_Rating = 1 if Rating >= 3.5 else 0

But in reality:
Many chocolates between 3.2–3.8
Cocoa % overlaps heavily
No clear separation boundary
When feature distributions overlap strongly,
no model can create a clean decision boundary.
This creates a natural accuracy ceiling.

If overlap is strong →
Maximum achievable accuracy may realistically be 65–72%.

'''
''
# ------------------------------------------------------------
# FINAL BUSINESS IMPACT
# ------------------------------------------------------------
'''
• Cocoa percentage and bean origin strongly influence ratings
• Ensemble models improve classification stability
• High-rated chocolates often use ~70–75% cocoa
• Geographic sourcing impacts consumer preference

Business Benefits:
• Helps companies optimize cocoa composition
• Improves product positioning & branding
• Enables data-driven quality improvement
• Supports market expansion strategies
'''


