# -*- coding: utf-8 -*-
"""
Created on Thu Dec 17 10:17:46 2026

@author: DELL
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load The Dataset
df = pd.read_csv("C:/11-EDA/iris.csv")

# Rename columns for consistency
df.columns = ['id','sepal_length','sepal_width',
              'petal_length','petal_width','species']

df.dtypes
#There are no categorical columns so on count plot,pie charts
#Shape and Size
print("Shape of dataset:",df.shape)
print("Size of dataset:",df.size)
#Infereence: Dataset

df.describe()
'''

| Element | Meaning | Business Use Case
| --------|------------------------------------|-----------------------------------
| Min/Max| Range of measurements | Helps define product boundaries (e.
| Q1-Q3 | Spread of middle 50% of the data | Detects variation and 
| | | design tolerance margins |
| Median| Middle point of distribution | Useful in targeting 
| | | "typical" customers or scenarios |
| IQR | Q3 - Q1 (compactness of majority values)|
| | Important for understanding product consistency |
'''


#---------------Business Moment Decisions------------#
# 1First Moment: Mean(Central Tendency)
mean_values = df.mean(numeric_only=True)
print("\nMean (First Moment):\n",mean_values)


# 2 Second Moment: Variance/Standard Deviation (Dispersion)
var_Values = df.var(numeric_only=True)
std_values = df.std(numeric_only=True)
print("\nVariance (Second Moment:\n",var_Values)
print("\nStndard Deviation (Second Moment):\n",std_values)

skew_values = df.skew(numeric_only=True)
print("\nSkewness (Third Moment):\n",skew_values)
# Inference: All features have low skewness,indicating near-normal distribution
Feature            skewness   Insight (short)
------------------ --------   ----------------
**Sepal Length**   +0.315     **Slight right skew**-> More flowers with **shorter**
**Sepal Width**    +0.334     **Slight right skew **-> More flowers with **narrow**
**Petal Length**  -0.274      **Slight left skew** -> More flowers with **longer**
**Petal Width**   -0.105      **Nearly symmetric** -> Distribut is **almost**

# Fourth Moment: Kurtosis (Peakedness)
kurt_values = df.kurtosis(numeric_only=True)
print("\nKurtosis(Fourth Moment):\n",kurt_values)

Mesokurtic (kurtosis = 0)
Noraml distribution
Moderate peak and tail thickness
Example: Standard bell curve (Gaussian distribution)
Leptokurtic (Kurtosisi > 0)
Heavy-taild distribution
High peak and more outliers
Data is clusterd near the mean,
but has extream values in tails
Platykurtic(Kurtosis  < 0)
Flat distribution
Broad peak and fewer outliers
Tails are lighter; values are more uniformaly spread.d

sns.histplot(df.sepal_length,kde=True)
'''
The histogram shows a roughly bell-shaped (unimodal) curve -
somewhat close to a normal distribution,
but slightly right-skewed (Longer tail on the right).
Thise means most flower hvave moderate sepal Lengths,
with fewer having very short or very Long sepals.
'''

sns.histplot(df.petal_length,kde=True)
'''
The histogram is biomdal,meaning it has two distinct peaks
Thise indicates that petal Length values group into two separate
clusters Likely corresponding to different Iris species

The first peak is around 1-2 cm.
The second peak is around 4-5 cm.

'''

sns.histplot(df.petal_width,kde=True)
'''
The histogram is biomdal, Showing two distinct peaks.
This means ther are Two groups of flowers with clearly
different petal widths - corresponding to differnt
species of Iris
'''
# Scatter Plot: Sepal dimensions
sns.scatterplot(data=df, x='sepal_length',y='sepal_width',hue='species')
plt.title("Scatter Plot: Sepal Length vs Sepal Width")
plt.show()

print(df.columns)
# Inference: Shows overlap among species using sepal dimensions - may not be 
''' 
Iris-setosa (blue dots):
Clearly forms a separate cluster on the left.
Has shorter sepal length (≈ 4.5–5.5 cm) and wider sepal width (≈ 3.0–4.5 cm).
Distinctly different from the other two species — well-separated.

2. Iris-versicolor (orange dots):
Lies in the mid-range for both length and width.
Sepal length: ≈ 5.0–7.0 cm
Sepal width: ≈ 2.0–3.4 cm
Moderate overlap with Iris-virginica,
 but still forms a rough cluster.

3. Iris-virginica (green dots):
Longest sepal length (≈ 6.0–7.9 cm).
Sepal width is more spread out, often overlapping with versicolor.
Difficult to separate from versicolor using only these two features.
'''
# Join plot with species hue
sns.jointplot(data=df, x="sepal_length", y="sepal_width",hue="species")
plt.suptitle("Joint plot with Species Hue",y=1.02)
plt.show()
'''
Inferense: Shows that setosa is clearly separable
    The Varsocak flower are separted
    and other two flower overlap
'''

# Pair Plot
sns.pairplot(df.drop(columns='id'),hue="species")
plt.suptitle("Pair Plot of All Features",y=1.02)
plt.show()

'''
Inferense: In this digram only import for petal length and petal width
not nessary petal width
'''

#Boxplot : Detect outliers

plt.figure(figsize=(10,6))
sns.boxenplot(data=df.drop(columns=['id']),orient='h')
plt.title("Boxplot of All Features")
plt.show()
'''
Inference: No siginificant Outliers:
    setosa has distictly
# Smaller lenght (Top Blue Box)
Symmetrically Distribution
'''

#Heatmap (Correlation)
plt.figure(figsize=(8,6))
sns.heatmap(df.drop(columns='id').corr(numeric_only=True),
            annot=True, cmap='coolwarm')
plt.title("Feature Correlation Heatmap")
plt.show()
'''
Inferense: Petal length and petal petal width have a postive correlation
'''

# PDF and CDF  for each feature
num_cols = df.select_dtypes(include=np.number).columns.drop('id')

for col in num_cols:
    plt.figure(figsize=(12,5))
    
    #PDF
    plt.subplot(1,2,1)
    sns.kdeplot(df[col],fill=True, color='blue')
    plt.title(f'PDF of {col}')
    plt.xlabel(col)
    plt.ylabel('Density')
    
    #CDF
    plt.subplot(1,2,2)
    sorted_vals = np.sort(df[col])
    y_vals = np.arange(len(sorted_vals))/ float(len(sorted_vals))
    plt.plot(sorted_vals, y_vals, marker='.', linestyle='none', color='green')
    plt.title(f'CDF of {col}')
    plt.xlabel(col)
    plt.ylabel('Cumulative Probability')
    
    plt.tight_layout()
    plt.show()
    
'''
Inferense:
    In thise graph show comparision of CDF and PDF
'''

from sklearn.ensemble import StackingClassifier as SKStacking
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn import model_selection
from sklearn import datasets

iris = datasets.load_iris()
X, y = iris.data[:, 1:3], iris.target

estimators = [
    ('knn', KNeighborsClassifier(n_neighbors=1)),
    ('rf', RandomForestClassifier(random_state=1)),
    ('gnb', GaussianNB()),
]
stack = SKStacking(estimators=estimators,
                   final_estimator=LogisticRegression(max_iter=500),
                   cv=3) # how the meta-featurs are created

scores = model_selection.cross_val_score(stack, X, y, cv=3, scoring='accuarcy')
print("Stacking (sklearn) CV accuracy:", scores.mean())
