# -*- coding: utf-8 -*-
"""
Created on Tue Oct 13 10:14:11 2026

@author: DELL
"""

# UNIVERSITY PERFORMANCE ANALYSIS USING PCA

# BUSINESS UNDERSTANDING

#1. Business Problem Statement:
# Universities are evaluated using multiple performance indicators
# such as funding, research output, faculty strength, and student
# outcomes. Analyzing all these variables together is complex

# 2. Simplified Context of the Problem.
# Multiple correlated metrices make comparison difficult.
# Decision-makers need a simplified, data-driven view.

# 3. Problem Indentification
# - High dimensional data
# - Redundant information
# - Difficult benchmarking

# 4. Business Objectives
# Maximize: Understanding of similarity among universities
# Minimize: Dimensional and complexity
# Enable: Clustering and benchmarking

# 5. Stakeholder Expectations:
# Polibility, university management, funding agencies,
# and analysts expect interpretable insights

# 6.Constraints & Limitations:
# - Mixed data scales
# - Correlated variables
# - PCA interpretability

# 7. Feasibility check:
# Numerical data is available and suitable for PCA

# 8. Success Criteria:
# Business Success Creteria:
# - Clear grouping of universities
# - Actionable insights

# ML Success Criteria
# - > 80-90% variance explained
# - stable components

"Data Understandng"






# Step 1: Import Requred Libraries

import pandas as pd
import numpy as np 
import matplotlib.pyplot as plt 
import seaborn as sns


# step 2 : Load the Dataset
uni1 = pd.read_excel("C:/14-PCA_SVD/University_Clustering.xlsx")

# STEP 3: COLUMN STADARDIZATION (EDA STARTS)

#Stadardizzaing column names for consistency
uni1.columns = uni1.columns.str.lower()

# Data type
print(uni1.dtypes)

# STEP 4: SHAPE & SIZE

print("shape of dataset:",uni1.shape)
print("size of dataset:",uni1.size)

#Inferennce
#Dataset contains multiple universitis and performance indicators,
# making it suitable for multivariate analysis

# STEP 5: SUMMARY STATISTICS
uni1.describe()


# BUSINESS MOMENT DECISIONS

# First Moment: Mean
mean_values = uni1.mean(numeric_only = True)
print("\nMean (First Moment):\n",mean_values)

# second moment: variance & standard deviation
var_values = uni1.var(numeric_only=True)
std_values = uni1.std(numeric_only=True)

print("\nVariance (Second Moment):\n",var_values)
print("\nStandard Deviation (second Moment):\n",std_values)

# Third Moment: Skewness
skew_values = uni1.skew(numeric_only=True)
print("\nSkewness (Third Moment):\n", skew_values)

# Interpretation:
# +ve skew -> Few elite universities

# Fourth Moment: Kurtosis
kurt_values = uni1.kurtosis(numeric_only=True)
print("\nKurtosis (Fourth Moment):\n", kurt_values)

# Interpretation:
# Platykurtic -> Uniform spresd
# Leptokurtic -> Extreme institutions presenet

# STEP 6: UNIVARIATE ANALYSIS (HISTOGRAM)

uni1.select_dtypes(include='number').hist(
    figsize=(12,10),
    edgecolor='black'
)
plt.suptitle("Histograms of University Performance Metrics")
plt.tight_layout()
plt.show()

'''
Inference: Most universities have high SAT 
scores and graduation rates, with relatively 
low student-faculty ratios. Acceptance rates 
and expenses vary considerably across universities.
'''
 
# STEP 7: OUTLIER DETECTION (BOXPLOTS)

plt.figure(figsize=(12,6)) 
uni1.select_dtypes(include='number').boxplot(vert=False) 
plt.title("Boxplot of University Performance Indicators")
plt.show()

# Inference:
# Outliers may represent elite or special-purpose universities

# STEP 8: CORRELATION ANALYSIS
plt.figure(figsize=(10,8))
sns.heatmap(
    uni1.select_dtypes(include='number').corr(),
    annot=True,
    cmap='coolwarm'
)
'''
Inference: SAT scores and Top 10 percentages 
have a strong positive correlation with graduation
 rates, while acceptance rates show a strong 
 negative correlation with graduation rates. 
 Expenses have only a weak positive relationship
 with graduation rates.
 '''

# STEP 9: PDF & CDF ANALYSIS

num_cols = uni1.select_dtypes(include='number').columns

for col in num_cols:
    plt.figure(figsize=(12,5))
  
    # PDF
    plt.subplot(1,2,1) 
    sns.kdeplot(uni1[col], fill=True)
    plt.title(f"PDF of {col}")
    
    # CDF
    plt.subplot(1,2,2)
    sorted_vals = np.sort(uni1[col])
    y_vals = np.arange(len(sorted_vals)) / float(len(sorted_vals))
    plt.plot(sorted_vals, marker='.',linestyle='none')
    plt.title(f"CDF of {col}")
    
    plt.tight_layout()
    plt.show()
'''
Combined Inference: Most universities have high
 SAT scores, high Top 10 percentages, and graduation 
 rates, while acceptance rates and student-faculty 
 ratios are generally moderate. Expenses vary considerably. 
 The distributions of SAT, Top 10, and graduation rates
 are negatively skewed, whereas acceptance rates, 
 student-faculty ratios, and expenses are positively skewed.
'''
  
# STEP 10: MISSING VALUE CHECK
print("/nMissing Values:\n", uni1.isnull().sum())


#STEP 11 : DATA CLEANING FOR PCA

# Remove categorical column
uni = uni1.drop(["state"], axis=1)
#Univ column is not required
# Remove identifier
uni_data = uni.iloc[:, 1:]

#STEP 12: STADARDIZATION
from sklearn.preprocessing import scale
uni_scaled = scale(uni_data)

# STEP 13: PRINCIPAL COMPONENT ANALYSIS (PCA)
from sklearn.decomposition import PCA
pca = PCA(n_components=6)
pca_values = pca.fit_transform(uni_scaled)

# STEP 14: VARIANCE EXPLAINED

variance_ratio = pca.explained_variance_ratio_
cumulative_variance = np.cumsum(np.round(variance_ratio, 4) * 100)

print("Variance Explained:",variance_ratio )
print("Cumulative Variance (%):", cumulative_variance)

# STEP 15: CUMULATIVE VARIANCE PLOT

plt.plot(cumulative_variance, marker='o', color='red')
plt.xlabel("Number of Compontes")
plt.ylabel("Cumulative Variance Explained (%)")
plt.title("PCA - CUmaulative VAriance ")
plt.grid()
plt.show()
'''
Inference
- The first component explains approximately 77% of the total variance.
- The first 2 components explain approximately 90%.
- The first 3 components explain approximately 95%.
- The first 4 components explain approximately 97.5%.
- All 6 components retain approximately 100% of the variance.
'''

# STEP 16: PCA RESULT DATAFRAME

pca_df = pd.DataFrame(
    pca_values,
    columns=["PC1", "PC2", "PC3", "PC4", "PC5", "PC6"]
)
final_df = pd.concat([uni1["univ"], pca_df], axis=1)



# STEP 17: PCA VISUALIZATION
plt.figure(figsize=(12,8))
plt.scatter(final_df["PC1"], final_df["PC2"])

for i in range(len(final_df)):
    plt.text(final_df.PC1[i], final_df.PC2[i],
             final_df.univ[i], fontsize=8)

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("University Clustering using PCA")
plt.grid()
plt.show()
'''
Inference: 
The PCA scatter plot shows that universities with 
similar performance characteristics are located 
close to each other, while universities farther 
apart have different performance profiles. 
CalTech and Johns Hopkins appear distinct 
from many other universities. PCA reduces the 
original variables into two principal components, 
smaking university comparison easier.
'''