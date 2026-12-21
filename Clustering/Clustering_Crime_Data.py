# -*- coding: utf-8 -*-
"""
Created on Fri Oct 16 09:31:51 2026

@author: DELL
"""
# ===================================================
# CRIME DATA ANALYSIS
# USING AGGLOMERITIVE (HIERACHICAL) CLUSTERING
# ===================================================

# ---------------------------------------------------
#  BUSINESS UNDERSTANDING
# ---------------------------------------------------
# 1. Business Problem Statement:
# Crime rates vary significantly across different states
# in the United States. Understanding crime patterns using
# multiple crime indicators simultaneously is complex

# 2. Simplified Context of the Problem:
# Policymakers need to identify states with similar crime
# profiles to allocate law enforcement resources, plan
# interventions, and design crime prevention startegies.

# 3. Problem Identification
# - Multiple crime indicators
# - Different data scales
# - No predefined crime categories

# 4. Business Objectives:
# Maximize: Understanding of similarity among states
# Minimize: Manual and subjective comparison
# Enable: Crime pattern segmentation

# 5. Stakeholder Expectations
# Government agencies, law enforcement departments
# policy planners, and researchers expect interpretable clusters.

# 6. Constraints & Limitations:
# - Crime data scale differences
# - Seneitivity to distance metrices
# - Subjective choice of number of clusters

# 7.Feasibility Check:
# Data is numerical and suitable for distance-based clustering.

# 8. Success Criteria:
# Business Success Criteria:
# - Meanigful crime-based state groupings
# - Stable and interpretable clusters

# ML Success Criteria:
# - Reasonable cluster separation
# - Stable and interpretable clusters

# -------------------------------------------------------------------
# DATA UNDERSTANDING
# -------------------------------------------------------------------


# STEP 1: IMPORT REQUIRED LIBRARIES

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.cluster.hierarchy import linkage, dendrogram
from sklearn.cluster import AgglomerativeClustering


# STEP 2: LOAD THE DATASET
crime1 = pd.read_csv("C:/13-Clustering/crime_data.csv")

#Preview data
print(crime1.head())

# STEP 3. BASIC EDA - STRUCTURE CHECK

print("\nData Types:\n", crime1.dtypes)
print("\nShape:", crime1.shape)
print("\Size :", crime1.size)

# STEP 4: SUMMARY STATISTICS
print("\nSummary Statistics:\n", crime1.describe)

# BUSINESS MOMENT DECISIONS

# First Moment - Mean
print("\Mean:\n", crime1.mean(numeric_only=True))

# Second Moment - Variance & Std Dev
print("\nVariance:\n", crime1.var(numeric_only=True))
print("\nStd Dev:\n", crime1.std(numeric_only=True))

# Third Moment - Skewness
print("\nSkewness:\n", crime1.skew(numeric_only=True))

# Fourth Moment - Skewness
print("\nKurtosis:\n", crime1.kurtosis(numeric_only=True))


# STEP 5: UNIVARIATE ANALYSIS (HISTOGRAMS)
crime1.select_dtypes(include="number").hist(
    figsize=(10, 8),
    edgecolor="black"
)
plt.suptitle("Histograms of Crime Indicators")
plt.tight_layout()
plt.show()



# STEP 6: DATA PREPROCESSING

#Drop state column (identifier)
crime1 = crime1.drop(['Unnamed: 0'], axis=1)

# STEP 7: NORMALIZATION (MIN-MAX SCALING)
# Distance-based clustering requires normalization

def norm_func(i):
    return (i - i.min()) / (i.max() - i.min())

df_norm = norm_func(crime1)

# Verify normalized data
print("\nNormalized Data Summary:\n", df_norm.describe())

#STEP 8: DENDROGRAM (CLUSTER TENDENCY ANALYSIS)

z = linkage(
    df_norm,
    method = "complete",
    metric="euclidean"
)


plt.figure(figsize=(15, 8))
plt.title("Hierarchical Clustering Dendrogram - Crime Data")
plt.xlabel("State Index")
plt.ylabel("Distance")

dendrogram(z, leaf_rotation=0, leaf_font_size=10)

plt.show()

# Inference
# Dendrogram suggest approximately 4 clusters

# STEP 9: AGGLOMERATIVE CLUSTERING MODEL

from sklearn.cluster import AgglomerativeClustering

h_complete = AgglomerativeClustering(
    n_clusters=4,        # Number of clustering to from
    linkage="complete",  # Complete linkage (max distance between cluster)
    metric="euclidean"   # Distance metric (replace ''affinity)
)
cluster_labels = h_complete.fit_predict(df_norm)

# Attach cluster labels
crime1['clust'] = cluster_labels
 
# STEP 10: CLUSTER PROFILING

# Recorder columns for readability
crime_new = crime1.iloc[:, [4, 0, 1, 2, 3]]  

print("\nCluster-wise Mean:\n")
print(crime_new.groupby("clust").mean()) 
# In 0 and 3 cases
print("\Cluster-wise Standard Deviation:\n")
print(crime_new.groupby("clust").std())

# Interference

# STEP 11. EXPORT RESULTS

crime_new.to_csv("crime.csv", encoding="utf-8", index=False)

import os
print("\nworking Directory",os.getcwd())
'''
Cluster 0 - High Crime States
* High murder and assault rates
* Moderate urban population
* danger regions

Cluster 1 - High Crimes States
* Higher urban population
* Low crime levels

Cluster 2 - low Crime states
* Higher urban population
* Low crime Levels

Cluster 3 - Urban High-Risk states
* High urban population
* elevated crime across all indicators
* Priority regions for crime prevevtion policies

'''