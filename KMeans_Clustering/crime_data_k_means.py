"""
CRIME DATA ANALYSIS
USING K-MEANS CLUSTERING
"""

# ============================================================
# BUSINESS UNDERSTANDING
# ============================================================

# 1. Business Problem Statement:
# Crime rates vary significantly across different states
# in the United States. Understanding crime patterns using
# multiple crime indicators simultaneously is complex.

# 2. Simplified Context of the Problem:
# Policymakers need to identify states with similar crime
# profiles to allocate law enforcement resources, plan
# interventions, and design crime prevention strategies.

# 3. Problem Identification:
# - Multiple crime indicators
# - Different data scales
# - No predefined crime categories

# 4. Business Objective:
# Maximize: Understanding of similarity among states
# Minimize: Manual and subjective comparison
# Enable: Crime pattern segmentation

# 5. Stakeholder Expectations:
# Government agencies, law enforcement departments,
# policy planners, and researchers expect interpretable clusters.

# 6. Constraints & Limitations:
# - Crime data scale differences
# - K-Means is sensitive to outliers
# - Selection of number of clusters
# - Sensitivity to initial centroids

# 7. Feasibility Check:
# Data is numerical and suitable for distance-based clustering.

# 8. Success Criteria:
# Business Success Criteria:
# - Meaningful crime-based state groupings
# - Actionable law & order insights
#
# ML Success Criteria:
# - Reasonable cluster separation
# - Stable and interpretable clusters


# ============================================================
# DATA UNDERSTANDING
# ============================================================

'''
| Feature Name | Description                       | Type       | Relevance          |
|--------------|-----------------------------------|------------|--------------------|
| State        | Name of the US state              | Nominal    | Identifier only    |
| Murder       | Murder rate per 100,000 population | Continuous | High               |
| Assault      | Assault rate per 100,000 population| Continuous | High               |
| UrbanPop     | Percentage of urban population    | Continuous | Moderate           |
| Rape         | Rape rate per 100,000 population   | Continuous | High               |
| Target       | —                                 | —          | Not applicable     |
'''

# Key Insights:
# - Dataset contains 50 US states.
# - Dataset contains 4 numerical crime indicators.
# - No target variable is required.
# - This is an unsupervised learning problem.
# - Numerical features require normalization.
# - K-Means is used to identify similar crime patterns.


# ------------------------------------------------------------
# STEP 1: IMPORT REQUIRED LIBRARIES
# ------------------------------------------------------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)


# ------------------------------------------------------------
# STEP 2: LOAD THE DATASET
# ------------------------------------------------------------

crime1 = pd.read_csv("crime_data(3).csv")

# Preview data
print(crime1.head())


# ------------------------------------------------------------
# STEP 3: BASIC EDA – STRUCTURE CHECK
# ------------------------------------------------------------

print("\nData Types:\n", crime1.dtypes)

print("\nShape:", crime1.shape)

print("Size:", crime1.size)

print("\nMissing Values:\n", crime1.isnull().sum())

print("\nDuplicate Records:", crime1.duplicated().sum())


# ------------------------------------------------------------
# STEP 4: SUMMARY STATISTICS
# ------------------------------------------------------------

print("\nSummary Statistics:\n", crime1.describe())


# ------------------------------------------------------------
# BUSINESS MOMENT DECISIONS
# ------------------------------------------------------------

# First Moment – Mean
print("\nMean:\n", crime1.mean(numeric_only=True))

# Second Moment – Variance & Std Dev
print("\nVariance:\n", crime1.var(numeric_only=True))

print("\nStd Dev:\n", crime1.std(numeric_only=True))

# Third Moment – Skewness
print("\nSkewness:\n", crime1.skew(numeric_only=True))

# Fourth Moment – Kurtosis
print("\nKurtosis:\n", crime1.kurtosis(numeric_only=True))


# ------------------------------------------------------------
# STEP 5: UNIVARIATE ANALYSIS (HISTOGRAMS)
# ------------------------------------------------------------

crime1.select_dtypes(include="number").hist(
    figsize=(10, 8),
    edgecolor="black"
)

plt.suptitle("Histograms of Crime Indicators")

plt.tight_layout()

plt.show()


# ------------------------------------------------------------
# STEP 6: DATA PREPROCESSING
# ------------------------------------------------------------

# Keep State column separately
state = crime1["Unnamed: 0"]

# Drop state column (identifier)
crime = crime1.drop(["Unnamed: 0"], axis=1)


# ------------------------------------------------------------
# STEP 7: NORMALIZATION (MIN-MAX SCALING)
# ------------------------------------------------------------

# Distance-based clustering requires normalization

def norm_func(i):
    return (i - i.min()) / (i.max() - i.min())

df_norm = norm_func(crime)

# Handle constant columns
df_norm = df_norm.fillna(0)

print("\nNormalized Data Summary:\n")

print(df_norm.describe())


# ------------------------------------------------------------
# STEP 8: ELBOW METHOD
# ------------------------------------------------------------

# Finding optimal number of clusters

TWSS = []

k_range = list(range(2, 8))

for k in k_range:

    Kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    Kmeans.fit(df_norm)

    TWSS.append(Kmeans.inertia_)


# Plot Elbow Curve

plt.figure(figsize=(10, 6))

plt.plot(k_range, TWSS, 'ro-')

plt.xlabel("Number Of Clusters")

plt.ylabel("Total Within Sum of Squares (TWSS)")

plt.title("Elbow Curve to Determine Optimal K")

plt.show()


# ------------------------------------------------------------
# STEP 9: K-MEANS CLUSTERING MODEL
# ------------------------------------------------------------

# Initially select 4 clusters.
# Change K after checking the Elbow Curve.

model = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

cluster_labels = model.fit_predict(df_norm)

# Attach cluster labels
crime["clust"] = cluster_labels

# Attach State column
crime.insert(0, "State", state.values)

print("\nStates with Cluster Labels:\n")

print(crime)


# ------------------------------------------------------------
# STEP 10: CLUSTER PROFILING
# ------------------------------------------------------------

print("\nCluster-wise Mean:\n")

crime_new = crime[["State", "Murder", "Assault",
                   "UrbanPop", "Rape", "clust"]]

print(crime_new.groupby("clust")[
    ["Murder", "Assault", "UrbanPop", "Rape"]
].mean())


print("\nCluster-wise Standard Deviation:\n")

print(crime_new.groupby("clust")[
    ["Murder", "Assault", "UrbanPop", "Rape"]
].std())


print("\nCluster-wise State Count:\n")

print(crime_new["clust"].value_counts().sort_index())


# ------------------------------------------------------------
# STEP 11: CLUSTERING PERFORMANCE METRICS
# ------------------------------------------------------------

labels = model.labels_

silhouette = silhouette_score(df_norm, labels)

db_index = davies_bouldin_score(df_norm, labels)

ch_index = calinski_harabasz_score(df_norm, labels)

print("\nClustering Performance Metrics:")

print(f"Silhouette Score: {silhouette:.4f}")

print(f"Davies-Bouldin Index: {db_index:.4f}")

print(f"Calinski-Harabasz Index: {ch_index:.4f}")


# ------------------------------------------------------------
# STEP 12: CLUSTER VISUALIZATION
# ------------------------------------------------------------

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=crime_new,
    x="Murder",
    y="Assault",
    hue="clust",
    palette="viridis",
    s=80
)

plt.title("Crime Data - K-Means Clustering")

plt.xlabel("Murder Rate")

plt.ylabel("Assault Rate")

plt.show()


# ------------------------------------------------------------
# STEP 13: EXPORT RESULTS
# ------------------------------------------------------------

crime_new.to_csv(
    "crime_KMeans.csv",
    encoding="utf-8",
    index=False
)

import os

print("\nWorking Directory:", os.getcwd())


# ------------------------------------------------------------
# FINAL BUSINESS INTERPRETATION
# ------------------------------------------------------------

'''
Cluster 0 – Crime Profile 1
• Identify states based on average murder rate.
• Compare assault and rape rates.
• Understand the overall crime pattern.

Cluster 1 – Crime Profile 2
• Identify states with similar crime indicators.
• Compare crime levels with other clusters.

Cluster 2 – Crime Profile 3
• Analyze murder, assault and rape rates.
• Identify differences in crime patterns.

Cluster 3 – Crime Profile 4
• Identify states with similar crime characteristics.
• Compare urban population and crime rates.

Business Value:
• Enables crime-based state segmentation.
• Helps optimize policing and resource allocation.
• Supports data-driven law and order decisions.
• Helps policymakers understand crime patterns.
'''


