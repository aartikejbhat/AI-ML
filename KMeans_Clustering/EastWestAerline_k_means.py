"""
EASTWEST AIRLINES DATA ANALYSIS

"""
# BUSINESS UNDERSTANDING

# 1. Business Problem Statement:
# Airline companies have frequent-flyer customers with
# different mileage balances, bonus miles and flight activities.
# Understanding customer loyalty patterns is difficult.

# 2. Simplified Context of the Problem:
# Airlines need to identify customers with similar
# travel behaviour and loyalty program participation.

# 3. Problem Identification:
# - Different customer mileage balances
# - Different bonus miles
# - Different flight activities
# - Different loyalty program participation
# - No predefined customer segments

# 4. Business Objective:
# Maximize: Understanding customer loyalty behaviour
# Minimize: Manual customer classification
# Enable: Customer segmentation

# 5. Stakeholder Expectations:
# Airline managers, marketing teams and loyalty program
# managers expect meaningful customer groups.

# 6. Constraints & Limitations:
# - Different numerical feature scales
# - Highly skewed numerical features
# - Outliers in mileage and flight activity
# - Selection of number of clusters
# - Hierarchical clustering computational complexity

# 7. Feasibility Check:
# Dataset contains numerical customer information
# suitable for distance-based clustering.

# 8. Success Criteria:
# Business Success:
# - Identify different customer groups
# - Improve customer loyalty programs
# - Develop targeted marketing strategies
# - Improve customer retention

# ML Success:
# - Meaningful customer clusters
# - Reasonable cluster separation
# - Interpretable cluster profiles



# DATA UNDERSTANDING

'''
| Feature Name       | Description                         | Type       |
|--------------------|-------------------------------------|------------|
| ID#                | Customer identification             | Identifier |
| Balance            | Customer mileage account balance    | Continuous |
| Qual_miles         | Qualifying miles                    | Continuous |
| cc1_miles          | Credit card miles category 1        | Discrete   |
| cc2_miles          | Credit card miles category 2        | Discrete   |
| cc3_miles          | Credit card miles category 3        | Discrete   |
| Bonus_miles        | Total bonus miles                   | Continuous |
| Bonus_trans        | Bonus transactions                  | Discrete   |
| Flight_miles_12mo  | Flight miles in last 12 months      | Continuous |
| Flight_trans_12    | Flight transactions in last 12 months| Discrete  |
| Days_since_enroll  | Days since enrollment               | Continuous |
| Award?             | Award flight indicator (0 or 1)     | Binary     |
'''

# Key Insights:
# - Dataset contains 3999 customer records.
# - Dataset contains 12 numerical columns.
# - No missing values.
# - ID# is an identifier.
# - Award? is retained for cluster profiling.
# - This is an unsupervised learning problem.
# - Normalization is required for clustering.



# ------------------------------------------------------------
# STEP 1: IMPORT REQUIRED LIBRARIES
# ------------------------------------------------------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)


# ------------------------------------------------------------
# STEP 2: LOAD THE DATASET
# ------------------------------------------------------------

air1 = pd.read_excel("EastWestAirlines(7).xlsx")

# Preview data
print(air1.head())


# ------------------------------------------------------------
# STEP 3: BASIC EDA – STRUCTURE CHECK
# ------------------------------------------------------------

print("\nData Types:\n", air1.dtypes)

print("\nShape:", air1.shape) # 3999 records 12 numerical columns

print("Size:", air1.size)

print("\nMissing Values:\n", air1.isnull().sum())

print("\nDuplicate Records:", air1.duplicated().sum())


# ------------------------------------------------------------
# STEP 4: SUMMARY STATISTICS
# ------------------------------------------------------------

print("\nSummary Statistics:\n", air1.describe())


# ------------------------------------------------------------
# BUSINESS MOMENT DECISIONS
# ------------------------------------------------------------

# First Moment – Mean
print("\nMean:\n", air1.mean(numeric_only=True))

# Second Moment – Variance & Std Dev
print("\nVariance:\n", air1.var(numeric_only=True))

print("\nStd Dev:\n", air1.std(numeric_only=True))

# Third Moment – Skewness
print("\nSkewness:\n", air1.skew(numeric_only=True))

# Fourth Moment – Kurtosis
print("\nKurtosis:\n", air1.kurtosis(numeric_only=True))


# ------------------------------------------------------------
# STEP 5: UNIVARIATE ANALYSIS (HISTOGRAMS)
# ------------------------------------------------------------

air1.select_dtypes(include="number").hist(
    figsize=(12, 10),
    edgecolor="black"
)

plt.suptitle("Histograms of EastWest Airlines Dataset")

plt.tight_layout()

plt.show()


# ------------------------------------------------------------
# STEP 6: DATA PREPROCESSING
# ------------------------------------------------------------

# Keep Customer ID separately
customer_id = air1["ID#"]

# Drop ID column
air = air1.drop(["ID#"], axis=1).copy()

# Handle missing values
air = air.fillna(air.median())


# ------------------------------------------------------------
# STEP 7: NORMALIZATION (STANDARDIZATION)
# ------------------------------------------------------------

scalar = StandardScaler()

df_std = pd.DataFrame(
    scalar.fit_transform(air),
    columns=air.columns,
    index=air.index
)

print("\nStandardized Data Summary:\n")

print(df_std.describe())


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

    Kmeans.fit(df_std)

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

cluster_labels = model.fit_predict(df_std)

# Attach cluster labels
air["Cluster"] = cluster_labels

# Attach Customer ID
air.insert(0, "ID#", customer_id.values)

print("\nCustomers with Cluster Labels:\n")

print(air.head())


# ------------------------------------------------------------
# STEP 10: CLUSTER PROFILING
# ------------------------------------------------------------

print("\nCluster-wise Mean:\n")

cluster_mean = air.groupby("Cluster").mean(numeric_only=True)

print(cluster_mean)


print("\nCluster-wise Standard Deviation:\n")

cluster_std = air.groupby("Cluster").std(numeric_only=True)

print(cluster_std)


print("\nCluster-wise Customer Count:\n")

print(air["Cluster"].value_counts().sort_index())


# ------------------------------------------------------------
# STEP 11: CLUSTERING PERFORMANCE METRICS
# ------------------------------------------------------------

labels = model.labels_

silhouette = silhouette_score(df_std, labels)

db_index = davies_bouldin_score(df_std, labels)

ch_index = calinski_harabasz_score(df_std, labels)

print("\nClustering Performance Metrics:")

print(f"Silhouette Score: {silhouette:.4f}")

print(f"Davies-Bouldin Index: {db_index:.4f}")

print(f"Calinski-Harabasz Index: {ch_index:.4f}")


# ------------------------------------------------------------
# STEP 12: CLUSTER VISUALIZATION
# ------------------------------------------------------------

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=air,
    x="Balance",
    y="Bonus_miles",
    hue="Cluster",
    palette="viridis",
    s=50
)

plt.title("EastWest Airlines - K-Means Clustering")

plt.xlabel("Customer Balance")

plt.ylabel("Bonus Miles")

plt.show()


# ------------------------------------------------------------
# STEP 13: EXPORT RESULTS
# ------------------------------------------------------------

air.to_csv(
    "EastWestAirlines_KMeans.csv",
    encoding="utf-8",
    index=False
)

import os

print("\nWorking Directory:", os.getcwd())


# ------------------------------------------------------------
# FINAL BUSINESS INTERPRETATION
# ------------------------------------------------------------

'''
Cluster 0 – Customer Segment 1
• Analyze customer account balances.
• Compare bonus miles and flight transactions.
• Understand customer loyalty behaviour.

Cluster 1 – Customer Segment 2
• Identify customers with different travel patterns.
• Analyze flight miles and bonus transactions.

Cluster 2 – Customer Segment 3
• Identify customers with different loyalty activities.
• Compare account balances and qualifying miles.

Cluster 3 – Customer Segment 4
• Analyze customer enrollment duration.
• Compare award flights and travel behaviour.

Business Value:
• Enables airline customer segmentation.
• Helps identify valuable and frequent customers.
• Supports personalized loyalty programs.
• Helps improve customer retention.
• Supports data-driven marketing decisions.
'''




