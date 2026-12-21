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

# STEP 1: IMPORT REQUIRED LIBRARIES

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

from scipy.cluster.hierarchy import linkage, dendrogram
from sklearn.cluster import AgglomerativeClustering

# STEP 2: LOAD THE DATASET

airline1 = pd.read_excel("EastWestAirlines.xlsx")

# Preview data
print("\nFirst Five Records:\n")
print(airline1.head())

# STEP 3: EDA

print("\nData Types:\n")
print(airline1.dtypes)

print("\nShape:", airline1.shape)

print("\nSize:", airline1.size)

print("\nMissing Values:\n")
print(airline1.isnull().sum())

print("\nDuplicate Records:")
print(airline1.duplicated().sum())

print("\nColumn Names:\n")
print(airline1.columns.tolist())

# STEP 4: SUMMARY STATISTIC

print("\nSummary Statistics:\n")
print(airline1.describe())

# BUSINESS MOMENT DECISIONS

# First– Mean

print("\nMean:\n")
print(airline1.mean(numeric_only=True))
'''
The average customer balance is approximately 
73,601 miles.
The average qualifying miles are approximately 
144.
Customers have earned an average of 17,144 
bonus miles.
The average number of bonus transactions 
is approximately 12.
Customers have completed approximately 
1.37 flight transactions in the last 12 
months.
The average membership duration is 
approximately 4,119 days.
Approximately 37.03% of customers have 
received award flights.
'''

# Second  – Variance & Standard Deviation

print("\nVariance:\n")
print(airline1.var(numeric_only=True))

print("\nStandard Deviation:\n")
print(airline1.std(numeric_only=True))

# Third  – Skewness

print("\nSkewness:\n")
print(airline1.skew(numeric_only=True))


# Fourth  – Kurtosis

print("\nKurtosis:\n")
print(airline1.kurtosis(numeric_only=True))


# STEP 5: UNIVARIATE ANALYSIS (HISTOGRAMS)

airline1.select_dtypes(include="number").hist(
    figsize=(14, 10),
    bins=20,
    edgecolor="black"
)

plt.suptitle("Histograms of EastWest Airlines Dataset")

plt.tight_layout()

plt.show()
'''
Most mileage-related features are positively skewed.
Most customers have low mileage balances and bonus miles.
A few customers show very high flight activity and 
bonus transactions.
Most customers belong to Category 1 in credit card 
mileage features.
Customer enrollment duration varies across the dataset.
Most customers have not received award flights.
'''

# STEP 6: DATA PREPROCESSING

# Remove Customer ID
# Award? is excluded from clustering but retained 
# for profiling.

features = [
    "Balance",
    "Qual_miles",
    "cc1_miles",
    "cc2_miles",
    "cc3_miles",
    "Bonus_miles",
    "Bonus_trans",
    "Flight_miles_12mo",
    "Flight_trans_12",
    "Days_since_enroll"
]

# Select clustering features
airline = airline1[features].copy()

# Keep Customer ID separately
customer_id = airline1["ID#"].copy()

# Keep Award information separately
award_status = airline1["Award?"].copy()

# Handle missing values if any
airline = airline.fillna(airline.median())

print("\nSelected Features:\n")
print(airline.head())

print("\nSelected Feature Columns:")
print(airline.columns.tolist())

# STEP 7: NORMALIZATION (MIN-MAX SCALING)

# Normalize numerical data

def norm_func(i):
    return (i - i.min()) / (i.max() - i.min())

df_norm = norm_func(airline)

# Handle constant columns
df_norm = df_norm.fillna(0)

print("\nNormalized Data Summary:\n")
print(df_norm.describe())

# STEP 8: SAMPLE DATA FOR CLUSTERING

# Hierarchical clustering is computationally expensive.
# Therefore, select 1500 customer records.

sample_size = min(1500, len(df_norm))

df_sample = df_norm.sample(
    n=sample_size,
    random_state=42
)

# Keep original data for cluster profiling
airline_sample = airline.loc[df_sample.index].copy()

# Keep customer ID
customer_sample = customer_id.loc[df_sample.index]

# Keep award status
award_sample = award_status.loc[df_sample.index]

print("\nSample Data Shape:", df_sample.shape)

# STEP 9: DENDROGRAM

# Use 500 records for dendrogram visualization

dendro_size = min(500, len(df_sample))

dendro_data = df_sample.sample(
    n=dendro_size,
    random_state=42
)

z = linkage(
    dendro_data,
    method="complete",
    metric="euclidean"
)

plt.figure(figsize=(15, 8))

plt.title(
    "Hierarchical Clustering Dendrogram - EastWest Airlines"
)

plt.xlabel("Customer Index")

plt.ylabel("Distance")

dendrogram(
    z,
    leaf_rotation=0,
    leaf_font_size=8
)

plt.tight_layout()

plt.show()


# Inference:
# Dendrogram shows hierarchical relationships
# between airline customers.
#
# Large vertical distances indicate possible
# separation between customer groups.
#
# Approximately 4 clusters are selected for analysis.

# STEP 10: AGGLOMERATIVE CLUSTERING MODEL

h_complete = AgglomerativeClustering(
    n_clusters=4,
    linkage="complete",
    metric="euclidean"
)

cluster_labels = h_complete.fit_predict(df_sample)


# Attach cluster labels
airline_sample["clust"] = cluster_labels

# Attach Customer ID
airline_sample.insert(
    0,
    "ID#",
    customer_sample.values
)

# Attach Award information for profiling
airline_sample["Award?"] = award_sample.values

print("\nCluster Labels:\n")

print(airline_sample[["ID#", "clust"]].head())

# STEP 11: CLUSTER PROFILING


# Cluster-wise Mean

print("\nCluster-wise Mean:\n")

cluster_mean = airline_sample.groupby(
    "clust"
)[features + ["Award?"]].mean()

print(cluster_mean)


# Cluster-wise Standard Deviation

print("\nCluster-wise Standard Deviation:\n")

cluster_std = airline_sample.groupby(
    "clust"
)[features].std()

print(cluster_std)


# Cluster-wise Customer Count

print("\nCluster-wise Customer Count:\n")

print(
    airline_sample["clust"].value_counts().sort_index()
)


# Award Distribution by Cluster

print("\nAward Distribution by Cluster:\n")

print(
    pd.crosstab(
        airline_sample["clust"],
        airline_sample["Award?"]
    )
)

# STEP 12: CLUSTER VISUALIZATION

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=airline_sample,
    x="Balance",
    y="Bonus_miles",
    hue="clust",
    palette="viridis",
    s=50
)

plt.title("Customer Segmentation - EastWest Airlines")

plt.xlabel("Customer Balance")

plt.ylabel("Bonus Miles")

plt.show()

# STEP 13: EXPORT RESULTS

airline_sample.to_csv(
    "EastWestAirlines_Clustered.csv",
    encoding="utf-8",
    index=False
)

print("\nWorking Directory:")
print(os.getcwd())


# ============================================================
# FINAL BUSINESS INTERPRETATION
# ============================================================

'''
Cluster 0 – Customer Group 1
Analyze customer mileage balance.
Analyze bonus miles.
Analyze flight activity.

Cluster 1 – Customer Group 2
Analyze qualifying miles.
Analyze bonus transactions.
Analyze customer enrollment duration.

Cluster 2 – Customer Group 3
Analyze flight miles.
Analyze flight transactions.
Analyze award flight percentage.

Cluster 3 – Customer Group 4
Analyze customer balance.
Analyze credit card miles categories.
Analyze loyalty program participation.

Business Value:
Identifies different airline customer segments.
Helps understand frequent-flyer behaviour.
Supports targeted loyalty programs.
Helps improve customer retention.
Supports customer relationship management.

'''
print(
    "\nEDA + Agglomerative Clustering on "
    "EastWest Airlines Data Completed Successfully!"
)
