# -*- coding: utf-8 -*-
"""
Created on Sat Nov 27 21:39:39 2026

@author: DELL
"""

"""
AUTO INSURANCE DATA ANALYSIS
K-MEANS CLUSTERING
"""

# 1. BUSINESS UNDERSTANDING

# Business Problem Statement:
# Insurance companies have customers with different income,
# premium amounts, claims and policy details.

# Simplified Context:
# Insurance companies need to identify customers with
# similar insurance and financial characteristics.

# Problem Identification:
# - Different customer financial profiles
# - Different insurance premium amounts
# - Different claim histories
# - No predefined customer groups

# Business Objective:
# Maximize: Understanding of customer segments
# Minimize: Manual customer classification
# Enable: Customer segmentation

# Stakeholder Expectations:
# Insurance companies, marketing teams and managers
# expect meaningful customer groups.

# Constraints & Limitations:
# - Different numerical data scales
# - Missing values
# - Computational cost of hierarchical clustering
# - Selection of number of clusters

# Feasibility Check:
# Numerical customer data is suitable for
# distance-based clustering.

# Success Criteria:
# Business Success:
# - Identify different customer segments
# - Understand customer insurance behaviour
# - Improve marketing strategies

# ML Success:
# - Meaningful cluster separation
# - Interpretable customer groups

# 2. DATA UNDERSTANDING
'''
| Feature Name                    | Description                  | Type                    | Relevance                                      |
|---------------------------------|------------------------------|-------------------------|------------------------------------------------|
| Customer                        | Customer ID                  | Quantitative, Nominal   | Irrelevant, ID does not provide useful information |
| State                           | Customer state               | Qualitative, Nominal    | Relevant, identifies customer location         |
| Customer Lifetime Value         | Estimated customer value     | Quantitative, Continuous| Relevant, measures customer value              |
| Response                        | Marketing response           | Qualitative, Nominal    | Relevant, identifies customer response         |
| Coverage                        | Insurance coverage           | Qualitative, Ordinal    | Relevant, identifies coverage level            |
| Education                       | Education level               | Qualitative, Ordinal    | Relevant, describes education level            |
| Effective To Date               | Policy effective date        | Temporal, Date          | Relevant, provides policy date information     |
| EmploymentStatus                | Employment status            | Qualitative, Nominal    | Relevant, identifies employment category       |
| Gender                          | Customer gender              | Qualitative, Nominal    | Relevant, describes customer profile           |
| Income                          | Annual income                | Quantitative, Continuous| Relevant, represents financial status          |
| Location Code                   | Customer location            | Qualitative, Nominal    | Relevant, identifies customer location type    |
| Marital Status                  | Marital status               | Qualitative, Nominal    | Relevant, describes customer profile           |
| Monthly Premium Auto            | Monthly insurance premium    | Quantitative, Continuous| Relevant, measures monthly premium             |
| Months Since Last Claim         | Last claim duration          | Quantitative, Discrete  | Relevant, represents claim history             |
| Months Since Policy Inception   | Policy duration              | Quantitative, Discrete  | Relevant, measures policy duration             |
| Number of Open Complaints       | Open complaints              | Quantitative, Discrete  | Relevant, indicates customer complaints        |
| Number of Policies              | Number of policies           | Quantitative, Discrete  | Relevant, measures policy ownership            |
| Policy Type                     | Type of policy               | Qualitative, Nominal    | Relevant, identifies policy type               |
| Policy                          | Policy category              | Qualitative, Nominal    | Relevant, identifies policy category           |
| Renew Offer Type                | Renewal offer                | Qualitative, Nominal    | Relevant, identifies renewal offer             |
| Sales Channel                   | Sales channel                | Qualitative, Nominal    | Relevant, identifies sales method              |
| Total Claim Amount              | Total claim amount           | Quantitative, Continuous| Relevant, measures insurance claim amount     |
| Vehicle Class                   | Vehicle category             | Qualitative, Nominal    | Relevant, identifies vehicle category          |
| Vehicle Size                    | Vehicle size                 | Qualitative, Ordinal    | Relevant, describes vehicle size               |

Key Insights:
- Dataset contains 9134 customer records.
- Dataset contains 24 features.
- Dataset contains numerical and categorical columns.
- No target variable is required.
- This is an unsupervised learning problem.
- K-Means Clustering is used for customer segmentation.
- Numerical features require normalization.
'''
# ============================================================
# STEP 1: IMPORT REQUIRED LIBRARIES
# ============================================================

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


# STEP 2: LOAD THE DATASET

auto1 = pd.read_csv("AutoInsurance.csv")

print("\nFirst Five Records:\n")
print(auto1.head())


# STEP 3: BASIC EDA

print("\nData Types:\n")
print(auto1.dtypes)

print("\nShape:", auto1.shape) #(9134, 24)

print("\nSize:", auto1.size) #219216

print("\nColumn Names:\n")
print(auto1.columns)

print("\nMissing Values:\n")
print(auto1.isnull().sum()) #No Missing present

print("\nDuplicate Records:", auto1.duplicated().sum())
# 0 Duplicates Records

# ============================================================
# STEP 4: SEPARATE NUMERICAL AND CATEGORICAL COLUMNS
# ============================================================

# Separate Numerical Columns

num_cols = auto1.select_dtypes(include=np.number).columns

# Separate Categorical Columns

cat_cols = auto1.select_dtypes(include=["object", "category"]).columns

print("\nNumerical Columns:\\n")
print(list(num_cols))

print("\nCategorical Columns:\\n")
print(list(cat_cols))

# ============================================================
# NUMERICAL COLUMN SUMMARY 
# ============================================================

print("\nNUMERICAL COLUMN SUMMARY\\n")

for col in num_cols:

    print("\n" + "-"*50)
    print("Column:", col)
    print("-"*50)

    print(auto1[col].describe())
'''
Column: Customer Lifetime Value

count     9134.000000
mean      8004.940475
std       6870.967608
min       1898.007675
25%       3994.251794
50%       5780.182197
75%       8962.167041
max      83325.381190
Name: Customer Lifetime Value, dtype: float64

Mean (8,004.94): The average lifetime value of customers is around 8,005.
Median (5,780.18): The middle customer value is around 5,780.
Standard deviation (6,870.97): Customer Lifetime Values are spread out considerably.
Maximum (83,325.38): A few customers may have very high lifetime values.
Distribution: Since the mean is greater than the median and the maximum is very large, the data is likely positively skewed (right-skewed).

Column: Income
count     9134.000000
mean     37657.380009
std      30379.904734
min          0.000000
25%          0.000000
50%      33889.500000
75%      62320.000000
max      99981.000000
Name: Income, dtype: float64

Column: Monthly Premium Auto

count    9134.000000
mean       93.219291
std        34.407967
min        61.000000
25%        68.000000
50%        83.000000
75%       109.000000
max       298.000000
Name: Monthly Premium Auto, dtype: float64

Column: Months Since Last Claim

count    9134.000000
mean       15.097000
std        10.073257
min         0.000000
25%         6.000000
50%        14.000000
75%        23.000000
max        35.000000
Name: Months Since Last Claim, dtype: float64

Column: Months Since Policy Inception

count    9134.000000
mean       48.064594
std        27.905991
min         0.000000
25%        24.000000
50%        48.000000
75%        71.000000
max        99.000000
Name: Months Since Policy Inception, dtype: float64

Column: Number of Open Complaints

count    9134.000000
mean        0.384388
std         0.910384
min         0.000000
25%         0.000000
50%         0.000000
75%         0.000000
max         5.000000
Name: Number of Open Complaints, dtype: float64

Column: Number of Policies

count    9134.000000
mean        2.966170
std         2.390182
min         1.000000
25%         1.000000
50%         2.000000
75%         4.000000
max         9.000000
Name: Number of Policies, dtype: float64

Column: Total Claim Amount

count    9134.000000
mean      434.088794
std       290.500092
min         0.099007
25%       272.258244
50%       383.945434
75%       547.514839
max      2893.239678
Name: Total Claim Amount, dtype: float64
'''
# ============================================================
# STEP 6: BUSINESS MOMENT DECISIONS
# ============================================================

# First Moment – Mean

print("\nMean:\n")
print(auto1.mean(numeric_only=True))
'''
Customer Lifetime Value           8004.940475
Income                           37657.380009
Monthly Premium Auto                93.219291
Months Since Last Claim             15.097000
Months Since Policy Inception       48.064594
Number of Open Complaints            0.384388
Number of Policies                   2.966170
Total Claim Amount                 434.088794
'''

# Second Moment – Variance

print("\nVariance:\n")
print(auto1.var(numeric_only=True))
'''
Customer Lifetime Value          4.721020e+07
Income                           9.229386e+08
Monthly Premium Auto             1.183908e+03
Months Since Last Claim          1.014705e+02
Months Since Policy Inception    7.787443e+02
Number of Open Complaints        8.287982e-01
Number of Policies               5.712969e+00
Total Claim Amount               8.439030e+04

'''
# Standard Deviation

print("\nStandard Deviation:\n")
print(auto1.std(numeric_only=True))
'''
Customer Lifetime Value           6870.967608
Income                           30379.904734
Monthly Premium Auto                34.407967
Months Since Last Claim             10.073257
Months Since Policy Inception       27.905991
Number of Open Complaints            0.910384
Number of Policies                   2.390182
Total Claim Amount                 290.500092
'''

# Third Moment – Skewness

print("\nSkewness:\n")
print(auto1.skew(numeric_only=True))
'''
Customer Lifetime Value          3.032280
Income                           0.286887
Monthly Premium Auto             2.123546
Months Since Last Claim          0.278586
Months Since Policy Inception    0.040165
Number of Open Complaints        2.783263
Number of Policies               1.253333
Total Claim Amount               1.714966
'''
# Fourth Moment – Kurtosis

print("\nKurtosis:\n")
print(auto1.kurtosis(numeric_only=True))
'''
Customer Lifetime Value          13.823533
Income                           -1.094326
Monthly Premium Auto              6.193605
Months Since Last Claim          -1.073668
Months Since Policy Inception    -1.133046
Number of Open Complaints         7.749308
Number of Policies                0.363157
Total Claim Amount                5.979401
'''

# ============================================================
# STEP 7: UNIVARIATE ANALYSIS - HISTOGRAMS
# ============================================================

auto1.select_dtypes(include="number").hist(
    figsize=(14, 10),
    edgecolor="black"
)

plt.suptitle("Histograms of AutoInsurance Dataset")

plt.tight_layout()

plt.show()
'''
Customer Lifetime Value: Most customers have low CLV; the distribution is 
right-skewed.
Income: Income varies widely and is unevenly distributed.
Monthly Premium Auto: Most premiums are low; right-skewed.
Months Since Last Claim: Claim periods vary across customers.
Months Since Policy Inception: Relatively uniform distribution.
Open Complaints: Most customers have zero complaints right-skewed.
Number of Policies: Most customers have 1–3 policies right-skewed.
Total Claim Amount: Most claims are low; right-skewed.
'''


# ============================================================
# STEP 8: DATA PREPROCESSING
# ============================================================

from sklearn.preprocessing import OneHotEncoder

# 1. Separate Numerical and Categorical Columns

num_cols = auto1.select_dtypes(include=np.number).columns.tolist()

cat_cols = auto1.select_dtypes(
    include=["object", "category"]
).columns.tolist()

print("\nNumerical Columns:")
print(num_cols)

print("\nCategorical Columns:")
print(cat_cols)


# 2. Keep Customer ID Separately

customer_id = auto1["Customer"]


# 3. Select Important Numerical Features

features = [
    "Customer Lifetime Value",
    "Income",
    "Monthly Premium Auto",
    "Months Since Last Claim",
    "Months Since Policy Inception",
    "Number of Open Complaints",
    "Number of Policies",
    "Total Claim Amount"
]

numerical_data = auto1[features].copy()


# 4. Handle Missing Values in Numerical Data

numerical_data = numerical_data.fillna(
    numerical_data.median()
)


# 5. Select Categorical Columns
# Exclude Customer ID

categorical_features = [
    col for col in cat_cols
    if col != "Customer"
]

categorical_data = auto1[categorical_features].copy()


# 6. Handle Missing Values in Categorical Data

for col in categorical_data.columns:
    categorical_data[col] = categorical_data[col].fillna(
        categorical_data[col].mode()[0]
    )


# 7. Apply One-Hot Encoding

categorical_encoded = pd.get_dummies(
    categorical_data,
    dtype=int
)


# 8. Display Encoded Data

print("\nCategorical Data Before Encoding:")
print(categorical_data.head())

print("\nCategorical Data After Encoding:")
print(categorical_encoded.head())


# 9. Display Final Shapes

print("\nNumerical Data Shape:", numerical_data.shape)

print("Categorical Data Shape:", categorical_data.shape)

print("Encoded Data Shape:", categorical_encoded.shape)
# ============================================================
# STEP 9: SAMPLE DATA FOR K-MEANS CLUSTERING
# ============================================================

# Select 1500 customers for analysis

sample_size = min(1500, len(auto))

auto_sample = auto.sample(
    n=sample_size,
    random_state=42  # It ensures reproducible results by controlling random initialization.
).copy()


# Keep corresponding Customer IDs

customer_sample = customer_id.loc[auto_sample.index]


print("\nSample Data Shape:", auto_sample.shape)
#(1500, 8)

# ============================================================
# STEP 10: NORMALIZATION
# Normalization scales all features between 0 and 1 to 
# ensure equal contribution to clustering.
# ============================================================

def norm_func(i):

    return (i - i.min()) / (i.max() - i.min())


df_norm = norm_func(auto_sample)


# Handle constant columns

df_norm = df_norm.fillna(0)


print("\nNormalized Data Summary:\n")

print(df_norm.describe())
'''
      Customer Lifetime Value  ...  Total Claim Amount
count              1500.000000  ...         1500.000000
mean                  0.092312  ...            0.153054
std                   0.109013  ...            0.103288
min                   0.000000  ...            0.000000
25%                   0.027203  ...            0.092396
50%                   0.057138  ...            0.136380
75%                   0.106105  ...            0.196425
max                   1.000000  ...            1.000000

[8 rows x 8 columns]
'''


# ============================================================
# STEP 11: ELBOW METHOD
# WCSS = Within-Cluster Sum of Squares
# ============================================================

wcss = []

for k in range(1, 11):

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    kmeans.fit(df_norm)

    wcss.append(kmeans.inertia_)


# Plot Elbow Graph

plt.figure(figsize=(10, 6))

plt.plot(
    range(1, 11),
    wcss,
    marker="o"
)

plt.title("Elbow Method - AutoInsurance")

plt.xlabel("Number of Clusters (K)")

plt.ylabel("WCSS")

plt.grid(True)

plt.show()
'''
Inference: The WCSS decreases significantly from K = 1
to K = 4 , after which the reduction becomes
slower. Therefore,K = 4 appears to be a suitable number 
of clusters for  
based on the Elbow Method.
'''

# ============================================================
# STEP 12: CLUSTER VALIDATION METRICS
# ============================================================

print("\nCLUSTER VALIDATION METRICS\n")

for k in range(2, 9):

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    cluster_labels = kmeans.fit_predict(df_norm)


    # Silhouette Score

    sil_score = silhouette_score(
        df_norm,
        cluster_labels
    )


    # Davies-Bouldin Score

    db_score = davies_bouldin_score(df_norm,cluster_labels )


    # Calinski-Harabasz Score

    ch_score = calinski_harabasz_score(
        df_norm,
        cluster_labels
    )


    print("\nK =", k)

    print("Silhouette Score:",
          round(sil_score, 4)) #0.1873
# Indicates weak cluster separation, suggesting 
# some clusters may overlap.

    print("Davies-Bouldin Score:",
          round(db_score, 4))#1.4622
# Indicates moderate cluster separation lower 
# values are better.

    print("Calinski-Harabasz Score:",
          round(ch_score, 4)) # 252.172
#Indicates some cluster structure, but
# cluster quality should be evaluated alongside other metrics.

# ============================================================
# STEP 13: FINAL K-MEANS CLUSTERING MODEL
# ============================================================

# Initially select 4 clusters
# Change K based on Elbow and validation metrics

kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)


# Fit the K-Means model

cluster_labels = kmeans.fit_predict(df_norm)


# ============================================================
# STEP 14: FINAL MODEL EVALUATION
# ============================================================

print("\nFINAL MODEL EVALUATION\n")


final_silhouette = silhouette_score(
    df_norm,
    cluster_labels
)


final_davies = davies_bouldin_score(
    df_norm,
    cluster_labels
)


final_calinski = calinski_harabasz_score(
    df_norm,
    cluster_labels
)


print("Silhouette Score:",
      round(final_silhouette, 4))


print("Davies-Bouldin Score:",
      round(final_davies, 4))


print("Calinski-Harabasz Score:",
      round(final_calinski, 4))
'''
Silhouette Score: 0.178
Davies-Bouldin Score: 1.5827
Calinski-Harabasz Score: 309.5148
'''

# ============================================================
# STEP 15: ATTACH CLUSTER LABELS
# ============================================================

auto_result = auto_sample.copy()

auto_result["clust"] = cluster_labels


# Attach Customer ID

auto_result.insert(
    0,
    "Customer",
    customer_sample.values
)


print("\nCluster Labels:\n")

print(auto_result[["Customer", "clust"]].head())
'''
708   ZQ59828      0
47    XM45289      1
3995  GP20408      0
1513  WQ46946      0
3686  HK93338      2
'''

# ============================================================
# STEP 16: CLUSTER PROFILING
# ============================================================

# Cluster-wise Mean

print("\nCluster-wise Mean:\n")

cluster_mean = auto_result.groupby("clust")[features].mean()

print(cluster_mean)
'''
  Customer Lifetime Value  ...  Total Claim Amount
clust                           ...                    
0                  8530.951026  ...          327.701358
1                  7860.319639  ...          468.443880
2                  8065.044160  ...          489.137473
3                  7147.439009  ...          420.713490

[4 rows x 8 columns]
'''

# Cluster-wise Standard Deviation

print("\nCluster-wise Standard Deviation:\n")

cluster_std = auto_result.groupby("clust")[features].std()

print(cluster_std)
'''
Customer Lifetime Value  ...  Total Claim Amount
clust                           ...                    
0                  7893.613965  ...          238.957385
1                  7171.631862  ...          245.393525
2                  8312.058947  ...          322.515738
3                  2805.413151  ...          313.544785
'''

# Cluster-wise Customer Count

print("\nCluster-wise Customer Count:\n")

print(auto_result["clust"].value_counts().sort_index())
'''
clust
0    455
1    405
2    380
3    260
'''

# ============================================================
# STEP 17: CLUSTER VISUALIZATION
# ============================================================

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=auto_result,
    x="Customer Lifetime Value",
    y="Total Claim Amount",
    hue="clust",
    palette="viridis",
    s=50
)

plt.title("K-Means Customer Segmentation - AutoInsurance")

plt.xlabel("Customer Lifetime Value")

plt.ylabel("Total Claim Amount")

plt.show()
'''
Inference:The graph shows four customer clusters, 
but most customers are concentrated at lower CLV 
and claim amounts. Some outliers have higher values,
and the clusters overlap, indicating weak cluster
 separation.
'''

# ============================================================
# STEP 18: FINAL BUSINESS INTERPRETATION
# ============================================================

print("\nFINAL BUSINESS INTERPRETATION\n")


for cluster_no in sorted(auto_result["clust"].unique()):

    cluster_data = auto_result[
        auto_result["clust"] == cluster_no
    ]


    print("\nCluster", cluster_no)


    print("Number of Customers:",
          len(cluster_data))


    print("Average Customer Lifetime Value:",
          round(cluster_data["Customer Lifetime Value"].mean(), 2))


    print("Average Income:",
          round(cluster_data["Income"].mean(), 2))


    print("Average Monthly Premium:",
          round(cluster_data["Monthly Premium Auto"].mean(), 2))


    print("Average Months Since Last Claim:",
          round(cluster_data["Months Since Last Claim"].mean(), 2))


    print("Average Number of Policies:",
          round(cluster_data["Number of Policies"].mean(), 2))


    print("Average Total Claim Amount:",
          round(cluster_data["Total Claim Amount"].mean(), 2))
'''
Cluster 0
Number of Customers: 455
Average Customer Lifetime Value: 8530.95
Average Income: 71573.75
Average Monthly Premium: 92.82
Average Months Since Last Claim: 12.05
Average Number of Policies: 1.86
Average Total Claim Amount: 327.7

Cluster 1
Number of Customers: 405
Average Customer Lifetime Value: 7860.32
Average Income: 15680.75
Average Monthly Premium: 87.7
Average Months Since Last Claim: 7.46
Average Number of Policies: 1.98
Average Total Claim Amount: 468.44

Cluster 2
Number of Customers: 380
Average Customer Lifetime Value: 8065.04
Average Income: 21990.87
Average Monthly Premium: 94.18
Average Months Since Last Claim: 25.98
Average Number of Policies: 1.96
Average Total Claim Amount: 489.14

Cluster 3
Number of Customers: 260
Average Customer Lifetime Value: 7147.44
Average Income: 39572.26
Average Monthly Premium: 93.25
Average Months Since Last Claim: 16.55
Average Number of Policies: 7.24
Average Total Claim Amount: 420.71
'''