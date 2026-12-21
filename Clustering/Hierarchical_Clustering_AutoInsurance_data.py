"""
AUTO INSURANCE DATA ANALYSIS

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

# STEP 1: IMPORT REQUIRED LIBRARIES
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.cluster.hierarchy import linkage, dendrogram
from sklearn.cluster import AgglomerativeClustering



# STEP 2: LOAD THE DATASET


auto1 = pd.read_csv("AutoInsurance.csv")

# Preview data
print("\nFirst Five Records:\n")
print(auto1.head())


# STEP 3: BASIC EDA 


print("\nData Types:\n", auto1.dtypes)
print("\nShape:", auto1.shape)
print("\nSize:", auto1.size)
print("\nColumn Names:\n", auto1.columns)
print("\nMissing Values:\n", auto1.isnull().sum())
print("\nDuplicate Records:", auto1.duplicated().sum())

# ============================================================
# STEP 4: SUMMARY STATISTICS


print("\nSummary Statistics:\n")
print(auto1.describe())



# BUSINESS MOMENT DECISIONS


# First Moment – Mean
print("\nMean:\n")
print(auto1.mean(numeric_only=True))


# Second Moment – Variance & Standard Deviation
print("\nVariance:\n")
print(auto1.var(numeric_only=True))

print("\nStandard Deviation:\n")
print(auto1.std(numeric_only=True))


# Third Moment – Skewness
print("\nSkewness:\n")
print(auto1.skew(numeric_only=True))


# Fourth Moment – Kurtosis
print("\nKurtosis:\n")
print(auto1.kurtosis(numeric_only=True))



# STEP 5: UNIVARIATE ANALYSIS (HISTOGRAMS)


auto1.select_dtypes(include="number").hist(
    figsize=(14, 10),
    edgecolor="black"
)

plt.suptitle("Histograms of AutoInsurance Dataset")
plt.tight_layout()
plt.show()
'''
inference 
Customer Lifetime Value: Most customers have low lifetime value, with a few high-value customers.
Income: Customer income varies significantly.
Monthly Premium Auto: Most customers pay between 60–120.
Months Since Last Claim: Claim history varies among customers.
Months Since Policy Inception: Policy duration is distributed across different periods.
Number of Open Complaints: Most customers have zero complaints.
Number of Policies: Most customers hold 1–3 policies.
Total Claim Amount: Most claims are below 700.
'''


# STEP 6: DATA PREPROCESSING


# Select important numerical columns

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

# Keep Customer ID separately
customer_id = auto1["Customer"]

# Select numerical features
auto = auto1[features].copy()

# Handle missing values using median
auto = auto.fillna(auto.median())



# STEP 7: SAMPLE DATA FOR HIERARCHICAL CLUSTERING


# Hierarchical clustering is expensive for large datasets.
# Therefore, select 1500 customers.

sample_size = min(1500, len(auto))

auto_sample = auto.sample(
    n=sample_size,
    random_state=42
).copy()

# Keep corresponding customer IDs
customer_sample = customer_id.loc[auto_sample.index]

print("\nSample Data Shape:", auto_sample.shape)



# STEP 8: NORMALIZATION 


def norm_func(i):
    return (i - i.min()) / (i.max() - i.min())

df_norm = norm_func(auto_sample)

# Handle any constant columns
df_norm = df_norm.fillna(0)

print("\nNormalized Data Summary:\n")
print(df_norm.describe())



# STEP 9: DENDROGRAM 

# Use 500 records for dendrogram to reduce computation

dendro_size = min(500, len(df_norm))

dendro_data = df_norm.sample(
    n=dendro_size,
    random_state=42
)

z = linkage(
    dendro_data,
    method="complete",
    metric="euclidean"
)

plt.figure(figsize=(15, 8))

plt.title("Hierarchical Clustering Dendrogram – AutoInsurance")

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
# Here we select 4 clusters for customer segmentation.

# ============================================================
# STEP 10: AGGLOMERATIVE CLUSTERING MODEL
# ============================================================

h_complete = AgglomerativeClustering(
    n_clusters=4,
    linkage="complete",
    metric="euclidean"
)

cluster_labels = h_complete.fit_predict(df_norm)

# Attach cluster labels
auto_result = auto_sample.copy()

auto_result["clust"] = cluster_labels

# Attach customer ID
auto_result.insert(
    0,
    "Customer",
    customer_sample.values
)

print("\nCluster Labels:\n")
print(auto_result[["Customer", "clust"]].head())


# ============================================================
# STEP 11: CLUSTER PROFILING
# ============================================================

# Cluster-wise Mean
print("\nCluster-wise Mean:\n")

cluster_mean = auto_result.groupby("clust")[features].mean()

print(cluster_mean)


# Cluster-wise Standard Deviation
print("\nCluster-wise Standard Deviation:\n")

cluster_std = auto_result.groupby("clust")[features].std()

print(cluster_std)


# Cluster-wise Customer Count
print("\nCluster-wise Customer Count:\n")

print(auto_result["clust"].value_counts().sort_index())


# ============================================================
# STEP 12: CLUSTER VISUALIZATION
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

plt.title("Customer Segmentation – AutoInsurance")

plt.xlabel("Customer Lifetime Value")

plt.ylabel("Total Claim Amount")

plt.show()



# ============================================================
# STEP 14: FINAL BUSINESS INTERPRETATION
# ============================================================

print("\nFINAL BUSINESS INTERPRETATION\n")

overall_mean = auto_sample.mean()

for cluster_no in sorted(auto_result["clust"].unique()):

    cluster_data = auto_result[
        auto_result["clust"] == cluster_no
    ]

    print("\nCluster", cluster_no)

    print("Number of Customers:", len(cluster_data))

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
    
#############################################
import pandas as pd
import os

auto1 = pd.read_csv("AutoInsurance.csv", encoding="utf-8")

print("\nWorking Directory:", os.getcwd())

'''
Cluster 0
Number of Customers: 1171
Average Customer Lifetime Value: 7662.5
Average Income: 38064.49
Average Monthly Premium: 87.94
Average Months Since Last Claim: 14.79
Average Number of Policies: 1.88
Average Total Claim Amount: 401.84

Cluster 1
Number of Customers: 18
Average Customer Lifetime Value: 14172.09
Average Income: 31228.94
Average Monthly Premium: 249.72
Average Months Since Last Claim: 19.44
Average Number of Policies: 2.89
Average Total Claim Amount: 1487.31

Cluster 2
Number of Customers: 285
Average Customer Lifetime Value: 6913.51
Average Income: 37883.22
Average Monthly Premium: 90.37
Average Months Since Last Claim: 16.11
Average Number of Policies: 6.91
Average Total Claim Amount: 412.94

Cluster 3
Number of Customers: 26
Average Customer Lifetime Value: 30378.24
Average Income: 62681.5
Average Monthly Premium: 175.27
Average Months Since Last Claim: 16.27
Average Number of Policies: 1.92
Average Total Claim Amount: 733.37

'''
