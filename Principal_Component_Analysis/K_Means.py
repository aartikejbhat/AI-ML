# -*- coding: utf-8 -*-
"""
Created on Wed Oct 21 09:59:27 2026

@author: DELL
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
# Load University dataset
Univ1 = pd.read_excel("C:/14-PCA_SVD/University_Clustering.xlsx")

# Drop non-numeric column
Univ = Univ1.drop(['State'], axis=1)

# Apply Standardization
scalar =  StandardScaler()
df_std = pd.DataFrame(scalar.fit_transform(Univ.iloc[:,1:]),
                      columns=Univ.columns[1:])

# Finding optimal K using Elbow Method (with Standardized data)
TWSS = []
k_range = list(range(2, 8))

for k in k_range:
    Kmeans = KMeans(n_clusters=k, random_state=42)
    Kmeans.fit(df_std)
    TWSS.append(Kmeans.inertia_) 
    
# Plot Elbow Curve
plt.plot(k_range,TWSS, 'ro-')
plt.xlabel("Number Of Clusters")
plt.ylabel("Total Within Sum of Squares (TWSS)")
plt.title("Elbow Curve to Determine Optimal K")
plt.show()

# Apply KMeans with optimal  Clusters (e.g., K=3)
model = KMeans(n_clusters=3, random_state=42)
model.fit(df_std)

# Add clusters labels to the original dataset
Univ['cluster'] = model.labels_

# Rearranging columns to bring Cluster first
Univ = Univ[['Cluster'] + list(Univ.columns[:-1])]
print("\nUniversities with cluster labels:")
print(Univ)
# now check the Univ1 dataframe
Univ.iloc[:,2:].groupby(Univ.Cluster).mean() #------error

'''
Cluster 0
Feature value Interpretation
SAT 1360 High SAT scores - academically strong students.
Top10 87.5% Most studets are top performers in high school
Accept 34.5% selective college (low acceptance rate).
SFRatio 6.5 very low student-faculty ratio-more personalized attention
Expenses $61.133 very high expenses - likely elite, private colleges
GradRate  84% High graduation rate

Summary: Thise cluster represents alite, expensive, and institution

Cluster 1
Feature Value Interpretation
SAT 1114 Lower SAT scores.
Top10  47% Fewer top-performing high school students.
Accept 67.8% High acceptance rate - less selective.
SFRatio 17.0 High student-faculty ratio - large class sizes
Expenses  $13,385 Low cost - probably pub;ic or community
GradRate  74% Moderate graduation rate.

Summary: Thise cluster likely includes public/state colleges or orginal univarsity

Cluster 2
Feature Value  Interpretation
SAT 1309   High SAT scores - strong academics.
Top10   85.6%  High percentage of top-perforning students.
Accept  29.6%  Vary selective.
SFRatio 11.94  Moderate class sizes.
GradRate 91.5%  Very high graduation rate.

Summary: Thise cluster represents but more afforadable school posssible
'''
# ==== Clustering Performance Metrices ====
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

labels = model.labels_
silhouette = silhouette_score(df_std, labels)
silhouette
# 0.42
'''
Silhouette Score = 0.42
Range: -1 to +1

Meaning: Measures how similar points are to their own cluster vs. other clusters.

Interpretation:

0.7 – 1.0: Strong, well-separated clusters

0.5 – 0.7: Reasonable separation

0.25 – 0.5: Weak to moderate separation

< 0.25: Poor clustering

Your case (0.42):

Moderate quality — clusters are somewhat distinct but still have overlap.

This is acceptable, but not very strong — maybe some cluster boundaries aren’t crisp.

'''
db_index = davies_bouldin_score(df_std, labels)
db_index
# 0.73
'''
Davies–Bouldin Index = 0.73
Range: 0 → ∞

Meaning: Lower means better separation and compactness.

Interpretation:

< 1.0: Good separation

1.0 – 2.0: Acceptable

> 2.0: Poor separation

Your case (0.73):

Very good — clusters are reasonably compact and well-separated.
'''

ch_index = calinski_harabasz_score(df_std,labels)
ch_index
# 22.20

'''
Calinski–Harabasz Index = 22.20
Range: No fixed max, higher is better.

Meaning: Ratio of between-cluster dispersion to within-cluster dispersion.

Interpretation:

Higher values indicate better-defined clusters.

Best used comparatively — check which k gives the highest value.

Your case (22.20):

On its own, not high or low without a baseline — compare
 with other k values to be sure.

Still indicates a fair degree of separation.

'''
print("\nClustering Performance Metrics:")
print(f"Silhouette Score : {silhouette:.4f} (range: -1 to +1, higher is better)")
print(f"Davies-Bouldin Index  : {db_index:.4f} (Lower is  better)")
print(f"Calinski-Harabasz Index : {ch_index:.4f} (higher is better)")


