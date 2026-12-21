# -*- coding: utf-8 -*-
"""
Created on Fri Oct  9 10:31:33 2026

@author: DELL
"""

"""
PCA - Principal Component Analysis
"""

import numpy as np
import matplotlib.pyplot as plt

# Step 1: Create a data matrix A
# 1700 samples and 7 features
np.random.seed(0)
A = np.random.rand(1700, 7)

print("Step 1: Data matrix A shape:", A.shape)

# Step 2: Normalize the data
mean_A = np.mean(A, axis=0)
std_A = np.std(A, axis=0)

x = (A - mean_A) / std_A

print("Step 2: Normalized matrix x created")

# Step 3: Compute the covariance matrix
S = np.cov(x, rowvar=False)

print("Step 3: Covariance matrix S shape:", S.shape)

# Step 4: Eigen decomposition
eig_values, eig_vectors = np.linalg.eigh(S)

# Sort eigenvalues in descending order(Most Important First)
sorted_idx = np.argsort(eig_values)[::-1]

eig_values = eig_values[sorted_idx]
eig_vectors = eig_vectors[:, sorted_idx]

print("Step 4: Eigen decomposition completed")
print("Top 2 eigenvalues:", eig_values[:2])

# Step 5: Project data onto principal components
T = x @ eig_vectors

# Select the first two principal components
T2 = T[:, :2]

print("Step 5: Projected data shape:", T2.shape)

# Step 6: Plot the data in 2D
plt.figure(figsize=(8, 5))

plt.scatter(
    T2[:, 0],
    T2[:, 1],
    alpha=0.5,
    c="blue"
)

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("PCA: Data Projected onto the First 2 Components")
plt.grid(True)
plt.show()
