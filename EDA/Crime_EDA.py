# -*- coding: utf-8 -*-
"""
Created on Sun Nov  1 21:31:40 2026

@author: DELL
"""

# STEP 1: Understand The Data

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Load Dataset
df = pd.read_csv("crime_data.csv")
df.head()
df.shape
df.info()
df.describe()

# Missing Value Analysis
df.isnull().sum()
df.duplicated().sum()

# Histogram Analysis

import matplotlib.pyplot as plt

df[["Murder", "Assault", "UrbanPop", "Rape"]].hist(
    figsize=(12, 8),
    bins=10
)

plt.tight_layout()
plt.show() 
'''
The histograms show variations in Murder, Assault,
 UrbanPop, and Rape across 50 states.
 Assault has a wide range of values, while 
 UrbanPop varies from approximately 32% to 91%.
 The Rape distribution appears right-skewed, with 
 fewer observations at higher values. Overall, the 
 histograms help identify the distribution, spread, and 
 patterns of the variables.
'''

# Box Plot and Outlier Analysis

import seaborn as sns
import matplotlib.pyplot as plt

plt.figure(figsize=(10, 6))

sns.boxplot(
    data=df[["Murder", "Assault", "UrbanPop", "Rape"]]
)

plt.title("Box Plot of Crime Dataset")
plt.show()
'''
Inference:
Murder: Values show moderate variation, with no visible outliers.
Assault: Shows the largest spread among the four variables.
UrbanPop: Values are moderately spread, with no visible outliers.
Rape: One potential outlier is visible at the upper end.
'''

# Correlation Analysis

corr = df[
    ["Murder", "Assault", "UrbanPop", "Rape"]
].corr()

print(corr.round(3))

# Correlation Heatmap

import seaborn as sns
import matplotlib.pyplot as plt

plt.figure(figsize=(8, 6))

sns.heatmap(
    corr,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap")
plt.show()

'''
Murder vs Assault (0.80): Strong positive correlation.
Assault vs Rape (0.67): Moderate to strong positive correlation.
Murder vs Rape (0.56): Moderate positive correlation.
UrbanPop vs Rape (0.41): Moderate positive correlation.
UrbanPop vs Assault (0.26): Weak positive correlation.
Murder vs UrbanPop (0.07): Very weak positive correlation.
'''

# Overall Inference Is
'''
The analysis shows that Murder and Assault have 
the strongest positive relationship among the 
variables. Urban population has a relatively 
weak linear relationship with Murder and Assault
in this dataset. These findings describe 
associations in the data and do not establish cause and 
effect.
'''