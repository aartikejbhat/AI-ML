# -*- coding: utf-8 -*-
"""
Created on Wed Oct 14 10:24:51 2026

@author: DELL
"""

import numpy as np
from numpy import array
from numpy import svd
A=array([[1,0,0,0,2],[0,0,3,0,0],[0,4,0,0,0]])
print(A)
# svd
U, S, Vt=svd(A)
print(U)
print(S)
print(Vt)
print(np.diag(S))
# SVD Applying to a dataset
import pandas as pd
data=pd.read_excel("C:/14-PCA_SVD/University_Clustering.xlsx")
data.head()
data=data.iloc[:, 2:] # Removing non numeric data
data
from sklearn.decomposition import TruncatedSVD
svd=TruncatedSVD(n_components=3)
svd.fit(data)
result=pd.DataFrame(svd.transform(data))
result.columns="pc0","pc1","pc2"
result.head()
# Scatter diagram
import matplotlib.pylab as plt
plt.scatter(x=result.pc0,y=result.pc1)