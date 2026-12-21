# -*- coding: utf-8 -*-
"""
Created on Fri Oct 23 10:32:26 2026

@author: DELL
"""

# Import requrired libraries
import pandas as pd
from mlxtend.frequent_patterns import apriori,association_rules
from mlxtend.preprocessing import TransactionEncoder

# Step 1: Simulating healthcare transctions (symptoms/diseases/treatments per )
healthcare_data = [
    ['Fever', 'Cough', 'COVID-19'],
    ['Cough', 'Sore Throat', 'Flu'],
    ['Fever', 'Cough', 'Shortness of Breath', 'COVID-19'],
    ['Cough', 'Sore Throat', 'Flu', 'Headache'],
    ['Fever', 'Body Ache', 'Flu'],
    ['Fever', 'Cough', 'COVID-19', 'Shortness of Breath'],
    ['Sore Throat', 'Headache', 'Cough'],
    ['Body Ache', 'Fatigue', 'Flu']
]

# Step 2: Convert the Data into a format suitable for Aprior using Tarnastion
te = TransactionEncoder()
te_ary = te.fit(healthcare_data).transform(healthcare_data)
df = pd.DataFrame(te_ary, columns=te.columns_)

# Step 3: Apply the Apriori algorithm to find frequent itemset with a 
# minimum support of 0.3
frequent_itemsets = apriori(df, min_support=0.3, use_colnames=True)
# apriori: The Apriori algorithm is used to find frequent itemests
# Step 4: Generate association rules using confidence as the metric with
# a threshold of 0.7


rules = association_rules(frequent_itemsets, metric="confidence",
                          min_threshold=0.7)


'''
High confidence (1.0) indicates strong associations 
between symptoms and diseases in these transactions.
Lift greater than 1 shows positive associations, 
especially between Fever and COVID-19 (lift = 2).
Cough and COVID-19 show a strong association with Fever 
(confidence = 1.0).
Jaccard and Kulczynski scores indicate varying levels
 of similarity between symptoms and diseases.
Overall: Fever and Cough frequently occur with COVID-19 
in this small dataset; these are associations, not medical 
diagnoses.
'''
# association_rules: We generate association rules from
# the frequent itemsets with a confidence threshold of 0.7
# Thise ensure that only ruls with a confidence of 70% or higher
# (i.e.,strong relationships) are selected.
# Step 5: Display

print("Frequent Itemsets:")
print(frequent_itemsets)

print("\Association Rules:")
print(rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']])
