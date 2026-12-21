# -*- coding: utf-8 -*-
"""
Created on Wed Jan 28 04:59:15 2026

@author: user
"""

# =====================================================
# STEP 0: Import required libraries
# =====================================================
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from collections import Counter

# =====================================================
# STEP 1: Create the original dataset
# =====================================================
data = {
    'id': [0, 1, 2, 3, 4, 5],
    'x0': [4.3, 3.9, 2.7, 6.6, 6.5, 2.7],
    'x1': [4.9, 6.1, 4.8, 4.4, 2.9, 6.7],
    'x2': [4.1, 5.9, 4.1, 4.5, 4.7, 4.2],
    'x3': [4.7, 5.5, 5.0, 3.9, 4.6, 5.3],
    'x4': [5.5, 5.9, 5.6, 5.9, 6.1, 4.8],
    'y':  [0, 0, 0, 1, 1, 1]
}

df = pd.DataFrame(data)

# =====================================================
# STEP 2: Bootstrap samples (WITH replacement)
# 
# =====================================================
bootstrap_samples = [
    [2, 0, 2, 4, 5, 5],
    [2, 1, 3, 1, 4, 4],
    [4, 1, 3, 0, 0, 2],
    [3, 3, 2, 5, 1, 2]
]

# =====================================================
# STEP 3: Train one Decision Tree per bootstrap sample
# =====================================================
trees = []   # this will store all trained trees

for i, sample_ids in enumerate(bootstrap_samples):

    # iloc keeps DUPLICATES → correct bootstrap behaviour
    sample_df = df.iloc[sample_ids]

    # Separate features (X) and target (y)
    X_sample = sample_df.drop(['id', 'y'], axis=1)
    y_sample = sample_df['y']

    # Create a decision tree
    tree = DecisionTreeClassifier(
        criterion='gini',    # standard for classification
        max_depth=3,         # small depth for teaching clarity
        random_state=42
    )

    # Train the tree on bootstrap data
    tree.fit(X_sample, y_sample)

    # Store trained tree
    trees.append(tree)

    print(f"Tree {i+1} trained on IDs: {sample_ids}")

# =====================================================
# STEP 4: Define a new test point (unseen data)
# =====================================================
test_point = pd.DataFrame([{
    'x0': 5.8,
    'x1': 4.5,
    'x2': 4.4,
    'x3': 4.2,
    'x4': 5.7
}])

print("\nTest Point:")
print(test_point)

# =====================================================
# STEP 5: Prediction from each tree
# =====================================================
predictions = []  # stores prediction from every tree

for i, tree in enumerate(trees):

    # predict() always returns an array → take first element
    pred = tree.predict(test_point)[0]
    #array([1], dtype=int64)
    # store prediction
    predictions.append(pred)

    print(f"Tree {i+1} Prediction → Class {pred}")

# =====================================================
# STEP 6: Majority Voting (FINAL Random Forest decision)
# =====================================================

# Count votes of each class
vote_count = Counter(predictions)
# Example: Counter({1: 3, 0: 1})

# Select class with highest vote
final_prediction = vote_count.most_common(1)[0][0]
#[(1, 4)]
#most_common(1)[0][0] extracts the class label that received the highest number of votes in Random Forest.
#First [0] → pick winner
#Second [0] → pick class label
# =====================================================
# STEP 7: Final Output
# =====================================================
print("\n Majority Voting Result")
print("Votes from trees:", dict(vote_count))
print("Final Predicted Class:", final_prediction)
