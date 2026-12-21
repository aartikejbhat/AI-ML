# -*- coding: utf-8 -*-
"""
Created on Sat Nov 22 05:46:21 2025

@author: user
"""

#  Item-based scores (run first)
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# Toy data (same as before)
data = pd.DataFrame({
    "userId": [1,1,2,2,3,3,4,4],
    "game": ["FIFA14","GTA5","FIFA14","COD","GTA5","Minecraft","COD","Minecraft"],
    "rating": [5,4,4,5,5,4,4,5]
})

# 1) User-item matrix (users x items)
user_item = data.pivot_table(index='userId', columns='game', values='rating').fillna(0)
print("User-Item Matrix:\n", user_item, "\n")

# 2) Item-item cosine similarity (items x items)
item_sim = cosine_similarity(user_item.T)
item_sim_df = pd.DataFrame(item_sim, index=user_item.columns, 
                           columns=user_item.columns)
print("Item-Item Similarity:\n", item_sim_df, "\n")

# 3) Compute item-based raw scores for a chosen user using vectorized dot-product
user_id = 1
user_ratings = user_item.loc[user_id]           # series of ratings (0 = unrated)
print(f"User {user_id} ratings (non-zero):\n", 
                          user_ratings[user_ratings > 0], "\n")

# weighted scores = similarity dot user_ratings
weighted_scores = item_sim_df.dot(user_ratings)
print("Raw item-based scores (all items):\n", weighted_scores, "\n")

# Convert weighted_scores to a labeled Series with game names
scores_series = pd.Series(weighted_scores, index=user_item.columns)

# Remove already rated games (we don’t recommend what user has already rated)
scores_series = scores_series.drop(user_ratings[user_ratings > 0].index)

print("Item-based scores (excluding already rated):")
print(scores_series, "\n")

# Normalize scores to the range 0–1
item_scores_norm = scores_series / scores_series.max()

print("Normalized Item Scores:")
print(item_scores_norm, "\n")


##########################################################
#  Popularity scores (run second)
import pandas as pd

# popularity = average rating per item
popularity = data.groupby("game")["rating"].mean().sort_index()
print("Popularity (mean rating per game):\n", popularity, "\n")


# Normalize popularity also to 0–1
popularity_norm = popularity / popularity.max()

print("Normalized Popularity Scores:")
print(popularity_norm, "\n")
######################################################
#Combine item scores + popularity into the final hybrid (clubbed)

# Club item-based and popularity scores into final hybrid (run after A & B)
import pandas as pd

# Reuse variables from previous cells:
# raw_item_scores  (from Cell A)
# user_ratings     (from Cell A)
# popularity_norm  (from Cell B)

#  Align normalized popularity to candidate items and fill missing with 0
pop_aligned = popularity_norm.reindex(item_scores_norm.index).fillna(0)
print("Popularity (aligned to candidates):\n", pop_aligned, "\n")

# 4) Weighted hybrid combination (alpha = weight for item-based)
alpha = 0.7
final_scores = alpha * item_scores_norm + (1 - alpha) * pop_aligned

print("Final hybrid scores:\n", final_scores.sort_values(ascending=False), "\n")
print("Top recommendation(s):\n", final_scores.sort_values(ascending=False).head(3))




