# -*- coding: utf-8 -*-
"""
Created on Thu Oct 29 09:57:24 2026

@author: Admin
"""

import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

#Load Data
file_path='C\AI_course\13_Recommendation_system\cleaned_game_dataset.csv'

data=pd.read_csv('cleaned_game_dataset.csv')
#Step 1: Create uesr item matrix
user_item=data.pivot_table(index='userId',columns='game',values='rating')

#Step 2: Replace Nan with0
user_item_filled=user_item.fillna(0)

#Step 3: Compute item-item similarity
item_similarity=cosine_similarity(user_item_filled.T)

scores={}
#Convert to dataframe for easy handeling
item_similarity_df=pd.DataFrame(item_similarity,index=user_item_filled.columns,columns=user_item_filled.columns)
print("Total Users:",len(user_item_filled.index))
print(user_item_filled.index[:20])

def recommend_games(user_id,num_recommendation=5):
    if user_id not in user_item_filled.index:
        print("User not found in dataset")
        
    user_ratings=user_item_filled.loc[user_id]
    rated_games=user_ratings[user_ratings>0]
    
    #scores={}
    
    for game,rating in rated_games.items():
        similar_games=item_similarity_df[game]
        
        for sim_game,similarity in similar_games.items():
            if sim_game not in rated_games.index:
                if similarity>0:
                    if sim_game not in scores:
                        scores[sim_game]=0 
                    scores[sim_game]+=similarity*rating 
    #print(scores)
    if len(scores)==0:
        print("No recommendation found")
        
        return None
    return pd.Series(scores).sort_values(ascending=False).head(num_recommendation)
print(recommend_games(6))
print(scores)

