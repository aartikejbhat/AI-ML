# -*- coding: utf-8 -*-
"""
Created on Wed Oct 28 10:21:16 2026

@author: Admin
"""

import pandas as pd
import numpy as np

#User  Item matrix (0=not rated 1-5 ratings)

user_item_matrix=pd.DataFrame({
    'Game1':[5,4,0,1],
    'Game2':[3,0,4,1],
    'Game3':[0,2,5,4],
    'Game4':[1,0,4,0],
    'Game5':[0,3,0,5]},index=['user1','user2','user3','user4'])

print("User Item matrix")
print(user_item_matrix)

from sklearn.metrics.pairwise import cosine_similarity

user_similarity=cosine_similarity(user_item_matrix)
similarity_df=pd.DataFrame(user_similarity,index=user_item_matrix.index,columns=user_item_matrix.columns)
print(similarity_df.round(2))

#Step3:
def rocommend(user):
    sim_users=similarity_df[user]
    
    #remove the user itself(similarity with self=1 not useful)
    sim_users=sim_users.drop(user)

    #step 2: sort user by                                                      
    #similarity(highest first)
    sim_users=sim_users.sort_valiues(ascending=False)
    #Take 2 topmost similar user (closest friends)
    top_users=sim_users.head(2)
    #step 3: Get the ratings of theses similar user
    #we pick only those rows from yhe original matrix
    top_user_ratings=user_item_matrix.loc[top_users.index]
    
    #Step 4: Compute weighted score
    #multiply ratings with similarity-> more similar users influence more
    scores=np.dot(top_users.values,top_user_ratings)
    
    #Normalize (divide by total similarity to balance scores)
    scores=scores/top_users.sum()
    
    #Step 5: Convert scores into a labeled formar(Game-> score)
        scores_series=pd.Series(scores,index=user_item_matrix.columns)
    #step 6:  Find games not yet rated by the user
    unseen=user_item_matrix.loc[user]==0
    
    #keep only unseen games
    unseen_scores=scores_series[unseen]
    
    #Step 7: Sort the Recommended(highest Score=Best Recommendation)
    sorted_scores=unseen_scores.sort_values(ascending=False)
    
    #Step 8: Return final Recommendation
    return sorted_scores
#Step 4: Test
print(recommend('User2'))

    