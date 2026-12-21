# -*- coding: utf-8 -*-
"""
Created on Thu Nov  5 10:36:36 2026

@author: Admin
"""

#Content-Based Recommendation Example(Movies)
import pandas as pd

from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer

#Load the CSV file

file_path='Entertainment.csv'
data=pd.read_csv(file_path)

#Step 1: preprocess the 'category' column into TF-IDF vector

tfidf=TfidfVectorizer(stop_words='english')
tfidf_matrix=tfidf.fit_transform(data['Category'])

#Step 2: Compute similarity matrix between titles
cosine_sim=cosine_similarity(tfidf_matrix,tfidf_matrix)

#Step 3: Function to recommend movies
def get_recommend(title,cosine_sim=cosine_sim):
    #get index of the title that matches the input title
    idx=data.index[data['Titles']==title][0]
    '''
    data['Titles']==title
    this creates a boolean mask (a series of true and false values)
    indicating which 
    
    
    '''
    #Get the pairwise similarity scores of all the titles with that title
    sim_scores=list(enumerate(cosine_sim[idx]))
    #Sort the title based on similarity scores in descending order
    sim_scores=sorted(sim_scores,key=lambda x:x[1],reverse=True)
    '''
       sort the list by the similarity values(x[1]) in descending 
    '''
    #get movie indices
    sim_indices=[i[0] for i in sim_scores[1:6]]
    
    return data['Titles'].iloc[sim_indices]

#Test th recommendation system with an example title
example_title='	Toy Story (1995)'
recommended_titles=get_recommend(example_title)
#Print Recommendation
print(f"Recommendation for '{example_title}':")
for title in recommended_titles:
    print(title)
