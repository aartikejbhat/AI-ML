# -*- coding: utf-8 -*-
"""
Created on Thu Nov  5 10:09:19 2026

@author: Admin
"""
#Content-Based Recommendation Example(Movies)
import pandas as pd

from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer

#Sample Dataset

movies = pd.DataFrame({
    'movie_id': [1, 2, 3, 4, 5],
    'title': ["The Matrix", "Inception", "Interstellar", "The Dark Knight", 
              "Blade Runner 2049"],
    'description': [
        "A computer hacker learns about the true nature of reality and fights against AI.",
        "A thief steals information by infiltrating dreams and manipulating  the subconscious.",
        "A group of astronauts travel through a wormhole in search of a new home for humanity.",
        "Batman battles the Joker to save Gotham City from chaos.",
        "A young blade runner discovers a long-buried secret about AI and humanity's survival."
    ]
})

#Step 1: Convert text description into TF-IDF vector

tfidf=TfidfVectorizer(stop_words='english')
tfidf_matrix=tfidf.fit_transform(movies['description'])

#Step 2: Compute similarity matrix
cosine_sim=cosine_similarity(tfidf_matrix,tfidf_matrix)

#Step 3: Function to recommend movies
def recommend(movie_title,cosine_sim=cosine_sim):
    #get index of the given movies
    idx=movies.index[movies['title']==movie_title][0]
    '''
    
    
    
    
    
    '''
    #Get similarity score
    sim_scores=list(enumerate(cosine_sim[idx]))
    #Sort by similarity ignore the first one as its the same movie
    sim_scores=sorted(sim_scores,key=lambda x:x[1],reverse=True)[1:4]
    '''
    sort the list by the similarity values(x[1]) in descending 
    '''
    #get movie indices
    movie_indices=[i[0] for i in sim_scores]
    
    return movies['title'].iloc[movie_indices]

#Example Recommendation
print("Because you liked 'The Matrix', you may also like:")
print(recommend("The Matrix"))


    
    
    
    