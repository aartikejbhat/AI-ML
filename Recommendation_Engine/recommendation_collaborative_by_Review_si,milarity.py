# -*- coding: utf-8 -*-
"""
Created on Thu Oct 29 10:54:17 2026

@author: Admin
"""

import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler

#Load csv file

data=pd.read_csv('Entertainment.csv')

#Step 1:Normalize the review scores
#we use Minmax scaler to review between 0 and 1
scaler=MinMaxScaler()
data['Normalized_Reviews']=scaler.fit_transform(data[['Reviews']])

#Step 2: Compute the cosinesimilarity between titles based on the normalized reviews

cosine_sim_reviews=cosine_similarity(data[['Normalized_Reviews']],data[['Normalized_Reviews']])

#Step 3: Create  function to recommend titles based on the review similarity
#Function: get top 5 collaborative recommendations
'''
Input → A movie (or item) title is given by the user.
Example: "Inception"
Find the index →
Look inside the dataset (data['Titles']) and find which row has that title.
.index[0] gives the row number of that title.
Example: "Inception" is at index 1.
Get similarity scores →
From the cosine similarity matrix, pick the row for that index.
This row tells: how similar the given title is with all other titles.
Example: "Inception" → [0.2, 1.0, 0.9, 0.8, 0.1]
Pair with indices →
Use enumerate() to link each similarity score with its title index.
Example: [(0, 0.2), (1, 1.0), (2, 0.9), (3, 0.8), (4, 0.1)]
Sort by similarity →
Arrange these pairs in descending order (highest similarity first).
Example: [(1, 1.0), (2, 0.9), (3, 0.8), (0, 0.2), (4, 0.1)]

'''
def get_collaborative_recommendations(title, cosine_sim=cosine_sim_reviews):
    """
    Given a movie title (or item title), return the top 5 most similar titles
    using cosine similarity scores.
    """

    # 1. Find the index of the movie in the DataFrame
    # data['Titles'] == title → checks which row matches the input title
    # data[ ... ] → filters the DataFrame for only that row
    # .index[0] → gets the row index (number) of the first match
    idx = data[data['Titles'] == title].index[0]
    '''
     Assume you have a DataFrame data like:
         | index | Titles   | Year | Rating |
         | ----- | -------- | ---- | ------ |
         | 0     | Avatar   | 2009 | 8.0    |
         | 1     | Titanic  | 1997 | 7.8    |
         | 2     | Avatar 2 | 2022 | 7.9    |
         and title = "Titanic".

       Now evaluate the expression:
           data['Titles'] == title
           [ False, True, False ]
           Because only the 2nd row matches "Titanic".
           data[data['Titles'] == title] will give
            Titles     Year   Rating
            1 Titanic  1997    7.8
          Accessing .index returns the index of the filtered DataFrame:
              Int64Index([1])
           [0]
          This picks the first index value from the filtered results:
              idx = 1
         #The line finds the row number of the movie whose title matches the
         given title, and stores that row index in idx.

    '''
    # 2. Get similarity scores for this movie against all others
    # cosine_sim[idx] gives a row of similarity values for movie at index = idx
    # enumerate() pairs each similarity score with its movie index
    sim_scores = list(enumerate(cosine_sim[idx]))

    # 3. Sort all movies by similarity score in descending order
    # key=lambda x: x[1] → sort by the score (second element of the tuple)
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

    # 4. Extract the indices of the top 5 most similar movies
    # sim_scores[1:6] → skip the first one (because it's the movie itself)
    sim_indices = [i[0] for i in sim_scores[1:6]]

    # 5. Return the titles of those movies
    return data['Titles'].iloc[sim_indices]

# Test the collaborative recommendation system with an example title
example_title = "Sudden Death (1995)"

collaborative_recommended_titles = get_collaborative_recommendations(example_title)
print(f"Top Five Title Recommended for given title:'{example_title}' are:")
i=1
for titles in collaborative_recommended_titles:
    print(f"{i}:{titles}")
    i=i+1