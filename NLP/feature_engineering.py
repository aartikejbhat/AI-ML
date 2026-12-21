# -*- coding: utf-8 -*-
"""
Created on Tue Nov 24 10:36:22 2026

@author: DELL
"""

# One Hot Encoding
import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.feature_extraction.text import CountVectorizer

corpus = [
    'At least seven Indian pharma companies are working to develop a vaccine against coronavirus',
    'the deadly virus that has already infected more than 14 million globally.',
    'Bharat Biotech, Indian Immunologicals, are among the domestic pharma firms working on the coronavirus vaccines in India.'
]

# Convert sentences into lists of words
words = [sentence.lower().split() for sentence in corpus]

# Create a One Hot Encoding Model
one_hot_model = MultiLabelBinarizer()

# Apply one hot Encoding
one_hot_data = one_hot_model.fit_transform(words)

# Convert Encoding Data into Dataframe
one_hot_df = pd.DataFrame(
    one_hot_data,
    columns=one_hot_model.classes_
)

print (one_hot_df)

# Display first five columns
one_hot_df.iloc[:, :5].head()

# Bag of Words
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

corpus = [
    'At least seven Indian pharma companies are working to develop a vaccine against coronavirus',
    'the deadly virus that has already infected more than 14 million globally.',
    'Bharat Biotech, Indian Immunologicals, are among the domestic pharma firms working on the coronavirus vaccines in India.'
]

bag_of_words_model = CountVectorizer()
print(bag_of_words_model.fit_transform(corpus).todense()) # Baf of Words

bag_of_words_df = pd.DataFrame(bag_of_words_model.fit_transform(corpus).todense())
bag_of_words_df.columns = sorted(bag_of_words_model.vocabulary_)
bag_of_words_df.head()

# Bag of word model for top 5 frequent terms
bag_of_words_model_small = CountVectorizer(max_features=5)
bag_of_words_df_small = pd.DataFrame(bag_of_words_model_small.fit_transform(corpus).todense())
bag_of_words_df.columns = sorted(bag_of_words_model.vocabulary_)
bag_of_words_df_small.head()

# TFIDF
from sklearn.feature_extraction.text import TfidfVectorizer

tfidf_model = TfidfVectorizer()
print(tfidf_model.fit_transform(corpus).todense())

tfidf_df = pd.DataFrame(tfidf_model.fit_transform(corpus).todense())
tfidf_df.columns = sorted(tfidf_model.vocabulary_)

# TFIDF for 5 top 5 frequent
tfidf_model_small = TfidfVectorizer(max_features=5)

tfidf_matrix_small = tfidf_model_small.fit_transform(corpus)

tfidf_df_small = pd.DataFrame(tfidf_matrix_small.todense())

tfidf_df_small.columns = sorted(tfidf_model_small.vocabulary_)

tfidf_df_small.head()
# TF-IDF for top 5 frequent words

