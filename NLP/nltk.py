# -*- coding: utf-8 -*-
"""
Created on Thu Nov 19 09:57:03 2026

@author: DELL
"""

import re


sentence5 = 'Sharat tweeted, "Witnessing 70th Republic Day of India from Rajpath, \
New Delhi. Mesmerizing performance by Indian Army! Awesome airshow! @india_official \
@indian_army #India #70thRepublic_Day. For more photos ping me sharat@photoking.com '''

re.sub(r'([^\s\w]|_)+','', sentence5).split()

# Extracting n-grams using customed defined function
import re
def n_gram_extractior(input_str, n):
    tokens = re.sub(r'([^\s\w]|_)+','', input_str).split()
    for i in range(len(tokens)-n+1):
        print(tokens[i:i+n])
        
n_gram_extractior('The cute littele boy is playing with the kitten.', 2)

n_gram_extractior('The cute littele boy is playing with the kitten.', 3)

# Extracting n-grams with nltk
from nltk import ngrams
list(ngrams('The cute littele boy is playing with the kitten.'.split(), 2))

list(ngrams('The cute littele boy is playing with the kitten.'.split(), 2))

# Extracting n-grams using TextBlob
# TextBlob is a Python Library 

# pip install textblob
# python -m textblob library.downlode_corpora
from textblob import TextBlob
blob = TextBlob("The cute littele boy is playing with the kitten.")

blob.ngrams(n=2)

blob.ngrams(n=3)

# Tokenizing texts with different packages: Keras, Textblob
sentence5 = 'Sharat tweeted, "Witnessing 70th Republic Day of India from Rajpath'
# pip install tensorflow
# Tokenization with Keras
from tensorflow.keras.preprocessing.text import text_to_word_sequence

# Example sentence
sentence5 = "Keras is a deep learning API written in Python."

# Tokenizing the sentence
tokens = text_to_word_sequence(sentence5)
print(tokens)

# Tokenization with TextBlob
from textblob import TextBlob
blob = TextBlob(sentence5)
blob.words

########################################################
# TOkenize sentences using nltk tokenizers:
# 1. Tweet Token
sentence5 = 'Sharat tweeted, "Witnessing 70th Republic Day of India from Rajpath'

# 1. Tweet tokenizer
from nltk.tokenize import TweetTokenizer
tweet_tokenizer = TweetTokenizer()
tweet_tokenizer.tokenize(sentence5)

# 2. MWE Tokenizer (Multi-World Expression)
from nltk.tokenize import MWETokenizer
mwe_tokenizer = MWETokenizer([('Republic', 'Day')])
mwe_tokenizer.add_mwe(('Indian','Army'))

mwe_tokenizer.tokenize(sentence5.split())
mwe_tokenizer.tokenize(sentence5.replace('!','').split())

# 3. Regexp Tokenizer
from nltk.tokenize import RegexpTokenizer
reg_tokenizer = RegexpTokenizer('\w+/\$[\d\.]+|\s+')
reg_tokenizer.tokenize(sentence5)

# 4. Whitespace Tokenizer
from nltk.tokenize import WhitespaceTokenizer
wh_tokenizer = WhitespaceTokenizer()
wh_tokenizer.tokenize(sentence5)

sentence5='dr.Satish treated me'
# 5. WordPunct Tokenizer
from nltk.tokenize import WordPunctTokenizer
wp_tokenizer = WordPunctTokenizer()
wp_tokenizer.tokenize(sentence5)

# Stemming 
# Regexp Stemmer
sentence6 = "I love playing Cricket. Cricket players practice hard in their innings ."
from nltk.stem import RegexpStemmer
regex_stemmer = RegexpStemmer('ing$')

' '.join([regex_stemmer.stem(wd) for wd in sentence6.split()])

# Poster Stemmer
sentence7 = "Before eating, it would be nice to sanitize your hands with a sanitizer"
from nltk.stem.porter import PorterStemmer
ps_stemmer = PorterStemmer()
' '.join([regex_stemmer.stem(wd) for wd in sentence7.split()])


# Lemmatization
import nltk
from nltk.stem import WordNetLemmatizer
from nltk import word_tokenize

nltk.download('wordnet')
lemmatizer = WordNetLemmatizer()

sentence8 = "The codes executed today are far better than what we execute generally."
' '.join([lemmatizer.lemmatize(word) for word in word_tokenize(sentence8)])

# Singularize & Pluralize words
from textblob import TextBlob
sentence9 = TextBlob('She sells seashells on the seashore')
sentence9.words

sentence9.words[2].sengularize()
sentence9.words[5].pluralize()

# From Spanish to English
# pip install googletrans==4.0.0-rc1

from googletrans import Translator

translator = Translator()

# Spanish to English
text1 = "Hola, ¿cómo estás? Estoy muy bien. Gracias por preguntar."
result1 = translator.translate(text1, src='es',dest='en')
print("Spanish to English:", result1.text)

# English to Hindi
text2 = "Good morning. How are you? Have a wonderful day."
result2 = translator.translate(text2, src='en',dest='hi')
print("English to hindi:", result2.text)

#######################################
from deep_translator import GoogleTranslator

# Spanish to English
text1 = "Hola, ¿cómo estás? Estoy muy bien. Gracias por preguntar."

result1 = GoogleTranslator(source='es', target='en').translate(text1)

print("Spanish to English:", result1.text)


# English to Hindi
text2 = "Good morning. How are you? Have a wonderful day."

result2 = GoogleTranslator(source='en', target='hi').translate(text2)

print("English to Hindi:", result2)
# In above code languge transaltion got the error 


# Custom Stop words removal
from nltk import word_tokenize
sentence9 = 'She sells seashells on the seashore.'
custom_stop_word_list = ['she','on', 'the', 'am', 'is', 'not']
' '.join([word for word in word_tokenize(sentence9) if word.lower() not in custom_stop_word_list])

# Extracting general features from raw texts

# Numbers of words
# Detect presence of with vwords
# Polarity
# Subjectivity
# Languge identification

import pandas as pd
df = pd.DataFrame([['The vaccine for covid-19 will be announced on 1st August.'],
                   ['Do you know how much expectation the world population is having from this research?'],
                   ['This risk of virus will end on 31st July.']])
df.columns = ['text']

# Number of words
from textblob import TextBlob
df['number_of_words'] = df['text'].apply(lambda x : len(TextBlob(x).words))
df['number_of_words']

# Detect presence of WH words
wh_words = set(['why', 'who', 'what', 'where', 'when', 'how'])
df['is_wh_words_present'] = df['text'].apply(lambda x : True if len(set(TextBlob(str(x)).words).intersection(wh_words)) > 0 else False)
df['is_wh_words_present']

# Polarity
from textblob import TextBlob

df['polarity'] = df['text'].apply(
    lambda x: TextBlob(str(x)).sentiment.polarity
)
df['polarity']

# Subjectivity
'''
Subjectivity is a measure of how much a 
piece of text expresses personal opinions,
 feelings, or beliefs — as opposed to objective facts.
 Scale:
0.0 = Completely objective (facts, data, unbiased statements)

1.0 = Completely subjective (opinions, emotions, personal views)
'''
df['subjectivity'] = df['text'].apply(lambda x : TextBlob(str(x)).sentiment.subjectivity)
df['subjectivity']

# pip install langdetect
# Language of the sentence
from langdetect import detect
import pandas as pd

# Sample DataFrame
df = pd.DataFrame({
    'text':[
        "Hello, how"]})