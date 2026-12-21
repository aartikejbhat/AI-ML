# -*- coding: utf-8 -*-
"""
Created on Wed Nov 25 10:24:00 2026

@author: DELL
"""

# Simple Web Scraping Example
from bs4 import BeautifulSoup as bs
import requests
import pandas as pd

# Step 1: Choose a demo website (quotes.toscrap.com is public for)
link = "https://quotes.toscrape.com/"

# Step 2: Send request to website
page = requests.get(link)
print("Status Code:", page.status_code)

# Step 3: Parse HTML content
soup = bs(page.content, 'html.parser')

# Step 4: Extract data (quotes and authors)
quotes = soup.find_all('span', class_='text')
authors = soup.find_all('small', class_='author')

# Step 5: Clean and store in lists
quote_list = [q.get_text() for q in quotes]
author_list = [a.get_text for a in authors]

# Step 6: Display data
for i in range(len(quote_list)):
    print(f"{i+1}. {'quote_list[i]'} - {author_list[i]}")
# Selected to working-Dictory

# Step 7: Save to CSV
df = pd.DataFrame(({'Quote': quote_list, 'Author': author_list}))
df.to_csv('qutos_scraped.csv',index=False)
print("\nData saved to quotes_scrapped.csv")
