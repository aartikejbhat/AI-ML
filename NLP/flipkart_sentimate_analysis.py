# -*- coding: utf-8 -*-
"""
Created on Wed Nov 25 10:57:16 2026

@author: DELL
"""

from bs4 import BeautifulSoup as bs
import requests
link="https://www.flipkart.com/samsung-1-5-ton-5-star-split-inverter-ac-white/product-reviews/itm1a2f33df93c02"
page=requests.get(link)
page
page.content
soup=bs(page.content, 'html.parser')
print(soup.prettify())
title=soup.find_all('div',class_="css-146c3p1")
title
review_title=[]
for i in range(0,len(title)):
    review_title.append(title[i].get_text())
review_title
len(review_title)
#### We Got 10 reviews titles
#### Now let us scrap rating
rating=soup.find_all('div', class_='css-146c3p1')
rating
rate=[]
for i in range(0, len(rating)):
    rate.append(rating[i].get_text())
rate