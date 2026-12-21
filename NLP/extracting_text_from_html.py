# -*- coding: utf-8 -*-
"""
Created on Wed Nov 25 09:49:30 2026

@author: DELL
"""

# pip install bs4
from bs4 import BeautifulSoup
soup=BeautifulSoup(open("C:/16_A_NLP/sample_doc.html"),"html.parser")
print(soup)
# it is going to show all the html contents extracted
soup.text
# It will show only text
soup.contents
# it is going to show all the html file contents extracted
soup.find('address')
soup.find_all('address')
soup.find_all('a')
soup.find_all('b')
table=soup.find('table')
table
for row in table.find_all('tr'):
    columns=row.find_all('td')
    print(columns)
    # It will show all the rows expect first row
    # Now we want to display M.Tech which is located in third row and second columns
    # i need to give [3][2]
    table.find_all('tr')[3].find_all('td')[2]