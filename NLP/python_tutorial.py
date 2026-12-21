# -*- coding: utf-8 -*-
"""
Created on Wed Aug 19 09:12:58 2026

@author: DELL
"""

from PyPDF2 import PdfFileReader
# importing required module
from PyPDF2 import PdfReader

#Creationg a pdf redear object
reader = PdfReader("C:/5-Python_NLP/python_tutorial.pdf")

#Printing number of pages in pdf file
print(len(reader.pages))
# extractiong text from pages
page = reader.pages[10]


