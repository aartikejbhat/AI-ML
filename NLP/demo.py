# -*- coding: utf-8 -*-
"""
Created on Fri Nov 20 10:44:21 2026

@author: DELL
"""

# From Spanish to English
#pip install googletrans==4.0.0-rc1

#pip uninstall googletrans -y
#pip install googletrans==3.1.0a0

from deep_translator import GoogleTranslator

from deep_translator import GoogleTranslator
import time

# Spanish to English
text1 = "Hola, ¿cómo estás? Estoy muy bien. Gracias por preguntar."

try:
    result1 = GoogleTranslator(
        source='es',
        target='en'
    ).translate(text1)

    print("Spanish to English:", result1)

except Exception as e:
    print("Translation Error:", e)


# Wait before next request
time.sleep(5)


# English to Hindi
text2 = "Good morning. How are you? Have a wonderful day."

try:
    result2 = GoogleTranslator(
        source='en',
        target='hi'
    ).translate(text2)

    print("English to Hindi:", result2)

except Exception as e:
    print("Translation Error:", e)