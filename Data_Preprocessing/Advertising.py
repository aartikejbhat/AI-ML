
"""
Advertising Dataset - Data Preprocessing and Classification
"""

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# 1. Load dataset
df = pd.read_csv("advertising.csv")  

# 2. Clean column names
# Remove extra spaces from column names
df.columns = df.columns.str.strip()  

# Check rows and columns
print("Shape:", df.shape)  
print(df.head())  # Display first five records
# Check missing data
print("Missing values:\n", df.isnull().sum()) 
# Check duplicate records 
print("Duplicate rows:", df.duplicated().sum())  

# 3. Convert Timestamp to datetime
# Convert text to datetime format
df['Timestamp'] = pd.to_datetime(
    df['Timestamp'], dayfirst=True, errors='coerce'
)  

# Extract date-time features
# Extract month for time-based analysis
df['Ad_Month'] = df['Timestamp'].dt.month  
# Extract hour to study click patterns
df['Ad_Hour'] = df['Timestamp'].dt.hour  

# 4. Remove unused columns
df.drop(
    columns=['Timestamp', 'Ad_Topic_Line', 'City', 'Country'],
    inplace=True
)  # Remove columns not used in this simple model

# 5. Check outliers
numeric_cols = df.select_dtypes(include='number').columns  # Select numerical columns
feature_cols = numeric_cols.drop('Clicked_on_Ad')  # Exclude target from feature checks

for col in feature_cols:
    sns.boxplot(x=df[col])  # Visualize possible outliers
    plt.title(f'Boxplot of {col}')  # Add graph title
    plt.show()  # Display the graph

# 6. Check skewness
for col in feature_cols:
    print(col, "Skewness:", df[col].skew())  # Measure distribution asymmetry

# 7. Separate features and target
# Input features for prediction
X = df.drop(columns=['Clicked_on_Ad'])  
y = df['Clicked_on_Ad']  # Target to predict

# 8. Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)  
# 80% for training and 20% for testing
#Inference: Train-Test Split divides the dataset into 
# 80% training data and 20% testing data. 
# This helps evaluate the model on unseen data and 
# estimate its prediction performance more reliably. 

# 9. Create preprocessing and classification pipeline
pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),  # Fill missing numerical values
    ('variance', VarianceThreshold(threshold=0.0)),  # Remove constant features
    ('scaler', StandardScaler()),  # Standardize numerical features
    ('model', LogisticRegression(max_iter=1000))  # Build a classification model
])

# 10. Train the model
pipeline.fit(X_train, y_train)  # Learn from training data

# 11. Evaluate the model
y_pred = pipeline.predict(X_test)  # Predict clicks for test data

print(classification_report(y_test, y_pred))  # Display precision, recall and F1-score
print("Test accuracy:", pipeline.score(X_test, y_test))  # Calculate test accuracy


'''
The Advertising dataset was preprocessed using 
missing-value handling, feature scaling, and data 
analysis. SMOTE was not used because the target classes
were balanced. Encoding was unnecessary 
because categorical columns were removed. 
Outlier treatment and skewness transformation were 
not applied because only analysis was performed. 
Logistic Regression was used to predict ad clicks.

'''