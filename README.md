# 📊 Customer Churn Analysis, Prediction & Sentiment Analysis

## 📌 Project Overview
This project focuses on analyzing customer behavior, predicting churn, and understanding customer sentiment using data analytics, machine learning, and natural language processing techniques.

The project is divided into three key tasks:
- Task 1: Customer Churn Prediction (Machine Learning)
- Task 2: Interactive Dashboard (Power BI)
- Task 3: Sentiment Analysis (NLP)

---

## 🔷 Task 1: Customer Churn Prediction (Classification Modeling)

### 🎯 Objective
To build a machine learning model that predicts whether a customer will churn or not.

### ⚙️ Process
- Data preprocessing (encoding categorical variables and feature scaling)
- Splitting data into training and testing sets
- Training multiple models:
  - Logistic Regression
  - Decision Tree
  - Random Forest
- Model evaluation using:
  - Accuracy
  - Precision
  - Recall
  - F1-score
- Hyperparameter tuning using GridSearchCV

### 📊 Results
- Random Forest performed best with:
  - Highest accuracy
  - Strong precision
  - Good recall for identifying churners

### 💡 Key Insight
Customers with high service interactions, higher usage, and certain plan types are more likely to churn.

### Python Code 
``` Python
# I imported pandas for data manipulation and preprocessing tools like LabelEncoder and StandardScaler to prepare the data for machine learning.
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
# I loaded the dataset into a DataFrame for analysis.
df = pd.read_csv('churn-bigml-80.csv')
df
```
``` Python
# I removed irrelevant features that do not contribute to predicting churn why beacuse State doesnt help predict churn
df = df.drop(['State'], axis=1)
df

# Converts: Yes to 1, No to 0
# I encoded categorical variables into numerical format so that machine learning models can process them.

le = LabelEncoder()
df['International plan'] = le.fit_transform(df['International plan'])
df['Voice mail plan'] = le.fit_transform(df['Voice mail plan'])
df['Churn'] = le.fit_transform(df['Churn'])

df
```
``` Python
# Split features and target
# X = input variables, y = output (churn)

X = df.drop('Churn', axis=1)
y = df['Churn']
df
# Scaling
# I scaled the features to ensure that variables with larger values do not dominate the model.

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```
``` Python
# I split the data to evaluate the model on unseen data. 80% training and 20% testing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
```
``` Python
# Here, i'm comparing 3 models

models = {
    "Logistic Regression": LogisticRegression(),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier()
}

for name, model in models.items():
    model.fit(X_train, y_train)
    print(f"{name} trained")
# accuracy_score, precision_score, recall_score, f1_score
# These measures performance

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

for name, model in models.items():
    y_pred = model.predict(X_test)
    
    print(f"\n{name}")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Precision:", precision_score(y_test, y_pred))
    print("Recall:", recall_score(y_test, y_pred))
    print("F1 Score:", f1_score(y_test, y_pred))
```
``` Python
# This finds the best model settings automatically

from sklearn.model_selection import GridSearchCV

param_grid = {
    'n_estimators': [50, 100],
    'max_depth': [5, 10, None]
}

grid = GridSearchCV(RandomForestClassifier(), param_grid, cv=5)
grid.fit(X_train, y_train)

print("Best Params:", grid.best_params_)
```
``` Python
# This imports a tool that gives a full performance summary of my model.
# Storing my trained models in a dictionary so i can evaluate them one by one.
# I Looped through each model (Logistic, Decision Tree, Random Forest)

from sklearn.metrics import classification_report 
models = {'Logistic': lr, 'Decision Tree': dt, 'Random Forest': rf}
for name, model in models.items():
    y_pred = model.predict(X_test)
    print(f"\n{name}")
    print(classification_report(y_test, y_pred))
```
---

## 📊 Task 2: Power BI Dashboard

### 🎯 Objective
To create an interactive dashboard that visualizes customer churn patterns and insights.

### 📌 Dashboard Features
- KPI Cards:
  - Total Customers
  - Churned Customers
  - Churn Rate
- Churn Analysis by:
  - Customer Service Calls
  - International Plan
  - Voicemail Plan
- Usage Distribution
- Geographic Analysis (Map)
- Interactive Filters (Slicers)

---

### 📸 Dashboard Preview
<img width="1195" height="629" alt="Screenshot 2026-04-10 221254" src="https://github.com/user-attachments/assets/6be3579c-4b45-42d5-bddc-9b9c59e2c7fa" />
<img width="1195" height="630" alt="Screenshot 2026-04-10 221315" src="https://github.com/user-attachments/assets/2fefd30e-e29a-4365-ac34-69f2c0ac0a99" />

---

### 💡 Key Insights
- Customers with more service calls are more likely to churn
- Higher usage and charges are associated with higher churn
- Customers without voicemail plans churn more
- International plan users show higher churn rates

---

## 🧠 Task 3: Sentiment Analysis (NLP)

### 🎯 Objective
To analyze textual data and classify sentiments as positive, negative, or neutral.

### ⚙️ Process
- Text preprocessing:
  - Tokenization
  - Stopword removal
  - Lemmatization
- Sentiment analysis using TextBlob
- Visualization using bar charts and word clouds

### 📊 Output
- Sentiment classification (Positive, Negative, Neutral)
- Sentiment distribution visualization
- Word cloud showing frequent terms

---

### 💡 Key Insight
Sentiment analysis provides deeper understanding of customer opinions and complements churn prediction.

### Python Code
``` Python
# What i did first is 
# that I preprocessed the text data by converting it to lowercase, 
# tokenizing it into individual words, removing stopwords, 
# and applying lemmatization to reduce words to their base form.
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def preprocess(text):
    # Lowercase
    text = text.lower()
    
    # Tokenization
    words = word_tokenize(text)
    
    # Remove stopwords
    words = [word for word in words if word not in stop_words]
    
    # Lemmatization
    words = [lemmatizer.lemmatize(word) for word in words]
    
    return " ".join(words)

df['Clean_Text'] = df['Text'].apply(preprocess)
```
``` Python
# Here, I used TextBlob to calculate sentiment polarity scores and classified the text into positive, 
# negative, or neutral categories based on the polarity value.
df['Polarity'] = df['Clean_Text'].apply(lambda x: TextBlob(x).sentiment.polarity)

def get_sentiment(score):
    if score > 0:
        return 'Positive'
    elif score < 0:
        return 'Negative'
    else:
        return 'Neutral'

df['Predicted_Sentiment'] = df['Polarity'].apply(get_sentim
```
``` Python
# I visualized the distribution of sentiments to understand the overall tone of the dataset.
df['Predicted_Sentiment'].value_counts().plot(kind='bar')
plt.title("Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Count")
plt.show()
```
``` Python
# I generated a word cloud to highlight the most frequently occurring words in the dataset
text = " ".join(df['Clean_Text'])

wordcloud = WordCloud(width=800, height=400).generate(text)

plt.imshow(wordcloud)
plt.axis('off')
plt.title("Word Cloud")
plt.show()

# INSIGHTS 
# 1. Sentiment Distribution
# The dataset contains a mix of positive, negative, and neutral sentiments, with neutral being the most common.
# 2. Common Words
# The word cloud shows frequently used terms, which provide insight into key topics or customer concerns.
# 3. Model Observation
# The sentiment predictions align closely with the labeled data, indicating that TextBlob performs reasonably well for this task.

# SUMMARY
# In this task, I performed sentiment analysis on textual data by preprocessing the text using tokenization, stopword removal, 
# and lemmatization. I applied TextBlob to classify sentiments and visualized the results using bar charts and word clouds. 
# This analysis helps understand customer opinions and overall sentiment trends.
```
---

## 🚀 Conclusion

This project demonstrates the integration of:
- Machine Learning for prediction
- Data Visualization for insights
- NLP for understanding customer sentiment

It highlights how data-driven approaches can help businesses:
- Identify at-risk customers
- Improve customer experience
- Reduce churn

---

## 🛠 Tools & Technologies
- Python (pandas, scikit-learn, nltk, TextBlob)
- Power BI
- Matplotlib
- WordCloud

---

## 👩‍💻 Author
Stephanie Olisa
