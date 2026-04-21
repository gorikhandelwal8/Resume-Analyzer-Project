# ================================
# Resume Classification Model
# ================================

import pandas as pd
import numpy as np
import re
import pickle

# NLP
import nltk
import nltk
import matplotlib.pyplot as plt
nltk.download('stopwords')
nltk.download('wordnet')

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# ML
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

# ================================
# 1. Load Dataset
# ================================

# Change path if needed
df = pd.read_csv("Database/resume_dataset.csv")
print("Dataset Loaded Successfully")
print(df.head())

# ================================
# 2. Check Columns
# ================================

print("\nColumns:", df.columns)

# Make sure your dataset has these columns
# If names are different, change below
TEXT_COL = "Skills"
LABEL_COL = "JobRole"

# ================================
# 3. Text Cleaning Function
# ================================

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)

    words = text.split()
    words = [lemmatizer.lemmatize(word) for word in words if word not in stop_words]

    return " ".join(words)

# Apply cleaning
df["cleaned_resume"] = df[TEXT_COL].apply(clean_text)

print("\nText Cleaning Done")

# ================================
# 4. Feature Extraction (TF-IDF)
# ================================

tfidf = TfidfVectorizer(max_features=5000)

X = tfidf.fit_transform(df["cleaned_resume"]).toarray()
y = df[LABEL_COL]

print("\nTF-IDF Applied")

# ================================
# 5. Train-Test Split
# ================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ================================
# 6. Train Models
# ================================

# Logistic Regression
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)

y_pred_lr = lr.predict(X_test)
print("\nLogistic Regression Accuracy:", accuracy_score(y_test, y_pred_lr))

# SVM
svm = SVC()
svm.fit(X_train, y_train)

y_pred_svm = svm.predict(X_test)
print("SVM Accuracy:", accuracy_score(y_test, y_pred_svm))

# ================================
# 7. Choose Best Model
# ================================

# You can compare accuracy manually
# Here we choose SVM as default

model = svm

print("\n🔍 Training with GridSearch...")

# ==============================
# Logistic Regression
# ==============================

lr_params = {
    'C': [0.1, 1, 10],
    'solver': ['liblinear', 'lbfgs']
}

lr_grid = GridSearchCV(LogisticRegression(max_iter=1000), lr_params, cv=3)
lr_grid.fit(X_train, y_train)

lr_best = lr_grid.best_estimator_
lr_pred = lr_best.predict(X_test)

print("\nLogistic Best Params:", lr_grid.best_params_)
print("Logistic Accuracy:", accuracy_score(y_test, lr_pred))


# ==============================
# SVM
# ==============================

svm_params = {
    'C': [0.1, 1, 10],
    'kernel': ['linear', 'rbf']
}

svm_grid = GridSearchCV(SVC(), svm_params, cv=3)
svm_grid.fit(X_train, y_train)

svm_best = svm_grid.best_estimator_
svm_pred = svm_best.predict(X_test)

print("\nSVM Best Params:", svm_grid.best_params_)
print("SVM Accuracy:", accuracy_score(y_test, svm_pred))


# ==============================
# Random Forest
# ==============================

rf_params = {
    'n_estimators': [50, 100, 200],
    'max_depth': [None, 10, 20]
}

rf_grid = GridSearchCV(RandomForestClassifier(), rf_params, cv=3)
rf_grid.fit(X_train, y_train)

rf_best = rf_grid.best_estimator_
rf_pred = rf_best.predict(X_test)

print("\nRandom Forest Best Params:", rf_grid.best_params_)
print("Random Forest Accuracy:", accuracy_score(y_test, rf_pred))

print("\n🏆 Selecting Best Model...")

models = {
    "Logistic": (lr_best, accuracy_score(y_test, lr_pred)),
    "SVM": (svm_best, accuracy_score(y_test, svm_pred)),
    "RandomForest": (rf_best, accuracy_score(y_test, rf_pred))
}

best_model_name = max(models, key=lambda x: models[x][1])
best_model = models[best_model_name][0]
best_accuracy = models[best_model_name][1]

print(f"\n🏆 Best Model: {best_model_name}")
print(f"🎯 Best Accuracy: {best_accuracy}")

model = best_model

# ================================
# 8. Save Model
# ================================

pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(tfidf, open("vectorizer.pkl", "wb"))

print("\nModel and Vectorizer Saved Successfully!")

import matplotlib.pyplot as plt

# ==============================
# 9. JOB DISTRIBUTION GRAPH
# ==============================

import matplotlib.pyplot as plt
import os

print("\n📊 Generating Job Distribution Graph...")

job_counts = df[LABEL_COL].value_counts()

roles = job_counts.index
counts = job_counts.values

plt.figure()
plt.bar(roles, counts)

plt.xlabel("Job Roles")
plt.ylabel("Count")
plt.title("Job Role Distribution")

plt.xticks(rotation=45)

# ✅ FIXED PATH
base_dir = os.path.dirname(os.path.dirname(__file__))
static_path = os.path.join(base_dir, "static")
os.makedirs(static_path, exist_ok=True)

file_path = os.path.join(static_path, "job_distribution.png")

plt.savefig(file_path)
plt.close()

print("✅ Graph Saved Successfully!")

