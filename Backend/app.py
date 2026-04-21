from database import insert_data
from flask import Flask, render_template, request
import pickle
from parser import extract_text_from_pdf
from recommendation import recommend_jobs
import matplotlib.pyplot as plt
import os 
import sqlite3
app = Flask(__name__, 
            template_folder="../templates",
            static_folder="../static")


# Load model
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)

    words = text.split()
    words = [lemmatizer.lemmatize(word) for word in words if word not in stop_words]

    return " ".join(words)

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    
    name = request.form['name']
    file = request.files['resume']
    if not file.filename.endswith('.pdf'):
     return "⚠️ Please upload a PDF file only"
    if file:
        text = extract_text_from_pdf(file)
        # ❌ If PDF error
        if text == "Error reading PDF":
         return "⚠️ Invalid or corrupted PDF. Please upload a valid resume."

        transformed = vectorizer.transform([text]).toarray()
        prediction = model.predict(transformed)[0]

        # ✅ SAVE DATA
        insert_data(name, text, prediction)

        jobs = recommend_jobs(prediction)

        # ✅ ADD THIS (IMPORTANT)
        labels = jobs
        scores = [len(job) for job in jobs]   # dummy values (can improve later)

        return render_template("result.html",
                               prediction=prediction,
                               jobs=jobs,
                               labels=labels,
                               scores=scores)

    return "No file uploaded"

import matplotlib.pyplot as plt
import os

@app.route('/result', methods=['POST'])
def result():
    user_input = request.form['resume']

    cleaned = clean_text(user_input)
    vector = vectorizer.transform([cleaned])

    prediction = model.predict(vector)[0]

    # ✅ Get probabilities (IMPORTANT)
    try:
        probs = model.predict_proba(vector)[0]
        classes = model.classes_
    except:
        # fallback if model doesn't support predict_proba (like SVM default)
        classes = model.classes_
        probs = [1 if c == prediction else 0 for c in classes]

    # Convert to list
    roles = list(classes)
    scores = [round(p * 100, 2) for p in probs]

    # =============================
    # CREATE GRAPH DYNAMICALLY
    # =============================
    plt.figure(figsize=(8,4))
    plt.bar(roles, scores, color='skyblue')

    plt.xlabel("Job Roles")
    plt.ylabel("Match %")
    plt.title("Prediction Distribution")
    plt.xticks(rotation=45)

    graph_path = os.path.join('static', 'graph.png')
    plt.savefig(graph_path)
    plt.close()

    # Recommended jobs (top 3)
    top_jobs = sorted(zip(roles, scores), key=lambda x: x[1], reverse=True)[:3]
    jobs = [job[0] for job in top_jobs]

    return render_template(
        "result.html",
        prediction=prediction,
        jobs=jobs
    )

if __name__ == "__main__":
    app.run(debug=True)
