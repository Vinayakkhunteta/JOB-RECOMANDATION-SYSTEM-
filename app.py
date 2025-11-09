from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# Load files
VEC_PATH = "vectorizer.pkl"
MATRIX_PATH = "job_tfidf_matrix.pkl"
JOBS_PATH = "jobs_df.pkl"

with open(VEC_PATH, "rb") as f:
    vectorizer = pickle.load(f)
with open(MATRIX_PATH, "rb") as f:
    job_tfidf_matrix = pickle.load(f)
with open(JOBS_PATH, "rb") as f:
    jobs_df = pickle.load(f)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/recommend", methods=["POST"])
def recommend():
    data = request.get_json()
    query_text = data.get("text", "").strip()
    top_n = int(data.get("top_n", 5))

    if not query_text:
        return jsonify({"error": "Please enter some text"}), 400

    # Vectorize and find similarity
    q_vec = vectorizer.transform([query_text])
    sims = cosine_similarity(q_vec, job_tfidf_matrix).flatten()
    top_idx = np.argsort(-sims)[:top_n]

    results = []
    for i in top_idx:
        row = jobs_df.iloc[i]
        results.append({
            "title": row.get("title", ""),
            "company": row.get("company", ""),
            "location": row.get("location", ""),
            "skills": row.get("skills", ""),
            "description": row.get("description", ""),
            "score": round(float(sims[i]), 3)
        })

    return jsonify({"results": results})

if __name__ == "__main__":
    app.run(debug=True)
