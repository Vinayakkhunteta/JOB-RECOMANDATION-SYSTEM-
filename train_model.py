# train_model.py
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
import pickle
import os

# Paths
DATA_PATH = "jobs.csv"
VEC_PATH = "vectorizer.pkl"
MATRIX_PATH = "job_tfidf_matrix.pkl"
JOBS_PATH = "jobs_df.pkl"

def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    # create a combined text field
    df['text'] = df['title'].fillna('') + ' ' + df['description'].fillna('') + ' ' + df['skills'].fillna('')
    return df

def train_and_save(df):
    vectorizer = TfidfVectorizer(stop_words='english', max_features=5000, ngram_range=(1,2))
    tfidf_matrix = vectorizer.fit_transform(df['text'])
    # save
    with open(VEC_PATH, 'wb') as f:
        pickle.dump(vectorizer, f)
    with open(MATRIX_PATH, 'wb') as f:
        pickle.dump(tfidf_matrix, f)
    with open(JOBS_PATH, 'wb') as f:
        pickle.dump(df, f)
    print("Saved vectorizer, tfidf matrix and jobs dataframe.")

if __name__ == "__main__":
    if not os.path.exists(DATA_PATH):
        print(f"Data file {DATA_PATH} not found. Please create it.")
    else:
        df = load_data()
        train_and_save(df)
