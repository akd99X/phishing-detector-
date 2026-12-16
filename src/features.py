import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

from preprocess import clean_text, extract_features

FEATURE_COLUMNS = [
    "url_count",
    "email_count",
    "has_html",
    "keyword_hits",
    "text_length",
    "uppercase_ratio",
    "exclamation_count",
]


def build_text_vectorizer(max_features=10000):
    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        min_df=2,
        stop_words="english",
        sublinear_tf=True,
    )


def handcrafted_matrix(texts):
    rows = []
    for t in texts:
        feats = extract_features(t)
        rows.append([feats[c] for c in FEATURE_COLUMNS])
    return csr_matrix(np.array(rows, dtype=float))


def fit_transform(texts, max_features=10000):
    texts = [t if isinstance(t, str) else "" for t in texts]
    cleaned = [clean_text(t) for t in texts]
    vectorizer = build_text_vectorizer(max_features)
    tfidf = vectorizer.fit_transform(cleaned)
    hand = handcrafted_matrix(texts)
    combined = hstack([tfidf, hand]).tocsr()
    return combined, vectorizer


def transform(texts, vectorizer):
    texts = [t if isinstance(t, str) else "" for t in texts]
    cleaned = [clean_text(t) for t in texts]
    tfidf = vectorizer.transform(cleaned)
    hand = handcrafted_matrix(texts)
    return hstack([tfidf, hand]).tocsr()


def load_dataset(path, text_col="text_combined", label_col="label"):
    df = pd.read_csv(path)
    df = df[[text_col, label_col]].dropna()
    df[text_col] = df[text_col].astype(str)
    df[label_col] = df[label_col].astype(int)
    return df[text_col].tolist(), df[label_col].tolist()