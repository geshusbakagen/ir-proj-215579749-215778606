# -----------------------------
# IMPORTS
# -----------------------------
from flask import Flask, request, jsonify
from inverted_index_gcp import InvertedIndex
import math
from collections import defaultdict, Counter
import pandas as pd
import glob
import re
import nltk
from nltk.corpus import stopwords

from google.cloud import storage
import sqlite3
import os

# -----------------------------
# SETUP BUCKET + SQLITE DB
# -----------------------------
bucket_name = "215579749"
blob_path = "metadata/doc_titles.db"
local_db_path = "/tmp/doc_titles.db"

if not os.path.exists(local_db_path):
    client = storage.Client()
    bucket = client.bucket(bucket_name)
    blob = bucket.blob(blob_path)
    blob.download_to_filename(local_db_path)
    print(f"Downloaded doc_titles.db to {local_db_path}")

conn = sqlite3.connect(local_db_path, check_same_thread=False)

def get_titles_batch(doc_ids):
    """Fetch titles for a list of doc_ids in a single query."""
    if not doc_ids:
        return {}
    placeholders = ",".join("?" for _ in doc_ids)
    query = f"SELECT docid, title FROM titles WHERE docid IN ({placeholders})"
    rows = conn.execute(query, tuple(doc_ids)).fetchall()
    return {docid: title for docid, title in rows}

# -----------------------------
# TOKENIZER
# -----------------------------
nltk.download('stopwords')
english_stopwords = frozenset(stopwords.words('english'))
RE_WORD = re.compile(r"""[\#\@\w](['\-]?\w){2,24}""", re.UNICODE)

def tokenize(text):
    tokens = [token.group() for token in RE_WORD.finditer(text.lower())]
    return [t for t in tokens if t not in english_stopwords]

# -----------------------------
# LOAD INVERTED INDEXES FROM GCP
# -----------------------------
inverted_index_body    = InvertedIndex.read_index("postings_gcp_body", "index", bucket_name=bucket_name)
inverted_index_titles  = InvertedIndex.read_index("postings_gcp_title", "title_index", bucket_name=bucket_name)
inverted_index_anchors = InvertedIndex.read_index("postings_gcp_anchor", "anchor_index", bucket_name=bucket_name)

TOTAL_DOCS = len(inverted_index_body.df)

# -----------------------------
# LOAD PAGERANK
# -----------------------------
pagerank = {}
for path in glob.glob("pr/*.gz"):
    df = pd.read_csv(path)
    for doc_id, pr in zip(df["id"], df["pagerank"]):
        pagerank[int(doc_id)] = float(pr)

# -----------------------------
# TEMP PAGEVIEWS
# -----------------------------
pageviews = defaultdict(lambda: 0)

# -----------------------------
# FLASK APP
# -----------------------------
app = Flask(__name__)
app.config['JSONIFY_PRETTYPRINT_REGULAR'] = False

# -----------------------------
# /search ENDPOINT
# -----------------------------
@app.route("/search")
def search():
    query = request.args.get('query', '')
    if not query:
        return jsonify([])

    query_tokens = tokenize(query)
    query_tf = Counter(query_tokens)
    N = len(inverted_index_body.df)

    # BODY TF-IDF
    query_vec = {t: tf * math.log((N+1)/(inverted_index_body.df.get(t, 0)+1))
                 for t, tf in query_tf.items()}
    query_norm = math.sqrt(sum(v*v for v in query_vec.values()))

    body_scores = defaultdict(float)
    body_norms = defaultdict(float)

    for token, q_tfidf in query_vec.items():
        posting_list = inverted_index_body.read_a_posting_list("", token, bucket_name=bucket_name)
        idf = math.log((N+1)/(inverted_index_body.df.get(token, 0)+1))
        for doc_id, tf in posting_list:
            tfidf_d = tf * idf
            body_scores[doc_id] += q_tfidf * tfidf_d
            body_norms[doc_id] += tfidf_d**2

    for doc_id in body_scores:
        if body_norms[doc_id] > 0 and query_norm > 0:
            body_scores[doc_id] /= (math.sqrt(body_norms[doc_id]) * query_norm)

    # TITLE
    title_scores = Counter()
    for token in set(query_tokens):
        posting_list = inverted_index_titles.read_a_posting_list("", token, bucket_name=bucket_name)
        for doc_id, _ in posting_list:
            title_scores[doc_id] += 1

    # ANCHOR
    anchor_scores = Counter()
    for token in set(query_tokens):
        posting_list = inverted_index_anchors.read_a_posting_list("", token, bucket_name=bucket_name)
        for doc_id, _ in posting_list:
            anchor_scores[doc_id] += 1

    # COMBINE
    final_scores = defaultdict(float)
    for doc_id, score in body_scores.items():
        final_scores[doc_id] += 0.7 * score
    for doc_id, score in title_scores.items():
        final_scores[doc_id] += 0.2 * score
    for doc_id, score in anchor_scores.items():
        final_scores[doc_id] += 0.1 * score

    ranked = sorted(final_scores.items(), key=lambda x: x[1], reverse=True)
    doc_ids = [doc_id for doc_id, _ in ranked[:100]]
    titles_dict = get_titles_batch(doc_ids)
    res = [(doc_id, titles_dict.get(doc_id, "No Title Available")) for doc_id in doc_ids]

    return jsonify(res)

# -----------------------------
# /search_body
# -----------------------------
@app.route("/search_body")
def search_body():
    query = request.args.get('query', '')
    if not query:
        return jsonify([])

    query_tokens = tokenize(query)
    query_tf = Counter(query_tokens)
    N = len(inverted_index_body.df)

    query_vec = {t: tf * math.log((N+1)/(inverted_index_body.df.get(t, 0)+1))
                 for t, tf in query_tf.items()}
    query_norm = math.sqrt(sum(v*v for v in query_vec.values()))

    doc_scores = defaultdict(float)
    doc_norms = defaultdict(float)

    for token, q_tfidf in query_vec.items():
        posting_list = inverted_index_body.read_a_posting_list("", token, bucket_name=bucket_name)
        idf = math.log((N+1)/(inverted_index_body.df.get(token, 0)+1))
        for doc_id, tf in posting_list:
            tfidf_d = tf * idf
            doc_scores[doc_id] += q_tfidf * tfidf_d
            doc_norms[doc_id] += tfidf_d**2

    for doc_id in doc_scores:
        if doc_norms[doc_id] > 0 and query_norm > 0:
            doc_scores[doc_id] /= (math.sqrt(doc_norms[doc_id]) * query_norm)

    ranked = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)
    doc_ids = [doc_id for doc_id, _ in ranked[:100]]
    titles_dict = get_titles_batch(doc_ids)
    res = [(doc_id, titles_dict.get(doc_id, "No Title Available")) for doc_id in doc_ids]

    return jsonify(res)

# -----------------------------
# /search_title
# -----------------------------
@app.route("/search_title")
def search_title():
    query = request.args.get('query', '')
    if not query:
        return jsonify([])

    tokens = set(tokenize(query))
    scores = Counter()
    for token in tokens:
        posting_list = inverted_index_titles.read_a_posting_list("", token, bucket_name=bucket_name)
        for doc_id, _ in posting_list:
            scores[doc_id] += 1

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    doc_ids = [doc_id for doc_id, _ in ranked]
    titles_dict = get_titles_batch(doc_ids)
    res = [(doc_id, titles_dict.get(doc_id, "No Title Available")) for doc_id in doc_ids]

    return jsonify(res)

# -----------------------------
# /search_anchor
# -----------------------------
@app.route("/search_anchor")
def search_anchor():
    query = request.args.get('query', '')
    if not query:
        return jsonify([])

    tokens = set(tokenize(query))
    scores = Counter()
    for token in tokens:
        posting_list = inverted_index_anchors.read_a_posting_list("", token, bucket_name=bucket_name)
        for doc_id, _ in posting_list:
            scores[doc_id] += 1

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    doc_ids = [doc_id for doc_id, _ in ranked]
    titles_dict = get_titles_batch(doc_ids)
    res = [(doc_id, titles_dict.get(doc_id, "No Title Available")) for doc_id in doc_ids]

    return jsonify(res)

# -----------------------------
# /get_pagerank
# -----------------------------
@app.route("/get_pagerank", methods=['POST'])
def get_pagerank():
    wiki_ids = request.get_json()
    if not wiki_ids:
        return jsonify([])
    return jsonify([pagerank.get(int(doc_id), 0.0) for doc_id in wiki_ids])

# -----------------------------
# /get_pageview
# -----------------------------
@app.route("/get_pageview", methods=['POST'])
def get_pageview():
    wiki_ids = request.get_json()
    if not wiki_ids:
        return jsonify([])
    return jsonify([pageviews.get(int(doc_id), 0) for doc_id in wiki_ids])

# -----------------------------
# MAIN
# -----------------------------
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8080, debug=False)
