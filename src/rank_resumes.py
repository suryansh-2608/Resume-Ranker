import os, math
from typing import List, Dict, Tuple
import numpy as np
import pandas as pd

def load_job_description(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()

def rank_with_tfidf(job_desc: str, resumes: List[dict], top_k=10) -> List[Tuple[str, float]]:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    corpus = [job_desc] + [r["text"] for r in resumes]
    vect = TfidfVectorizer(stop_words='english', max_features=5000)
    X = vect.fit_transform(corpus)
    job_vec = X[0]
    sim = cosine_similarity(job_vec, X[1:]).flatten()
    results = [(resumes[i]["filename"], float(sim[i])) for i in range(len(resumes))]
    results.sort(key=lambda x: x[1], reverse=True)
    return results[:top_k]

def rank_with_sbert(job_desc: str, resumes: List[dict], top_k=10) -> List[Tuple[str, float]]:
    try:
        from sentence_transformers import SentenceTransformer, util
    except Exception as e:
        raise ImportError("sentence-transformers is required for sbert mode. Install: pip install sentence-transformers") from e
    model = SentenceTransformer('all-MiniLM-L6-v2')
    texts = [job_desc] + [r["text"] for r in resumes]
    embeddings = model.encode(texts, convert_to_tensor=True)
    job_emb = embeddings[0]
    resume_embs = embeddings[1:]
    sims = util.cos_sim(job_emb, resume_embs).cpu().numpy().flatten().tolist()
    results = [(resumes[i]["filename"], float(sims[i])) for i in range(len(resumes))]
    results.sort(key=lambda x: x[1], reverse=True)
    return results[:top_k]

if __name__ == "__main__":
    jd_path = os.path.join("..", "data", "job_description.txt")
    resumes_folder = os.path.join("..", "data", "resumes")
    from extract_text import load_all_resumes
    resumes = load_all_resumes(resumes_folder)
    jd = load_job_description(jd_path)
    print("Ranking (TF-IDF):")
    print(rank_with_tfidf(jd, resumes))
    try:
        print("Ranking (SBERT):")
        print(rank_with_sbert(jd, resumes))
    except Exception as e:
        print("SBERT not available:", e)
