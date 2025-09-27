import streamlit as st
import os
from extract_text import load_all_resumes, extract_text
from rank_resumes import rank_with_tfidf, rank_with_sbert, load_job_description
from typing import List
import asyncio
asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
st.set_page_config(page_title="Resume Ranker", layout="wide")
st.title("🤖 Resume Ranker - Match resumes to Job Description")

st.sidebar.header("Options")
mode = st.sidebar.selectbox("Ranking Mode", ["tfidf", "sbert"])
uploaded_jd = st.sidebar.file_uploader("Upload Job Description (.txt)", type=["txt"])
uploaded_resumes = st.sidebar.file_uploader("Upload Resumes (.txt, .pdf, .docx)", accept_multiple_files=True, type=["txt","pdf","docx"])

# Use sample data if none uploaded
use_sample = st.sidebar.checkbox("Use sample data", value=True)

def save_temp_uploaded(file, folder="temp_uploads"):
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, file.name)
    with open(path, "wb") as f:
        f.write(file.getbuffer())
    return path

if uploaded_jd is not None:
    jd_path = save_temp_uploaded(uploaded_jd, "temp")
    job_desc = load_job_description(jd_path)
else:
    job_desc = load_job_description(os.path.join("data", "job_description.txt"))

# Load resumes
resumes = []
if uploaded_resumes:
    temp_paths = [save_temp_uploaded(f, "temp") for f in uploaded_resumes]
    from extract_text import extract_text as extract_from_path
    for p in temp_paths:
        resumes.append({"filename": os.path.basename(p), "text": extract_from_path(p)})
elif use_sample:
    resumes = load_all_resumes(os.path.join("data", "resumes"))

st.header("Job Description")
st.write(job_desc[:1000] + ("..." if len(job_desc) > 1000 else ""))

st.header("Resume Ranking Results")
if st.button("Rank Resumes"):
    with st.spinner("Ranking..."):
        if mode == "tfidf":
            results = rank_with_tfidf(job_desc, resumes, top_k=len(resumes))
        else:
            try:
                results = rank_with_sbert(job_desc, resumes, top_k=len(resumes))
            except Exception as e:
                st.error("SBERT mode failed. Make sure sentence-transformers is installed. Falling back to TF-IDF.")
                results = rank_with_tfidf(job_desc, resumes, top_k=len(resumes))
    # Display results
    for rank, (fname, score) in enumerate(results, start=1):
        st.subheader(f"#{rank} — {fname} (score: {score:.3f})")
        # show a snippet
        txt = next((r["text"] for r in resumes if r["filename"] == fname), "")
        st.write(txt[:800] + ("..." if len(txt) > 800 else ""))
        st.markdown("---")

st.markdown("Built with ❤️ — try uploading your own JD and resumes!")