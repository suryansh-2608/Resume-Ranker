import os
from typing import List
def extract_text_from_txt(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()

def extract_text_from_pdf(path: str) -> str:
    try:
        import PyPDF2
    except Exception:
        return ""
    text = []
    with open(path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages:
            try:
                text.append(page.extract_text() or "")
            except Exception:
                continue
    return "\\n".join(text)

def extract_text_from_docx(path: str) -> str:
    try:
        import docx
    except Exception:
        return ""
    try:
        doc = docx.Document(path)
        return "\\n".join([p.text for p in doc.paragraphs])
    except Exception:
        return ""

def extract_text(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".txt":
        return extract_text_from_txt(path)
    elif ext == ".pdf":
        return extract_text_from_pdf(path)
    elif ext in [".docx", ".doc"]:
        return extract_text_from_docx(path)
    else:
        return extract_text_from_txt(path)

def load_all_resumes(folder: str) -> List[dict]:
    resumes = []
    for fname in os.listdir(folder):
        full = os.path.join(folder, fname)
        if os.path.isfile(full):
            text = extract_text(full)
            resumes.append({"filename": fname, "text": text})
    return resumes

if __name__ == "__main__":
    folder = os.path.join("..", "data", "resumes")
    res = load_all_resumes(folder)
    for r in res:
        print("----", r["filename"], "----")
        print(r["text"][:300])
