"""NoteFind: ask questions about your own study notes. Runs locally, nothing leaves your machine."""
import os, re, pickle, io
import numpy as np
from flask import Flask, request, jsonify, render_template
from sentence_transformers import SentenceTransformer

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024
MODEL = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
G = pickle.load(open(os.path.join(os.path.dirname(__file__), "gate.pkl"), "rb"))
COEF, B, THR = np.array(G["coef"][0]), G["intercept"][0], G["thr"]

def sentences(p): return [s.strip() for s in re.split(r"(?<=[.!?])\s+", p) if len(s.strip()) > 10]
def paragraphs(text):
    ps = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", text)]
    return [p for p in ps if len(p) > 30]
def answerable_prob(sc):
    o = np.sort(sc)[::-1]
    f = np.array([o[0], o[0] - (o[1] if len(o) > 1 else 0), o[0] - o[:5].mean()])
    return float(1 / (1 + np.exp(-(f @ COEF + B))))

@app.route("/")
def index(): return render_template("index.html")

@app.route("/ask", methods=["POST"])
def ask():
    j = request.get_json(force=True)
    paras = paragraphs(j.get("notes", "")); q = (j.get("question") or "").strip()
    if len(paras) < 2: return jsonify({"error": "Paste at least two paragraphs of notes (separate them with a blank line)."}), 400
    if not q: return jsonify({"error": "Type a question."}), 400
    pe = MODEL.encode(paras, normalize_embeddings=True); qe = MODEL.encode([q], normalize_embeddings=True)[0]
    sc = pe @ qe; p = answerable_prob(sc)
    top = np.argsort(-sc)[:3]; out = []
    for t in top:
        ss = sentences(paras[t]) or [paras[t]]
        se = MODEL.encode(ss, normalize_embeddings=True); b = int(np.argmax(se @ qe))
        out.append({"paragraph": paras[t], "best_sentence": ss[b], "score": round(float(sc[t]), 3)})
    return jsonify({"answerable_prob": round(p, 3), "abstained": p < THR, "results": out})

@app.route("/pdf", methods=["POST"])
def pdf():
    from pypdf import PdfReader
    f = request.files.get("file")
    if not f: return jsonify({"error": "no file"}), 400
    try: txt = "\n\n".join((pg.extract_text() or "") for pg in PdfReader(io.BytesIO(f.read())).pages)
    except Exception: return jsonify({"error": "Could not read that PDF."}), 400
    return jsonify({"text": txt})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
