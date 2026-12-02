"""NoteFind evaluation + abstain-gate training.
Pretrained retriever: sentence-transformers all-MiniLM-L6-v2 (Apache-2.0), NOT trained by us.
What we train: a small logistic-regression 'is this answerable from the notes?' gate.
Data: SQuAD v1.1 dev (CC BY-SA 4.0). One article's paragraphs = one student's 'notes'.
Up to 60 questions per article (CPU time cap). Split by ARTICLE (train/val/test = 12/12/24) so test notes never appear in training.
The gate is trained and tested on small notes (6-10 paragraphs) like real use; paragraph top1/top3 are measured on the full article (about 43 paragraphs).
Answerable question = from the same article. Unanswerable = question from a different article.
"""
import json, re, random, numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support
SEED = 42; random.seed(SEED); np.random.seed(SEED)
data = json.load(open("dev.json"))["data"]
arts = list(range(len(data))); random.shuffle(arts)
split = {"train": arts[:12], "val": arts[12:24], "test": arts[24:]}
m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
def sents(p): return [s.strip() for s in re.split(r"(?<=[.!?])\s+", p) if len(s.strip()) > 10]
cache = {}
def prep(ai):
    if ai in cache: return cache[ai]
    paras = [p["context"] for p in data[ai]["paragraphs"]]
    pe = m.encode(paras, normalize_embeddings=True, batch_size=64)
    qs = [(q["question"], [a["text"] for a in q["answers"]], pi) for pi, p in enumerate(data[ai]["paragraphs"]) for q in p["qas"]]
    random.Random(ai).shuffle(qs); qs = qs[:60]   # cap: 60 questions per article for CPU time
    qe = m.encode([q[0] for q in qs], normalize_embeddings=True, batch_size=128)
    cache[ai] = (paras, pe, qs, qe); return cache[ai]
def feats(sc):
    o = np.sort(sc)[::-1]; return [o[0], o[0] - o[1], o[0] - o[:5].mean()]
def build(name):
    X, y, ret = [], [], []
    for ai in split[name]:
        paras, pe, qs, qe = prep(ai)
        for i, (q, ans, pi) in enumerate(qs):
            sc = pe @ qe[i]
            rr = random.Random(ai*1000+i); k = rr.randint(5, 9)   # gate sees small notes (6-10 paragraphs) like real use
            sub = [pi] + rr.sample([x for x in range(len(paras)) if x != pi], min(k, len(paras)-1))
            X.append(feats(sc[sub])); y.append(1)
            top = np.argsort(-sc)[:3]; ret.append((int(top[0] == pi), int(pi in top), paras, ans, qe[i], top[0]))
        others = [a for a in split[name] if a != ai]
        rng = random.Random(ai)
        for _ in range(len(qs)):          # equal number of off-topic questions
            oa = rng.choice(others); _, _, oqs, oqe = prep(oa)
            j = rng.randrange(len(oqs)); sc = pe @ oqe[j]
            sub = rng.sample(range(len(paras)), min(rng.randint(6, 10), len(paras)))
            X.append(feats(sc[sub])); y.append(0)
    return np.array(X), np.array(y), ret
import os, pickle
if os.path.exists("emb.pkl"): cache.update(pickle.load(open("emb.pkl","rb")))
Xtr, ytr, _ = build("train"); Xva, yva, _ = build("val"); Xte, yte, rte = build("test")
pickle.dump(cache, open("emb.pkl","wb"))
clf = LogisticRegression(max_iter=1000).fit(Xtr, ytr)
pva = clf.predict_proba(Xva)[:, 1]
best = max(((t, 2*((pva[yva==1]>=t).mean())*((pva[yva==0]<t).mean())/(((pva[yva==1]>=t).mean())+((pva[yva==0]<t).mean())+1e-9)) for t in np.arange(0.1, 0.95, 0.05)), key=lambda x: x[1])
thr = float(best[0])
pte = clf.predict_proba(Xte)[:, 1]; pred = (pte >= thr).astype(int)
p, r, f, _ = precision_recall_fscore_support(yte, pred, average="binary")
top1 = float(np.mean([x[0] for x in rte])); top3 = float(np.mean([x[1] for x in rte]))
# answer-in-best-sentence on test (answerable only)
hit = 0; smemo = {}
for paras, ansl, qv, t in [(x[2], x[3], x[4], x[5]) for x in rte]:
    key = paras[t]
    if key not in smemo:
        _ss = sents(key); smemo[key] = (_ss, m.encode(_ss, normalize_embeddings=True))
    ss, se = smemo[key]; bs = ss[int(np.argmax(se @ qv))]
    hit += any(a.lower() in bs.lower() for a in ansl)
res = {"model": "all-MiniLM-L6-v2 (pretrained, not trained by us)", "gate": "LogisticRegression on 3 similarity features, trained on 12 articles",
 "split_articles": {k: len(v) for k, v in split.items()}, "seed": SEED, "gate_threshold": thr,
 "test": {"n_questions": int(len(yte)), "answerable": int(yte.sum()),
   "paragraph_top1": round(top1, 4), "paragraph_top3": round(top3, 4),
   "answer_in_best_sentence": round(hit / len(rte), 4),
   "gate_auc": round(float(roc_auc_score(yte, pte)), 4), "gate_accuracy": round(float((pred == yte).mean()), 4),
   "gate_precision_answerable": round(float(p), 4), "gate_recall_answerable": round(float(r), 4), "gate_f1": round(float(f), 4),
   "baseline_gate_top1_score_only_auc": round(float(roc_auc_score(yte, Xte[:, 0])), 4)},
 "val_best_f1": round(best[1], 4),
 "note": "Metrics only on untouched test articles. Off-topic questions are an easy proxy for 'not in my notes'; real students ask harder near-miss questions."}
json.dump(res, open("metrics.json", "w"), indent=2)
import pickle; pickle.dump({"coef": clf.coef_.tolist(), "intercept": clf.intercept_.tolist(), "thr": thr}, open("gate.pkl", "wb"))
print(json.dumps(res, indent=2))
