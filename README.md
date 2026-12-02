# NoteFind

Paste your study notes (or load a PDF), ask a question, and NoteFind shows the passages that answer it, with the best sentence highlighted. If your notes probably don't cover the question, it says "Not sure this is in your notes" instead of pretending.

Built for AI OpenBuild / Build Your First AI App (Devpost), December 2026. Runs fully on your machine, no API key, no account, nothing uploaded.

## How the AI works

- **Retriever (pretrained, not trained by us):** `sentence-transformers/all-MiniLM-L6-v2` (Apache-2.0) turns each paragraph and the question into vectors; cosine similarity ranks paragraphs, then sentences.
- **Gate (trained by us):** a small logistic regression on three similarity features (top score, margin to second, top score minus mean of top 5) predicts "is this answerable from these notes?". It is trained on 12 articles, tuned on 12, tested on 24 untouched articles.
- It retrieves passages. It does not write answers, so it cannot invent facts.

## Data

SQuAD v1.1 dev set (CC BY-SA 4.0, https://rajpurkar.github.io/SQuAD-explorer/). One Wikipedia article's paragraphs play the role of one student's notes. Answerable = a question from the same article. Not answerable = a question from a different article. Split by article. The dataset file is not committed; `python train.py` expects `dev.json` (download link above, `dev-v1.1.json`). Up to 60 questions per article are used (CPU time cap).

## Honest results (24 untouched test articles, 2,880 questions, half answerable)

| measure | value |
|---|---|
| Right paragraph is top-1 (full article, ~43 paragraphs) | 68.8% |
| Right paragraph in top-3 | 86.6% |
| Highlighted sentence contains the answer text | 57.0% |
| Gate AUC (answerable vs not) | 0.994 |
| Gate accuracy / precision / recall (answerable) | 96.4% / 98.0% / 94.8% |

Limits, stated plainly:

- The gate does **not** beat a simple baseline. Using the raw top similarity score alone gives AUC 0.994, the same as the trained gate. We kept it because it is calibrated to a probability, not because it wins.
- "Not answerable" here means an off-topic question. That is an easy test. Questions that are close to your notes but not covered will be harder, and we did not measure them.
- Only 57% of highlighted sentences contain the answer text. Read the whole passage.
- Short keyword-style questions can be wrongly flagged. Example: "What does RuBisCO do?" on the sample notes finds the right sentence but the gate says 35% likely, so it shows "Not sure" (a false abstain).
- SQuAD is Wikipedia prose. Messy lecture notes and equations will score lower.

## Run it

```bash
pip install -r requirements.txt
python app.py            # http://localhost:5000, click "Load sample notes"
python train.py          # optional: reproduce metrics (needs dev.json from SQuAD)
```

## AI assistance disclosure

An AI assistant (Claude-based coding agent working for the author) wrote the code, ran the training and evaluation, and drafted this README and the demo video. The author directed and reviewed the work. Third party: sentence-transformers, PyTorch, scikit-learn, Flask, pypdf, SQuAD, MiniLM.

## License

MIT, see LICENSE.
