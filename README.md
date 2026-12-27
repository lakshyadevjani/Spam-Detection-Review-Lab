# Spam Detection & Message Review Lab

A local, explainable five-classifier spam review dashboard and reproducible evaluation. This is a reworked educational derivative of [Adam PIERRE DAVID's spam-detection-project](https://github.com/adamspd/spam-detection-project), retaining its MIT license and the five-model ensemble concept. The fixtures, training pipeline, API guards, dashboard and tests in this copy are separate from the legacy dataset and serialized models.

![Dashboard using a fictional message](docs/dashboard.png)

## Run locally

Python 3.12 recommended. From this repository:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000. The app trains on a small fictional fixture at startup; no model downloads or cloud services are needed. Do not expose the development server to the internet.

- Single-message classification, batch review and metadata-only CSV prediction export.
- TF-IDF word and character features; Complement Naive Bayes, Random Forest, linear SVM, Logistic Regression and XGBoost.
- Each classifier votes ham/spam. Vote weights come from validation balanced accuracy; a weighted spam vote strictly above 50% is classified as spam. **This is not calibrated probability.**
- Separate lexical cues identify possible credential requests, urgency, payment language and URL patterns for manual review. Links are never opened. Ham is not proof of safety and a cue is not proof of phishing.

## Evaluation

```bash
python train_demo.py --out docs/metrics.json
python -m unittest discover -s tests -v
```

The generator creates 360 fictional messages in 60 families. Exact-normalized duplicates are removed; whole families stay in one split (216 train / 72 validation / 72 test). TF-IDF and model fitting use training only. Validation sets weights; test evaluates the frozen vote. The separately authored 12-message challenge is not used for fitting or weighting.

| Metric | Held-out synthetic test (72) | Off-template synthetic challenge (12) |
|---|---:|---:|
| Accuracy | 90.3% | 75.0% |
| Precision (spam) | 100.0% | 80.0% |
| Recall (spam) | 80.6% | 66.7% |
| F1 (spam) | 89.2% | 72.7% |
| TN / FP / FN / TP | 36 / 0 / 7 / 29 | 5 / 1 / 2 / 4 |

The ensemble misses seven held-out spam examples and two challenge examples. Naive Bayes alone scores 93.1% on the held-out fixture, outperforming the ensemble. These small balanced artificial datasets do not establish real-world effectiveness; the earlier repository's scores are not directly comparable. See [data card](docs/DATA_CARD.md) and [aggregate metrics](docs/metrics.json).

## Optional local training data

Use only an authorized, appropriately de-identified CSV with columns `label,text,group` (ham/spam or 0/1). Group related campaigns, conversations, template variants and duplicates together. The optional group column defaults to exact-normalized-text grouping only; that does **not** prevent near-duplicate leakage. The CLI prints aggregate metrics and does not save trained artifacts or raw predictions:

```bash
python train_demo.py --csv /path/to/authorized.csv --out local-metrics.json
```

The web demo always uses the fictional fixture. Do not commit private CSVs or pickle/joblib objects. No original raw corpus, previous prediction exports or model binaries are included.

## API

| Endpoint | Purpose |
|---|---|
| GET /health | Startup health |
| GET /metrics | Fixed aggregate evaluation |
| POST /predict | JSON object with text |
| POST /predict/batch | JSON object with texts (1–100) |
| POST /predict/csv | Multipart file with one text column (1–100 rows); exports metadata |
| GET /dataset/sample | Up to 12 fictional held-out samples |
| POST /metrics/run | Compatibility endpoint returning fixed metrics, not retraining |

The previous raw-text export and remote retraining behavior are intentionally removed; legacy serialized models are not loaded. See [security notes](docs/SECURITY.md). This is a teaching lab, not a production spam gateway or verified phishing detector.
