# TruthLens — Fake News Detection in Online Social Media

A complete full-stack fake news checker: paste any news text and get two
independent signals back — an ML classification (with a genuine confidence
score) and a live, relevance-ranked source verification status — instead
of one merged verdict.

- **Frontend:** HTML, CSS, JavaScript (navbar, splash screen, checker page, About / Tips / Latest News pages)
- **Backend:** Python (Flask) — no login/signup, open access
- **Machine Learning:** TF-IDF + Logistic Regression, trained on a **real
  news dataset of 6335 articles** (labeled Real/Fake, deduplicated to 6306
  unique articles) — **91.4% accuracy** on a held-out test set with **zero
  data leakage** between train and test (see "Honest note on accuracy"
  below). A separate, independent live-source-verification pipeline
  (Verified / Contradicted / Insufficient Evidence) is shown alongside the
  ML result, never merged into it.
- **Database:** SQLite — a single `results` table for check history/stats
- **Live news:** Google News RSS (no key needed, works out of the box) for
  related coverage after each prediction and for the Latest News page.
  Two optional upgrades layer on top automatically if configured: the
  official **Google Custom Search API** (real Google web results — title,
  link, snippet, just like a Google search page) and
  [NewsAPI.org](https://newsapi.org) (adds descriptions/thumbnails)

## Features

- ML classification (Real / Fake / Uncertain) with a genuine, non-inflated
  confidence score — never forced when the model isn't confident
- Independent live source verification (Verified / Supported, Contradicted,
  Insufficient Evidence, or Unavailable) — a search result existing is
  never treated as proof a claim is true
- Keyword-flag explanation ("why we flagged this") — contextual only,
  never used to decide the classification itself
- Relevance-ranked related news: results below a minimum relevance
  threshold are filtered out rather than padding the page
- Check history (view, delete individual entries, clear all)
- Live statistics (total / real / fake / unverified checked)
- About page, Tips page, and a Latest News page
- Splash screen on first load
- Responsive UI

## Folder structure
```
fake-news-detection/
├── app.py                 # Flask backend: prediction + news APIs
├── train_model.py         # Trains the ML model (run once)
├── requirements.txt
├── data/
│   └── news_dataset.csv   # 6335 real/fake news articles
├── model/                 # Pre-trained model (already included)
├── templates/
│   ├── base.html          # Navbar + splash screen + shared layout
│   ├── index.html         # Main checker page
│   ├── about.html
│   ├── tips.html
│   ├── latest_news.html
│   └── related_news.html
├── static/
│   ├── style.css
│   └── script.js
└── database.db            # Created automatically on first run
```

## How to run

1. **Install dependencies:**
   ```
   pip install -r requirements.txt
   ```

2. **(Optional) Add real Google Search / NewsAPI for richer results:**
   - Live news checking (related article + Latest News page) works out of
     the box using Google News RSS — no signup, no key needed.
   - **For real Google web search results** (title, link, snippet — exactly
     like a Google search page, not just news sites), set up the free
     **Google Custom Search API**:
     1. Go to https://programmablesearchengine.google.com/, create a
        search engine, and turn on "Search the entire web". Copy the
        **Search engine ID** — that's `GOOGLE_CSE_ID`.
     2. Go to https://console.cloud.google.com/apis/credentials, enable
        the "Custom Search API", and create an API key — that's
        `GOOGLE_CSE_API_KEY`. Free tier: 100 queries/day.
     3. Set both as environment variables before starting the app:
        ```
        # Windows PowerShell
        $env:GOOGLE_CSE_API_KEY="your_key_here"
        $env:GOOGLE_CSE_ID="your_cse_id_here"

        # Mac/Linux
        export GOOGLE_CSE_API_KEY="your_key_here"
        export GOOGLE_CSE_ID="your_cse_id_here"
        ```
   - If you'd rather have article descriptions and thumbnail images from
     news sources specifically, sign up free at https://newsapi.org/register
     and set `NEWSAPI_KEY` the same way.
   - Without any of these, the app still checks against live news — it
     just uses Google News RSS results directly. Priority when more than
     one is configured: Google Custom Search → NewsAPI → Google News RSS.

3. **(Optional) Retrain the model** — a trained model is already included
   in `model/`, so this step is optional unless you want to change the
   dataset:
   ```
   python train_model.py
   ```

4. **Start the website:**
   ```
   python app.py
   ```

5. **Open your browser:**
   ```
   http://127.0.0.1:5000
   ```

## How it matches your report

| Report section          | What's implemented                                                |
|--------------------------|--------------------------------------------------------------------|
| Frontend (HTML/CSS/JS)   | Navbar, splash screen, checker page, About/Tips/Latest News pages |
| Backend (Python)         | `app.py` — Flask routes, ML classification, independent evidence-verification pipeline |
| SQL Database             | `database.db` (SQLite): `results` table (`ml_result`, `ml_confidence`, `verification_status` columns) |
| Model training            | `train_model.py` — leakage-free split, TF-IDF + Logistic Regression, metrics saved to `model/` |
| Store result in DB       | Every `/predict` call inserts a row into `results`                |
| Display result to user   | Two separate result panels (AI Classification, Live Source Verification), live update via JavaScript |
| Live news verification   | Relevance-scored, deduplicated, ranked results via Google Custom Search / NewsAPI (when configured) or Google News RSS |

## Honest note on accuracy
This is a real, working machine-learning model (not a toy demo). `train_model.py`
splits the original, deduplicated articles into train/test **before** any
short-text augmentation is generated, so no snippet of a test article ever
leaks into training — the reported numbers are genuine generalization
performance, not inflated by leakage:

- **91.4% accuracy** on full-length, held-out test articles it never saw
  in any form during training.
- **76.7% accuracy** on short snippets carved from those same held-out
  test articles (also never trained on) — short text is genuinely harder
  to classify than full articles, which is why the app shows a
  confidence-based **Uncertain** result instead of forcing Real/Fake when
  the model isn't confident, and treats live source verification as a
  separate, independent signal rather than folding it into the ML result.

Full metrics (precision/recall/F1/confusion matrix) are written to
`model/evaluation_report.txt` and `model/metrics.json` every time you run
`python train_model.py`.

**Known limitation:** the underlying dataset is mostly 2016-era US
political news. On topics/styles far outside that (e.g. routine local
announcements, science briefs), the classifier can still be confidently
wrong — no confidence threshold fully catches this, since the model
computes a genuinely high probability for the wrong class on unfamiliar
vocabulary. This is a dataset-coverage limitation, not a bug, and isn't
fully fixable without a larger/more diverse training set or a different
model architecture. It's exactly why the ML result and live verification
are shown as two separate, clearly-labeled signals rather than one merged
verdict — always treat both as signals to investigate further, not a
final verdict.

**`data/indian_news_augment.csv` was expanded (September 2026)** with 152
additional hand-curated REAL/FAKE examples covering 2025-2026 India
politics, cricket, ISRO/space, international news, Bollywood, and
health/environment topics (105 REAL, 105 FAKE after dedup against the
existing file). Spot-checks after retraining show this genuinely helps
for facts close to what was added (e.g. classifying real 2026 film
releases or ISRO launches correctly with high confidence) — but it does
**not** fix the general out-of-domain weakness described above. A neutral
sentence about, say, a municipal recycling programme — a topic not
resembling anything added — still gets misclassified. 152 rows shifts the
model's memory of specific new facts/phrasings; it does not meaningfully
shift its overall sense of what "neutral, real-sounding" writing looks
like. Closing that gap for good needs a much larger and more topically
diverse dataset (thousands of rows across many ordinary, non-political
topics), not another small hand-curated batch.

## Important before you submit / deploy
- Flask's debug mode is **off by default**. Set `FLASK_DEBUG=1` as an
  environment variable if you want it on for local development:
  ```
  # Mac/Linux
  export FLASK_DEBUG=1
  # Windows PowerShell
  $env:FLASK_DEBUG="1"
  ```
  Leave it unset (or `0`) for anything resembling production/deployment.
- Google News RSS has no published rate limit but is unofficial (not a
  documented public API) — fine for a demo/viva; if you also set a
  NewsAPI key, its free tier is capped at 100 requests/day.
- `data/IFND.csv` in this repo is a leftover placeholder file (it contains
  a failed-download error message, not data) and is not referenced by any
  code — safe to delete or replace if you want to actually use IFND data.
