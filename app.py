import os
from dotenv import load_dotenv
load_dotenv()
import logging
import re
import sqlite3
import xml.etree.ElementTree as ET
from datetime import datetime
from difflib import SequenceMatcher
from urllib.parse import urlparse

import joblib
import requests
from flask import Flask, jsonify, render_template, request

# -----------------------------
# Logging
# -----------------------------
logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO"),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("truthlens")

# -----------------------------
# Project Paths
# -----------------------------
APP_DIR = os.path.dirname(os.path.abspath(__file__))

DB_PATH = os.path.join(APP_DIR, "database.db")
MODEL_PATH = os.path.join(APP_DIR, "model", "fake_news_model.pkl")
VECTORIZER_PATH = os.path.join(APP_DIR, "model", "vectorizer.pkl")

app = Flask(__name__)

# -----------------------------
# Load ML Model
# -----------------------------
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "model/fake_news_model.pkl not found. Run `python train_model.py` first."
    )

if not os.path.exists(VECTORIZER_PATH):
    raise FileNotFoundError(
        "model/vectorizer.pkl not found. Run `python train_model.py` first."
    )

try:
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    logger.info("Model and vectorizer loaded successfully.")
except Exception:
    logger.exception("Failed to load model/vectorizer.")
    raise

# -----------------------------
# Classification configuration
# -----------------------------
# The model's own predicted probability for the class it picked is used as
# its confidence. Below this threshold the model is not confident enough to
# call something Real or Fake, so we say "Uncertain" instead of forcing a
# guess (requirement: never force Real/Fake when the model itself is
# unsure). This is a genuine probability threshold, not a display trick —
# nothing here inflates the number shown to the user.
ML_CONFIDENCE_THRESHOLD = 0.60

# Text shorter than this has too little signal for the TF-IDF/Logistic
# Regression pipeline to say anything meaningful; we ask for more text
# instead of guessing.
MIN_WORDS_FOR_CLASSIFICATION = 3

# -----------------------------
# Fake Keywords (explanatory only — NEVER used to decide the label)
# -----------------------------
FAKE_KEYWORDS = [
    "shocking",
    "secret",
    "miracle",
    "anonymous source",
    "government hiding",
    "forward this message",
    "conspiracy",
    "unverified",
    "aliens",
    "cure in days",
]


def find_keywords(text):
    text = text.lower()
    return [k for k in FAKE_KEYWORDS if k in text]


# -----------------------------
# NewsAPI Config
# -----------------------------
# Get a free key at https://newsapi.org/register and set it as an
# environment variable before running the app:
#   Windows (PowerShell): $env:NEWSAPI_KEY="your_key_here"
#   Mac/Linux:             export NEWSAPI_KEY="your_key_here"
NEWSAPI_KEY = os.environ.get("NEWSAPI_KEY", "")
NEWSAPI_EVERYTHING_URL = "https://newsapi.org/v2/everything"
NEWSAPI_TOP_HEADLINES_URL = "https://newsapi.org/v2/top-headlines"

# -----------------------------
# Google Custom Search JSON API (optional — real Google web search)
# -----------------------------
# Setup: https://programmablesearchengine.google.com/ (create a search
# engine, turn on "Search the entire web") to get GOOGLE_CSE_ID, then
# https://console.cloud.google.com/apis/credentials to get GOOGLE_CSE_API_KEY.
GOOGLE_CSE_API_KEY = os.environ.get("GOOGLE_CSE_API_KEY", "")
GOOGLE_CSE_ID = os.environ.get("GOOGLE_CSE_ID", "")
GOOGLE_CSE_URL = "https://www.googleapis.com/customsearch/v1"

# -----------------------------
# Google News RSS (no API key required)
# -----------------------------
# NewsAPI's free tier needs a key, so without one every live-check would
# silently fail. Google News RSS needs no key at all, so it's the source
# that's always available; NewsAPI/Google CSE are used on top when a key
# IS set, for richer data (descriptions, images, real web search).
GOOGLE_NEWS_RSS_SEARCH_URL = "https://news.google.com/rss/search"
GOOGLE_NEWS_RSS_HEADLINES_URL = "https://news.google.com/rss"

# Reputable/major outlets get a small relevance boost when ranking sources.
# This is a light preference, not a filter — smaller/local outlets are
# never excluded outright.
REPUTABLE_DOMAINS = {
    "reuters.com", "apnews.com", "bbc.com", "bbc.co.uk", "theguardian.com",
    "npr.org", "aljazeera.com", "cnn.com", "nytimes.com", "washingtonpost.com",
    "thehindu.com", "hindustantimes.com", "indianexpress.com",
    "timesofindia.indiatimes.com", "ndtv.com", "livemint.com", "pib.gov.in",
    "who.int", "un.org",
}

# Phrases that, when present in a genuinely relevant source, suggest the
# source is debunking/contradicting the claim rather than supporting it.
# This is a heuristic signal, not a certainty — it only ever changes the
# verification status, never the ML classification.
CONTRADICTION_MARKERS = [
    "fake news", "hoax", "debunked", "debunk", "false claim", "is false",
    "not true", "misleading", "fact check", "fact-check", "no evidence",
    "denies", "denied", "rumor", "rumour", "clarifies", "clarification",
    "did not happen", "never happened",
]

# Generic connector/action words that carry no topical signal, plus common
# romanized Hindi/Hinglish filler words — users often type queries as
# Hinglish (e.g. "assam me flood aaya"), and English headlines will never
# contain "aaya"/"hua" even when the underlying story is genuinely real.
STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "will", "has",
    "have", "had", "was", "were", "are", "been", "being", "begins",
    "begin", "began", "against", "over", "into", "onto", "amid", "amidst",
    "after", "before", "during", "under", "about", "near", "set", "says",
    "said", "reports", "report", "says", "you", "your", "its", "it's",
    "they", "them", "their", "there", "here", "what", "who", "when",
    "where", "why", "how", "did", "does", "not",
    # Hinglish/romanized Hindi fillers
    "hai", "hain", "tha", "thi", "hoga", "hogi", "honge",
    "kya", "kyun", "kaise", "kab", "kahan", "yeh", "yah", "woh", "wah",
    "iska", "uska", "iski", "uski", "mein", "hum", "aap", "unka",
    "aur", "bhi", "toh", "hi", "nahi", "nhi",
    "hua", "hui", "huye", "hue", "gaya", "gayi", "gaye",
    "aaya", "aayi", "aaye", "raha", "rahi", "rahe",
    "wala", "wali", "wale", "kar", "karo", "kiya", "diya", "liya",
    "abhi", "phir", "fir", "waha", "yaha",
}

# Relevance thresholds (0-1 scale, see score_relevance()).
RELATED_NEWS_RELEVANCE_THRESHOLD = 0.28
VERIFICATION_RELEVANCE_THRESHOLD = 0.32
MIN_SOURCES_FOR_VERIFIED = 2


# -----------------------------
# Database
# -----------------------------
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS results(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            news_text TEXT,
            result TEXT,
            confidence REAL,
            checked_on TEXT
        )
    """)

    # Migrate older databases in place: add the new columns that separate
    # ML classification from evidence-based verification, without touching
    # existing rows/columns.
    cur.execute("PRAGMA table_info(results)")
    existing_cols = {row[1] for row in cur.fetchall()}
    migrations = {
        "ml_result": "TEXT",
        "ml_confidence": "REAL",
        "verification_status": "TEXT",
    }
    for col, col_type in migrations.items():
        if col not in existing_cols:
            cur.execute(f"ALTER TABLE results ADD COLUMN {col} {col_type}")
            logger.info("Migrated database: added column '%s'", col)

    conn.commit()
    conn.close()


init_db()


# =============================================================================
# TEXT ANALYSIS: key term / entity extraction, relevance scoring, dedup
# (shared by live verification AND related-news ranking, so both problems
# use exactly one relevance pipeline instead of two different heuristics)
# =============================================================================
def extract_key_terms(text, max_terms=12):
    """Pull out the words most likely to identify the actual story: capitalized
    multi-word sequences (proper nouns/entities), standalone numbers, then
    the remaining significant content words. Order reflects importance."""
    text = text.strip()

    entities = re.findall(r"\b[A-Z][a-zA-Z.]*(?:\s+[A-Z][a-zA-Z.]*)*\b", text)
    entities = [e.strip() for e in entities if len(e.strip()) > 2]

    numbers = re.findall(r"\b\d{2,4}\b", text)

    words = re.findall(r"[A-Za-z0-9']+", text.lower())
    content_words = [w for w in words if len(w) > 2 and w not in STOPWORDS]

    ordered, seen = [], set()
    for term in entities + numbers + content_words:
        key = term.lower()
        if key not in seen:
            seen.add(key)
            ordered.append(term)
        if len(ordered) >= max_terms:
            break

    return ordered


def build_search_query(text):
    """Focused search query built from the claim's key terms/entities,
    rather than just the first N words of raw input."""
    terms = extract_key_terms(text, max_terms=10)
    if not terms:
        text = re.sub(r"\s+", " ", text)
        return " ".join(text.split()[:12])
    return " ".join(terms)


def _significant_words(text):
    return {
        w for w in re.findall(r"[a-z0-9']+", text.lower())
        if len(w) > 2 and w not in STOPWORDS
    }


def score_relevance(claim_text, article):
    """Relevance of a candidate article to the user's claim, 0-1.
    Combines keyword/vocabulary overlap, entity-term hits, and title
    similarity, plus a small reputable-source nudge. This is the single
    scoring function used both for live-verification evidence and for the
    Related News ranking, so 'related' means the same thing everywhere."""
    title = article.get("title") or ""
    description = article.get("description") or ""
    candidate_text = f"{title} {description}"

    claim_words = _significant_words(claim_text)
    candidate_words = _significant_words(candidate_text)
    if not claim_words or not candidate_words:
        return 0.0

    overlap = claim_words & candidate_words
    coverage = len(overlap) / len(claim_words)          # how much of the claim shows up
    jaccard = len(overlap) / len(claim_words | candidate_words)

    entities = [e for e in extract_key_terms(claim_text, max_terms=8) if e[:1].isupper()]
    if entities:
        candidate_lower = candidate_text.lower()
        hits = sum(1 for e in entities if e.lower() in candidate_lower)
        entity_score = hits / len(entities)
    else:
        entity_score = 0.0

    title_sim = SequenceMatcher(None, claim_text.lower()[:200], title.lower()).ratio()

    score = (0.45 * coverage) + (0.20 * jaccard) + (0.20 * entity_score) + (0.15 * title_sim)

    domain = _domain_of(article.get("link", ""))
    if domain and any(domain == d or domain.endswith("." + d) for d in REPUTABLE_DOMAINS):
        score = min(1.0, score + 0.05)

    return round(min(score, 1.0), 4)


def _domain_of(url):
    try:
        netloc = urlparse(url).netloc.lower()
        return netloc[4:] if netloc.startswith("www.") else netloc
    except Exception:
        return ""


def is_valid_article_url(url):
    """Basic sanity check before ever showing a URL to the user — must be
    a well-formed http(s) link. We never fabricate or rewrite URLs; this
    only filters out malformed/unsafe ones that a source might return."""
    if not url:
        return False
    try:
        parsed = urlparse(url)
        return parsed.scheme in ("http", "https") and bool(parsed.netloc)
    except Exception:
        return False


def dedupe_articles(articles):
    """Remove exact-link duplicates and near-duplicate titles (same story
    reported with a near-identical headline by an aggregator)."""
    seen_links = set()
    seen_titles = []
    result = []

    for a in articles:
        link = a.get("link", "")
        title_norm = re.sub(r"\W+", "", (a.get("title") or "").lower())

        if link and link in seen_links:
            continue
        if title_norm and any(
            SequenceMatcher(None, title_norm, t).ratio() > 0.88 for t in seen_titles
        ):
            continue

        if link:
            seen_links.add(link)
        if title_norm:
            seen_titles.append(title_norm)
        result.append(a)

    return result


def rank_relevant_articles(claim_text, candidates, threshold, limit=8):
    """Score, filter (minimum relevance threshold), dedupe, and rank
    candidates. Returns only articles that are actually about the claim —
    never 'the first N results' regardless of relevance."""
    valid = [a for a in candidates if is_valid_article_url(a.get("link", ""))]
    deduped = dedupe_articles(valid)

    scored = []
    for a in deduped:
        relevance = score_relevance(claim_text, a)
        if relevance >= threshold:
            a_with_score = dict(a)
            a_with_score["relevance"] = relevance
            scored.append(a_with_score)

    scored.sort(key=lambda a: a["relevance"], reverse=True)
    return scored[:limit]


# -----------------------------
# Date Formatting Helpers
# -----------------------------
def format_pub_date(iso_str):
    if not iso_str:
        return ""
    try:
        dt = datetime.strptime(iso_str, "%Y-%m-%dT%H:%M:%SZ")
        return dt.strftime("%d %b %Y")
    except ValueError:
        return iso_str


def format_google_pub_date(raw):
    if not raw:
        return ""
    try:
        # Google News RSS uses RFC 822 dates, e.g. "Wed, 13 Aug 2026 05:00:00 GMT"
        dt = datetime.strptime(raw, "%a, %d %b %Y %H:%M:%S %Z")
        return dt.strftime("%d %b %Y")
    except ValueError:
        return raw


def _article_from_newsapi(item):
    return {
        "title": item.get("title") or "Untitled",
        "description": item.get("description") or "",
        "link": item.get("url") or "",
        "image": item.get("urlToImage") or "",
        "source": (item.get("source") or {}).get("name") or "Unknown",
        "pub_date": format_pub_date(item.get("publishedAt", "")),
    }


# =============================================================================
# LIVE SOURCE FETCHING (each backend fails independently and is logged;
# callers get both the articles found AND whether a hard error occurred,
# so "no results" and "search unavailable" are never conflated)
# =============================================================================
def fetch_google_news(query, limit=8):
    if not query:
        return []

    resp = requests.get(
        GOOGLE_NEWS_RSS_SEARCH_URL,
        params={"q": query, "hl": "en-IN", "gl": "IN", "ceid": "IN:en"},
        timeout=6,
    )
    resp.raise_for_status()

    root = ET.fromstring(resp.content)
    articles = []

    for item in root.findall("./channel/item")[:limit]:
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        pub_date_raw = (item.findtext("pubDate") or "").strip()
        source_el = item.find("source")
        source = (
            source_el.text.strip()
            if source_el is not None and source_el.text
            else "Google News"
        )

        suffix = f" - {source}"
        if source and title.endswith(suffix):
            title = title[: -len(suffix)].strip()

        articles.append({
            "title": title or "Untitled",
            "description": "",
            "link": link,
            "image": "",
            "source": source,
            "pub_date": format_google_pub_date(pub_date_raw),
        })

    return articles


def fetch_google_news_headlines(limit=12, topic=None):
    if topic:
        return fetch_google_news(topic, limit=limit)

    resp = requests.get(
        GOOGLE_NEWS_RSS_HEADLINES_URL,
        params={"hl": "en-IN", "gl": "IN", "ceid": "IN:en"},
        timeout=6,
    )
    resp.raise_for_status()

    root = ET.fromstring(resp.content)
    articles = []

    for item in root.findall("./channel/item")[:limit]:
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        pub_date_raw = (item.findtext("pubDate") or "").strip()
        source_el = item.find("source")
        source = (
            source_el.text.strip()
            if source_el is not None and source_el.text
            else "Google News"
        )

        suffix = f" - {source}"
        if source and title.endswith(suffix):
            title = title[: -len(suffix)].strip()

        articles.append({
            "title": title or "Untitled",
            "description": "",
            "link": link,
            "image": "",
            "source": source,
            "pub_date": format_google_pub_date(pub_date_raw),
        })

    return articles


def fetch_google_cse(query, limit=8):
    if not (GOOGLE_CSE_API_KEY and GOOGLE_CSE_ID and query):
        return []

    resp = requests.get(
        GOOGLE_CSE_URL,
        params={
            "key": GOOGLE_CSE_API_KEY,
            "cx": GOOGLE_CSE_ID,
            "q": query,
            "num": min(limit, 10),
        },
        timeout=6,
    )
    data = resp.json()
    if "error" in data:
        raise RuntimeError(data["error"].get("message", "Google Search API error"))

    articles = []
    for item in data.get("items", []):
        pagemap = item.get("pagemap", {}) or {}
        meta_list = pagemap.get("metatags", [{}])
        meta = meta_list[0] if meta_list else {}
        image = ""
        thumbs = pagemap.get("cse_thumbnail") or pagemap.get("cse_image")
        if thumbs:
            image = thumbs[0].get("src", "")
        pub_raw = (
            meta.get("article:published_time")
            or meta.get("og:updated_time")
            or ""
        )
        articles.append({
            "title": item.get("title") or "Untitled",
            "description": item.get("snippet") or "",
            "link": item.get("link") or "",
            "image": image,
            "source": item.get("displayLink") or "Google Search",
            "pub_date": format_pub_date(pub_raw) if pub_raw else "",
        })

    return articles


def fetch_related_news(query, limit=8):
    if not NEWSAPI_KEY:
        raise RuntimeError("NEWSAPI_KEY is not set.")

    params = {
        "q": query,
        "language": "en",
        "sortBy": "relevancy",
        "pageSize": limit,
        "apiKey": NEWSAPI_KEY,
    }

    resp = requests.get(NEWSAPI_EVERYTHING_URL, params=params, timeout=6)
    data = resp.json()

    if data.get("status") != "ok":
        raise RuntimeError(data.get("message", "NewsAPI request failed"))

    return [_article_from_newsapi(a) for a in data.get("articles", [])[:limit]]


def search_live_news(query, limit=8):
    """Search live results for a query across whichever sources are
    available, in order of quality/preference:
    1. Google Custom Search (real Google web results) if configured
    2. NewsAPI (richer news-specific data) if configured
    3. Google News RSS (no key needed) - always available as a fallback

    Returns (articles, had_error). had_error is True only when every
    configured/available backend raised an exception (network down, bad
    key, rate limit, malformed response, etc) — NOT when a backend simply
    returned zero results. This lets callers tell 'live verification could
    not be completed' apart from 'checked, found nothing relevant'."""
    attempts = 0
    errors = 0

    if GOOGLE_CSE_API_KEY and GOOGLE_CSE_ID:
        attempts += 1
        try:
            articles = fetch_google_cse(query, limit=limit)
            if articles:
                return articles, False
        except Exception:
            errors += 1
            logger.warning("Google CSE search failed for query=%r", query, exc_info=True)

    if NEWSAPI_KEY:
        attempts += 1
        try:
            articles = fetch_related_news(query, limit=limit)
            if articles:
                return articles, False
        except Exception:
            errors += 1
            logger.warning("NewsAPI search failed for query=%r", query, exc_info=True)

    attempts += 1
    try:
        articles = fetch_google_news(query, limit=limit)
        return articles, False
    except Exception:
        errors += 1
        logger.warning("Google News RSS search failed for query=%r", query, exc_info=True)

    # Every backend that was tried raised an exception.
    had_error = attempts > 0 and errors == attempts
    return [], had_error


def fetch_latest_headlines(limit=12, category=None):
    if NEWSAPI_KEY:
        try:
            params = {
                "language": "en",
                "pageSize": limit,
                "apiKey": NEWSAPI_KEY,
                "country": "in",
            }
            if category:
                params["category"] = category

            resp = requests.get(NEWSAPI_TOP_HEADLINES_URL, params=params, timeout=6)
            data = resp.json()

            if data.get("status") != "ok":
                raise RuntimeError(data.get("message", "NewsAPI request failed"))

            articles = [_article_from_newsapi(a) for a in data.get("articles", [])]

            if not articles:
                fallback = requests.get(
                    NEWSAPI_EVERYTHING_URL,
                    params={
                        "q": "India",
                        "language": "en",
                        "sortBy": "publishedAt",
                        "pageSize": limit,
                        "apiKey": NEWSAPI_KEY,
                    },
                    timeout=6,
                ).json()
                articles = [_article_from_newsapi(a) for a in fallback.get("articles", [])]

            if articles:
                return articles
        except Exception:
            logger.warning("NewsAPI top-headlines failed, falling back to Google News RSS.",
                            exc_info=True)

    return fetch_google_news_headlines(limit=limit, topic=category)


# =============================================================================
# ML CLASSIFICATION (separate from, and never mixed with, live verification)
# =============================================================================
def classify_text(text):
    """Runs the TF-IDF + Logistic Regression classifier. This is a
    language-pattern classifier, not a fact-checker: it reflects how
    similar the writing style/content is to the labeled training data. It
    never claims to have checked whether the claim is factually true —
    that's what verify_with_sources() is for."""
    vector = vectorizer.transform([text])
    proba = model.predict_proba(vector)[0]
    pred = int(model.predict(vector)[0])

    confidence = float(max(proba))
    raw_label = "Fake" if pred == 1 else "Real"

    if confidence < ML_CONFIDENCE_THRESHOLD:
        label = "Uncertain"
    else:
        label = raw_label

    return {
        "label": label,
        "raw_label": raw_label,
        "confidence": round(confidence * 100, 2),
        "matched_keywords": find_keywords(text),
    }


# =============================================================================
# EVIDENCE-BASED VERIFICATION (independent pipeline; a search result
# existing is never treated as proof the claim is true)
# =============================================================================
def verify_with_sources(text):
    query = build_search_query(text)
    candidates, had_error = search_live_news(query, limit=10)

    if had_error and not candidates:
        return {
            "status": "Unavailable",
            "sources": [],
            "search_query": query,
            "note": "Live verification could not be completed right now "
                    "(the news search backend is unreachable). This is not "
                    "a verdict either way — try again shortly.",
        }

    relevant = rank_relevant_articles(
        text, candidates, threshold=VERIFICATION_RELEVANCE_THRESHOLD, limit=6
    )

    if not relevant:
        return {
            "status": "Insufficient Evidence",
            "sources": [],
            "search_query": query,
            "note": "No sufficiently relevant live sources were found for "
                    "this claim. That does not confirm or deny it — it may "
                    "be old, very recent, local, or simply not indexed by "
                    "the sources this app can search.",
        }

    contradicted = any(
        any(marker in ((a.get("title", "") + " " + a.get("description", "")).lower())
            for marker in CONTRADICTION_MARKERS)
        for a in relevant
    )

    if contradicted:
        status = "Contradicted"
        note = ("At least one relevant source appears to dispute or debunk "
                "this claim. Review the sources below before trusting them "
                "at face value.")
    elif len(relevant) >= MIN_SOURCES_FOR_VERIFIED:
        status = "Verified / Supported"
        note = ("Multiple independent, relevant sources report on this. "
                "This means the claim is corroborated by live coverage — "
                "not that TruthLens has independently confirmed every fact.")
    else:
        status = "Insufficient Evidence"
        note = ("Only one relevant source was found — that's not enough "
                "independent corroboration to call this Verified. Check the "
                "source below yourself.")

    return {
        "status": status,
        "sources": relevant,
        "search_query": query,
        "note": note,
    }


def get_related_article(news_text):
    """Best-effort single related article for the compact card shown right
    after a prediction. Returns None (not a fabricated article) when
    nothing sufficiently relevant is found."""
    query = build_search_query(news_text)
    candidates, _ = search_live_news(query, limit=10)
    relevant = rank_relevant_articles(
        news_text, candidates, threshold=RELATED_NEWS_RELEVANCE_THRESHOLD, limit=1
    )
    return relevant[0] if relevant else None


# -----------------------------
# Home
# -----------------------------
@app.route("/")
def home():
    return render_template("index.html")


# -----------------------------
# About
# -----------------------------
@app.route("/about")
def about():
    return render_template("about.html")


# -----------------------------
# Tips
# -----------------------------
@app.route("/tips")
def tips():
    return render_template("tips.html")


# -----------------------------
# Latest News
# -----------------------------
@app.route("/latest-news")
def latest_news():
    articles = []
    error = None
    try:
        articles = fetch_latest_headlines()
        if len(articles) == 0:
            error = "No headlines available right now."
    except Exception:
        logger.exception("Failed to load latest headlines.")
        error = "Couldn't load live headlines right now. Please try again in a moment."

    return render_template("latest_news.html", articles=articles, error=error)


# -----------------------------
# Prediction
# -----------------------------
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=False, silent=True) or {}
    except Exception:
        return jsonify({"error": "Malformed request body — expected JSON."}), 400

    news_text = (data.get("news_text") or "").strip()

    if news_text == "":
        return jsonify({"error": "Please enter some news text before checking."}), 400

    word_count = len(news_text.split())
    if word_count < MIN_WORDS_FOR_CLASSIFICATION:
        return jsonify({
            "error": f"That's too short to analyze reliably — please enter at "
                     f"least {MIN_WORDS_FOR_CLASSIFICATION} words."
        }), 400

    # --- ML classification: language-pattern classifier only ---
    try:
        classification = classify_text(news_text)
    except Exception:
        logger.exception("Model prediction failed.")
        return jsonify({"error": "The classifier failed to analyze this text. Please try again."}), 500

    # --- Independent evidence-based verification ---
    try:
        verification = verify_with_sources(news_text)
    except Exception:
        logger.exception("Live verification failed unexpectedly.")
        verification = {
            "status": "Unavailable",
            "sources": [],
            "search_query": build_search_query(news_text),
            "note": "Live verification hit an unexpected error and could not run.",
        }

    # Overall stored/history label: driven by the ML classifier (with the
    # Uncertain->Unverified fallback), never by "a search result exists".
    overall_result = "Unverified" if classification["label"] == "Uncertain" else classification["label"]

    try:
        conn = get_db()
        conn.execute(
            """
            INSERT INTO results
                (news_text, result, confidence, checked_on, ml_result, ml_confidence, verification_status)
            VALUES (?,?,?,?,?,?,?)
            """,
            (
                news_text,
                overall_result,
                classification["confidence"],
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                classification["raw_label"],
                classification["confidence"],
                verification["status"],
            ),
        )
        conn.commit()
        conn.close()
    except Exception:
        logger.exception("Failed to save result to database.")
        # Don't fail the whole request just because history couldn't be
        # saved — the person still gets their answer.

    related_article = verification["sources"][0] if verification["sources"] else None

    return jsonify({
        "result": overall_result,
        "confidence": classification["confidence"],
        "matched_keywords": classification["matched_keywords"],
        "search_query": verification["search_query"],
        "related_article": related_article,
        "source": "ml_model",

        "classification": classification,
        "verification": verification,
    })


# -----------------------------
# History
# -----------------------------
@app.route("/history")
def history():
    try:
        conn = get_db()
        rows = conn.execute(
            """
            SELECT id, news_text, result, confidence, checked_on,
                   ml_result, ml_confidence, verification_status
            FROM results
            ORDER BY id DESC
            LIMIT 10
            """
        ).fetchall()
        conn.close()
        return jsonify([dict(r) for r in rows])
    except Exception:
        logger.exception("Failed to load history.")
        return jsonify({"error": "Could not load history right now."}), 500


# -----------------------------
# Delete History
# -----------------------------
@app.route("/history/<int:result_id>", methods=["DELETE"])
def delete_history(result_id):
    try:
        conn = get_db()
        conn.execute("DELETE FROM results WHERE id=?", (result_id,))
        conn.commit()
        conn.close()
        return jsonify({"success": True})
    except Exception:
        logger.exception("Failed to delete history item %s.", result_id)
        return jsonify({"success": False, "error": "Could not delete this entry."}), 500


# -----------------------------
# Clear History
# -----------------------------
@app.route("/history/clear", methods=["POST"])
def clear_history():
    try:
        conn = get_db()
        conn.execute("DELETE FROM results")
        conn.commit()
        conn.close()
        return jsonify({"success": True})
    except Exception:
        logger.exception("Failed to clear history.")
        return jsonify({"success": False, "error": "Could not clear history."}), 500


# -----------------------------
# Statistics
# -----------------------------
@app.route("/stats")
def stats():
    try:
        conn = get_db()
        total = conn.execute("SELECT COUNT(*) FROM results").fetchone()[0]
        fake = conn.execute("SELECT COUNT(*) FROM results WHERE result='Fake'").fetchone()[0]
        unverified = conn.execute("SELECT COUNT(*) FROM results WHERE result='Unverified'").fetchone()[0]
        real = total - fake - unverified
        conn.close()

        return jsonify({
            "total": total,
            "real": real,
            "fake": fake,
            "unverified": unverified,
        })
    except Exception:
        logger.exception("Failed to load stats.")
        return jsonify({"error": "Could not load statistics right now."}), 500


# -----------------------------
# Related News (search results page)
# -----------------------------
@app.route("/related-news")
def related_news():
    query = request.args.get("q", "").strip()

    articles = []
    error = None

    if not query:
        error = "No search query provided."
    else:
        try:
            candidates, had_error = search_live_news(query, limit=15)
            if had_error and not candidates:
                error = ("Live search could not be completed right now — the "
                          "news search backend is unreachable. Please try again shortly.")
            else:
                articles = rank_relevant_articles(
                    query, candidates, threshold=RELATED_NEWS_RELEVANCE_THRESHOLD, limit=10
                )
                if not articles:
                    error = "No sufficiently related news articles were found."
        except Exception:
            logger.exception("Related-news search failed for query=%r", query)
            error = "Something went wrong while searching for related news. Please try again."

    return render_template("related_news.html", query=query, articles=articles, error=error)


# -----------------------------
# Run
# -----------------------------
if __name__ == "__main__":
    debug_mode = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(debug=debug_mode)
