from __future__ import annotations

import ast
import json
import re
import sys
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
MODEL_DIR = BASE_DIR / "model"
RAG_DIR = BASE_DIR / "rag_kb"
OUTPUT_DIR = BASE_DIR / "output"

MOVIES_CSV = DATASET_DIR / "data_movies_clean.csv"
EMBEDDING_FILES = {
    "MiniLM-L6-v2": MODEL_DIR / "embeddings_st1.npy",
    "MiniLM alternatif": MODEL_DIR / "embeddings_st2.npy",
}
EMBEDDING_DIR = MODEL_DIR / "embedding_model"
TRAINING_LOG = OUTPUT_DIR / "tabel" / "log_model_training.json"
EDA_IMAGE_DIR = OUTPUT_DIR / "gambar"
EDA_TABLE_DIR = OUTPUT_DIR / "tabel"
TRAINING_MODELS = ["gradient_boosting", "random_forest", "xgboost", "linear_regression"]
FEATURE_COLUMNS = [
    "budget",
    "runtime",
    "popularity",
    "vote_average",
    "vote_count",
    "main_genre",
    "decade",
]

_GENRE_FALLBACK = re.compile(r"[A-Za-z][A-Za-z ]+")

TMDB_GENRES = {
    "Action",
    "Adventure",
    "Animation",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Family",
    "Fantasy",
    "Foreign",
    "History",
    "Horror",
    "Music",
    "Mystery",
    "Romance",
    "Science Fiction",
    "TV Movie",
    "Thriller",
    "War",
    "Western",
}

QUERY_GLOSSARY = {
    "perjalanan waktu": "time travel",
    "luar angkasa": "space",
    "angkasa": "space",
    "masa depan": "future",
    "masa lalu": "past",
    "mainan": "toys",
    "cinta": "love",
    "percintaan": "romance",
    "pembunuhan": "murder",
    "pembunuh": "killer",
    "keluarga": "family",
    "sekolah": "school",
    "hantu": "ghost",
    "petualangan": "adventure",
    "persahabatan": "friendship",
    "pembalasan": "revenge",
    "pencuri": "thief",
    "detektif": "detective",
    "kerajaan": "kingdom",
    "perang": "war",
    "peperangan": "war",
    "kiamat": "apocalypse",
    "dunia": "world",
    "rahasia": "secret",
    "penjara": "prison",
    "pahlawan": "hero",
    "superhero": "superhero",
    "vampir": "vampire",
    "zombie": "zombie",
    "monster": "monster",
    "robot": "robot",
    "alien": "alien",
    "penyelamatan": "rescue",
    "balapan": "racing",
    "musik": "music",
    "olahraga": "sport",
    "bisnis": "business",
    "politik": "politics",
}


def normalize_query(query: str) -> str:
    normalized = query.lower()
    for indonesian, english in QUERY_GLOSSARY.items():
        normalized = normalized.replace(indonesian, english)
    normalized = re.sub(
        r"\b(film|movie|dengan|tema|yang|bertema|mengenai|tentang|sebuah|ini|itu)\b",
        " ",
        normalized,
    )
    return re.sub(r"\s+", " ", normalized).strip()


def _patch_sklearn_compat() -> None:
    try:
        import sklearn._loss._loss as loss_module
        sys.modules.setdefault("_loss", loss_module)
    except ImportError:
        pass
    try:
        import sklearn.compose._column_transformer as column_transformer
    except Exception:
        return
    if not hasattr(column_transformer, "_RemainderColsList"):

        class _RemainderColsList(list):
            pass

        column_transformer._RemainderColsList = _RemainderColsList


def _parse_genres(value: Any) -> list[str]:
    if isinstance(value, list):
        return [
            str(item.get("name")) if isinstance(item, dict) else str(item)
            for item in value
            if (item.get("name") if isinstance(item, dict) else item)
        ]
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    text = str(value).strip()
    if not text:
        return []
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, (list, tuple, set)):
            return [
                str(item.get("name")) if isinstance(item, dict) else str(item).strip()
                for item in parsed
                if (item.get("name") if isinstance(item, dict) else str(item).strip())
            ]
        if isinstance(parsed, str):
            return [parsed.strip()]
    except (ValueError, SyntaxError):
        pass
    cleaned = text.strip("[]")
    return [part.strip().strip("'\"") for part in cleaned.split(",") if part.strip().strip("'\"")]


def load_movies() -> pd.DataFrame:
    df = pd.read_csv(MOVIES_CSV, low_memory=False)
    df["title"] = df["title"].fillna("").astype(str).str.strip()
    df.loc[df["title"] == "", "title"] = "Tanpa Judul"
    df["title_lower"] = df["title"].str.lower()
    df["release_year"] = pd.to_numeric(df["release_year"], errors="coerce")
    df["budget"] = pd.to_numeric(df["budget"], errors="coerce").fillna(0.0)
    df["revenue"] = pd.to_numeric(df["revenue"], errors="coerce").fillna(0.0)
    df["runtime"] = pd.to_numeric(df["runtime"], errors="coerce")
    df["popularity"] = pd.to_numeric(df["popularity"], errors="coerce").fillna(0.0)
    df["vote_average"] = pd.to_numeric(df["vote_average"], errors="coerce").fillna(0.0)
    df["vote_count"] = pd.to_numeric(df["vote_count"], errors="coerce").fillna(0.0)
    df["genres_list"] = (
        df["genres_list"].apply(_parse_genres)
        if "genres_list" in df
        else df["genres"].apply(_parse_genres)
        if "genres" in df
        else [[] for _ in range(len(df))]
    )
    df["genres_list"] = df["genres_list"].apply(
        lambda items: [genre for genre in items if genre in TMDB_GENRES]
    )
    df["tagline"] = df.get("tagline", pd.Series(index=df.index, dtype=object)).fillna("").astype(str)
    df["overview"] = df["overview"].fillna("").astype(str)
    df["content"] = df.get("content", df["overview"]).fillna("").astype(str)
    df["decade"] = (df["release_year"] // 10 * 10).astype("Float64")
    return df


def load_embeddings(name: str = "MiniLM-L6-v2") -> np.ndarray | None:
    path = EMBEDDING_FILES.get(name)
    if path is None or not path.exists():
        return None
    matrix = np.load(path).astype(np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def load_embedding_model(name: str = "MiniLM-L6-v2"):
    try:
        from sentence_transformers import SentenceTransformer
    except Exception:
        return None
    candidates = [str(EMBEDDING_DIR)]
    if name == "MiniLM alternatif":
        candidates.append("paraphrase-multilingual-MiniLM-L12-v2")
    for candidate in candidates:
        try:
            return SentenceTransformer(candidate, device="cpu")
        except Exception:
            continue
    return None


def encode_query(model, text: str) -> np.ndarray | None:
    if model is None:
        return None
    try:
        vector = model.encode([text], normalize_embeddings=True, show_progress_bar=False)[0]
        vector = np.asarray(vector, dtype=np.float32)
        norm = np.linalg.norm(vector)
        return vector / norm if norm else vector
    except Exception:
        return None


class TfidfRetriever:
    def __init__(self, texts: list[str]):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            max_features=40000,
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True,
        )
        self.matrix = self.vectorizer.fit_transform(texts)

    def search(self, query: str, top_k: int) -> tuple[np.ndarray, np.ndarray]:
        from sklearn.metrics.pairwise import linear_kernel

        query_vector = self.vectorizer.transform([query])
        scores = linear_kernel(query_vector, self.matrix).ravel()
        top_idx = np.argsort(-scores)[:top_k]
        return top_idx, scores[top_idx]


_TFIDF_CACHE: dict[str, TfidfRetriever] = {}


def _get_tfidf(df: pd.DataFrame) -> TfidfRetriever:
    key = f"{len(df)}:{int(df['vote_count'].sum()) if 'vote_count' in df else 0}"
    if key not in _TFIDF_CACHE:
        _TFIDF_CACHE[key] = TfidfRetriever(df["content"].fillna("").tolist())
    return _TFIDF_CACHE[key]


def relevance_search(
    query: str,
    df: pd.DataFrame,
    embeddings: np.ndarray | None,
    embed_model=None,
    top_k: int = 5,
) -> pd.DataFrame:
    query = (query or "").strip()
    if not query:
        return df.head(0).assign(score=[])

    search_query = normalize_query(query)
    if embeddings is not None and len(embeddings) == len(df) and embed_model is not None:
        vector = encode_query(embed_model, search_query)
        if vector is not None:
            scores = embeddings @ vector
            top_idx = np.argsort(-scores)[:top_k]
            result = df.iloc[top_idx].copy()
            result["score"] = scores[top_idx]
            return result

    retriever = _get_tfidf(df)
    top_idx, scores = retriever.search(search_query, top_k)
    result = df.iloc[top_idx].copy()
    result["score"] = scores
    return result


def find_movie(title: str, df: pd.DataFrame) -> pd.Series | None:
    if not title:
        return None
    exact = df[df["title_lower"] == title.strip().lower()]
    if not exact.empty:
        return exact.sort_values("popularity", ascending=False).iloc[0]
    partial = df[df["title_lower"].str.contains(re.escape(title.strip().lower()), na=False)]
    if not partial.empty:
        return partial.sort_values("popularity", ascending=False).iloc[0]
    return None


def similar_movies(
    title: str,
    df: pd.DataFrame,
    embeddings: np.ndarray | None,
    embed_model=None,
    top_k: int = 5,
) -> pd.DataFrame:
    if embeddings is not None and len(embeddings) == len(df):
        match = df[df["title_lower"] == title.strip().lower()]
        if not match.empty:
            row_index = int(match.sort_values("popularity", ascending=False).index[0])
            scores = embeddings @ embeddings[row_index]
            order = np.argsort(-scores)
            order = [idx for idx in order if idx != row_index][:top_k]
            result = df.iloc[order].copy()
            result["score"] = scores[order]
            return result

    movie = find_movie(title, df)
    query = f"{title} {movie['content'] if movie is not None else ''}".strip()
    return relevance_search(query, df, embeddings, embed_model, top_k)


def select_titles(df: pd.DataFrame, limit: int = 400) -> list[str]:
    return (
        df.sort_values(["popularity", "vote_count"], ascending=False)["title"]
        .drop_duplicates()
        .head(limit)
        .tolist()
    )


def genre_options(df: pd.DataFrame) -> list[str]:
    genres: set[str] = set()
    for items in df["genres_list"]:
        genres.update(items)
    return sorted(genre for genre in genres if genre)


@lru_cache(maxsize=8)
def load_model(name: str):
    import joblib

    _patch_sklearn_compat()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return joblib.load(MODEL_DIR / f"{name}.pkl")


def load_training_log() -> list[dict]:
    if not TRAINING_LOG.exists():
        return []
    with open(TRAINING_LOG, encoding="utf-8") as handle:
        payload = json.load(handle)
    return payload.get("models", [])


def best_model_name() -> str:
    models = load_training_log()
    if not models:
        return "random_forest"
    return max(models, key=lambda item: item.get("r2", 0))["model"]


def predict_revenue(payload: dict, model_name: str) -> float:
    year = float(payload.get("release_year", 2010) or 2010)
    decade = min(max(int(year // 10 * 10), 1910), 2010)
    row = {
        "budget": float(payload.get("budget", 0) or 0),
        "runtime": float(payload.get("runtime", 0) or 0),
        "popularity": float(payload.get("popularity", 0) or 0),
        "vote_average": float(payload.get("vote_average", 0) or 0),
        "vote_count": float(payload.get("vote_count", 0) or 0),
        "main_genre": str(payload.get("main_genre", "Unknown") or "Unknown"),
        "decade": f"{decade}.0",
    }
    frame = pd.DataFrame([row], columns=FEATURE_COLUMNS)
    model = load_model(model_name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        prediction = float(model.predict(frame)[0])
    return max(prediction, 0.0)


def format_currency(value: float | None) -> str:
    if value is None or not np.isfinite(value):
        return "—"
    value = float(value)
    if value >= 1_000_000_000:
        return f"${value / 1_000_000_000:,.2f}B"
    if value >= 1_000_000:
        return f"${value / 1_000_000:,.1f}M"
    if value >= 1_000:
        return f"${value / 1_000:,.1f}K"
    return f"${value:,.0f}"


def to_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if value is pd.NA:
        return None
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value
