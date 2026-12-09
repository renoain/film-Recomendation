import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# Variabel placeholder untuk dataset dan embedding
_df = None
_embeddings = None

def initialize_tools(df_dataframe, embeddings_matrix):
    """Menginisialisasi data internal untuk fungsi tools agar tidak terjadi pemanggilan ulang."""
    global _df, _embeddings
    _df = df_dataframe
    _embeddings = embeddings_matrix

def search_movie_by_title(title: str, limit: int = 5) -> list:
    """
    Mencari film berdasarkan kecocokan string pada judul film.

    Args:
        title: Substring judul film yang dicari.
        limit: Jumlah maksimal film hasil pencarian.
    Returns:
        List dari dictionary data film terpopuler yang cocok.
    """
    if _df is None:
        return []
    q = _df[_df['title'].str.lower().str.contains(title.lower(), na=False)]
    q = q.sort_values('popularity', ascending=False).head(limit)
    return q[['id', 'title', 'release_year', 'vote_average', 'popularity', 'overview']].to_dict('records')

def recommend_similar_movies(title: str, top_k: int = 5) -> list:
    """
    Merekomendasikan film-film yang mirip berdasarkan representasi embedding konten plot.

    Args:
        title: Judul film referensi.
        top_k: Jumlah rekomendasi film mirip yang ingin diambil.
    Returns:
        List berisi rekomendasi film terdekat beserta kemiripannya.
    """
    if _df is None or _embeddings is None:
        return []
    match = _df[_df['title'].str.lower() == title.lower()]
    if match.empty:
        return []
    idx = match.index[0]
    query_vec = _embeddings[idx].reshape(1, -1)
    sims = cosine_similarity(query_vec, _embeddings)[0]
    top_idx = sims.argsort()[-top_k-1:][::-1]
    top_idx = [i for i in top_idx if i != idx][:top_k]
    return _df.iloc[top_idx][['id', 'title', 'release_year', 'vote_average']].to_dict('records')

def compare_movies_budget(title1: str, title2: str) -> dict:
    """
    Membandingkan aspek finansial (budget, revenue, dan ROI) dari dua film.

    Args:
        title1: Judul film pertama.
        title2: Judul film kedua.
    Returns:
        Kamus perbandingan finansial, selisih anggaran, dan selisih pendapatan.
    """
    if _df is None:
        return {'error': 'Data belum diinisialisasi'}
    m1 = _df[_df['title'].str.lower() == title1.lower()]
    m2 = _df[_df['title'].str.lower() == title2.lower()]
    if m1.empty or m2.empty:
        return {'error': 'Salah satu atau kedua film tidak ditemukan'}
    r1 = m1.iloc[0]
    r2 = m2.iloc[0]
    return {
        'film_1': {'title': r1['title'], 'budget': float(r1['budget']), 'revenue': float(r1['revenue']), 'roi': float(r1['revenue'] / r1['budget']) if r1['budget'] > 0 else None},
        'film_2': {'title': r2['title'], 'budget': float(r2['budget']), 'revenue': float(r2['revenue']), 'roi': float(r2['revenue'] / r2['budget']) if r2['budget'] > 0 else None},
        'selisih_budget': float(r1['budget'] - r2['budget']),
        'selisih_revenue': float(r1['revenue'] - r2['revenue'])
    }

def filter_by_genre_and_year(genre: str, year_start: int, year_end: int, limit: int = 10) -> list:
    """
    Menyaring film berdasarkan pencarian genre tertentu pada rentang tahun rilis tertentu.

    Args:
        genre: Nama genre film (misal: Action, Drama).
        year_start: Batas awal tahun rilis.
        year_end: Batas akhir tahun rilis.
        limit: Batas hasil penyaringan.
    Returns:
        List dari dictionary data film yang tersaring berdasarkan kriteria.
    """
    if _df is None:
        return []
    q = _df[_df['genres_list'].apply(lambda x: genre.lower() in [g.lower() for g in x] if isinstance(x, list) else (genre.lower() in str(x).lower()))]
    q = q[(q['release_year'] >= year_start) & (q['release_year'] <= year_end)]
    q = q.sort_values('vote_average', ascending=False).head(limit)
    return q[['id', 'title', 'release_year', 'vote_average', 'genres_list']].to_dict('records')

def answer_about_plot(title: str) -> dict:
    """
    Mengambil sinopsis overview dan tagline sebuah film berdasarkan judulnya.

    Args:
        title: Judul film yang ditanyakan.
    Returns:
        Kamus informasi plot overview dan tagline film.
    """
    if _df is None:
        return {'error': 'Data belum diinisialisasi'}
    match = _df[_df['title'].str.lower() == title.lower()]
    if match.empty:
        return {'error': 'Film tidak ditemukan'}
    r = match.iloc[0]
    return {'title': r['title'], 'overview': r['overview'], 'tagline': r['tagline']}
