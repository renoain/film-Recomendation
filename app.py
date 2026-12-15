from __future__ import annotations

import html
import json
import os
import re

import numpy as np
import pandas as pd
import streamlit as st

import agent as agent_module
import utils

st.set_page_config(
    page_title="Movie RAG Agent",
    layout="wide",
    initial_sidebar_state="expanded",
)

if "theme_dark" not in st.session_state:
    st.session_state.theme_dark = False
if "language" not in st.session_state:
    st.session_state.language = "Indonesia"

DARK_MODE = bool(st.session_state.theme_dark)
LANG = "en" if st.session_state.language == "English" else "id"

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
    --bg: #FFFFFF;
    --bg-subtle: #F7F8FA;
    --bg-muted: #F1F3F5;
    --border: #E6E8EB;
    --border-strong: #D8DBDF;
    --text: #16181D;
    --text-muted: #6B7280;
    --accent: #5E6AD2;
    --accent-hover: #4E5AC2;
    --accent-soft: #EEF0FB;
    --shadow-sm: 0 1px 2px rgba(16, 24, 40, 0.05);
    --radius: 8px;
}

[data-theme="dark"] {
    --bg: #1A1A1A;
    --bg-subtle: #2A2A2A;
    --bg-muted: #3A3A3A;
    --border: #5A5A5A;
    --border-strong: #7A7A7A;
    --text: #F5F5F5;
    --text-muted: #A0A0A0;
}

html, body,
[data-testid="stAppViewContainer"],
[data-testid="stSidebar"],
.stMarkdown, p, h1, h2, h3, h4, h5, h6, label, button, input, textarea, select,
[data-testid="stMetricValue"], [data-testid="stMetricLabel"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}

.stApp p, .stApp li, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6,
.stApp label, .stApp button, .stApp input, .stApp textarea, .stApp select,
.stApp [data-testid="stMetricValue"], .stApp [data-testid="stMetricLabel"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}

html, body { background: var(--bg); }
.stApp { background: var(--bg); color: var(--text); }
[data-testid="stHeader"] { background: var(--bg); }
.block-container { padding-top: 3rem; padding-bottom: 4rem; max-width: 1120px; }

h1, h2, h3, h4, h5, h6 { color: var(--text); letter-spacing: -0.02em; }
h1 { font-weight: 600; font-size: 2rem; }
h2 { font-weight: 600; font-size: 1.5rem; }
h3 { font-weight: 600; font-size: 1.2rem; }
p, li, .stMarkdown { color: var(--text); }
small, .stCaption, [data-testid="stCaptionContainer"] { color: var(--text-muted); }
a { color: var(--accent); text-decoration: none; }
a:hover { text-decoration: underline; }

[data-testid="stSidebar"] { background: var(--bg); border-right: 1px solid var(--border); }
[data-testid="stSidebar"] > div,
[data-testid="stSidebarContent"] { background: transparent; }
[data-testid="stSidebar"] hr { border-color: var(--border); }
[data-testid="stSidebar"] [role="radiogroup"] label {
    border-radius: var(--radius);
    padding: 4px 8px;
    transition: background-color .15s ease;
}
[data-testid="stSidebar"] [role="radiogroup"] label:hover { background: var(--bg-subtle); }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) { background: var(--bg-muted); }
[data-testid="stSidebar"] [role="radiogroup"] label p { font-weight: 500; }

.stButton > button,
.stDownloadButton > button,
.stFormSubmitButton > button {
    border-radius: var(--radius);
    border: 1px solid var(--border);
    background: var(--bg);
    color: var(--text);
    font-weight: 500;
    font-size: 0.875rem;
    padding: 0.45rem 0.9rem;
    box-shadow: none;
    transition: background-color .15s ease, border-color .15s ease;
}
.stButton > button:hover,
.stDownloadButton > button:hover {
    background: var(--bg-subtle);
    border-color: var(--border-strong);
    color: var(--text);
}
.stButton > button[kind="primary"],
.stFormSubmitButton > button[kind="primary"],
[data-testid="stBaseButton-primary"] {
    background: var(--accent);
    border-color: var(--accent);
    color: #FFFFFF;
}
.stButton > button[kind="primary"]:hover,
.stFormSubmitButton > button[kind="primary"]:hover {
    background: var(--accent-hover);
    border-color: var(--accent-hover);
    color: #FFFFFF;
}

[data-baseweb="input"],
[data-baseweb="textarea"],
[data-baseweb="select"] > div {
    background: var(--bg) !important;
    border-color: var(--border) !important;
    border-radius: var(--radius) !important;
    box-shadow: none !important;
}
[data-baseweb="input"]:focus-within,
[data-baseweb="textarea"]:focus-within,
[data-baseweb="select"] > div:focus-within {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px rgba(94, 106, 210, 0.12) !important;
}

[data-testid="stChatMessage"] {
    background: var(--bg-subtle);
    border: none;
    border-radius: 10px;
    padding: 14px 16px;
    box-shadow: var(--shadow-sm);
}
[data-testid="stChatMessage"] p { color: var(--text); }
[data-testid^="stChatMessageAvatar"] {
    background: var(--bg-muted) !important;
    color: var(--text-muted) !important;
    border: 1px solid var(--border);
}
[data-testid="stChatInput"] {
    background: transparent !important;
    border: none !important;
    border-radius: 0 !important;
    box-shadow: none !important;
    padding: 0 !important;
}
[data-testid="stBottom"],
[data-testid="stBottom"] > div,
[data-testid="stBottomBlockContainer"] {
    background: var(--bg) !important;
}
[data-testid="stChatInput"] > div {
    background: var(--bg-subtle) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    box-shadow: var(--shadow-sm) !important;
    padding: 10px 12px !important;
    transition: border-color .15s ease;
}
[data-testid="stChatInput"] > div:focus-within {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px rgba(94, 106, 210, 0.12) !important;
}
[data-testid="stChatInput"] div:has(> [data-testid="stChatInputTextArea"]) {
    background: var(--bg-subtle) !important;
    border: none !important;
    border-radius: 8px !important;
    box-shadow: none !important;
}
[data-testid="stChatInputTextArea"] {
    background: transparent !important;
    color: var(--text) !important;
    caret-color: var(--text) !important;
}
[data-testid="stChatInputTextArea"]::placeholder {
    color: var(--text-muted) !important;
    opacity: 1;
}
[data-testid="stPopoverButton"] {
    background: var(--bg) !important;
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
}
[data-testid="stPopoverButton"]:hover {
    background: var(--bg-subtle) !important;
    border-color: var(--border-strong) !important;
}
[data-testid="stPopoverButton"] svg {
    color: var(--text-muted) !important;
}

.st-key-chat_header {
    position: sticky;
    top: 3.75rem;
    z-index: 999;
    background: var(--bg);
    padding-top: .35rem;
    padding-bottom: .6rem;
    border-bottom: 1px solid var(--border);
}

.st-key-chat_composer {
    position: fixed;
    bottom: 0;
    left: 0;
    right: 0;
    z-index: 999;
    background: var(--bg);
    padding: .6rem 0 .9rem;
    border-top: 1px solid var(--border);
    width: 100%;
    max-width: 100%;
    box-sizing: border-box;
}
.st-key-chat_composer [data-testid="stHorizontalBlock"] {
    width: 100%;
    align-items: end;
    gap: .5rem;
    flex-wrap: wrap;
}
.st-key-chat_composer .stButton > button {
    min-height: 2.6rem;
    flex: 0 0 auto;
}
.st-key-chat_composer > div {
    height: 4rem;
    min-height: 4rem;
    width: 100%;
    box-sizing: border-box;
}

.movie-card {
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px 18px;
    margin-bottom: 12px;
    box-shadow: var(--shadow-sm);
    transition: border-color .15s ease;
}
.movie-card:hover { border-color: var(--border-strong); }
.movie-head { display: flex; justify-content: space-between; gap: 12px; align-items: baseline; }
.movie-title { font-weight: 600; font-size: 1rem; color: var(--text); }
.movie-year { color: var(--text-muted); font-size: .85rem; font-variant-numeric: tabular-nums; white-space: nowrap; }
.movie-meta { color: var(--text-muted); font-size: .82rem; margin: .35rem 0 .55rem 0; }
.movie-overview { color: var(--text-muted); font-size: .9rem; line-height: 1.55; margin: 0; }
.score-pill {
    display: inline-block; margin-top: .6rem; padding: .15rem .5rem;
    border-radius: 6px; background: var(--bg-muted); color: var(--text-muted);
    font-size: .75rem; font-weight: 500;
}

.section-title {
    font-size: 1.1rem; font-weight: 600; letter-spacing: -0.01em;
    color: var(--text); margin: 0; line-height: 1.4;
}

.hero { padding: .4rem 0 1.6rem 0; }
.hero h1 { font-size: 2.1rem; font-weight: 600; margin: 0 0 .6rem 0; color: var(--text); }
.hero p { color: var(--text-muted); max-width: 720px; font-size: .95rem; line-height: 1.6; margin: 0; }

[data-testid="stMetric"] {
    background: var(--bg-subtle);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 16px;
}
[data-testid="stMetricLabel"] p { color: var(--text-muted); font-size: .78rem; font-weight: 500; }
[data-testid="stMetricValue"] { color: var(--text); font-size: 1.4rem; font-weight: 600; }

.screen-map {
    display: flex; gap: 10px; margin: .4rem 0 1rem 0; padding: 10px;
    border-radius: 10px; background: var(--bg-subtle); border: 1px solid var(--border);
}
.map-main { flex: 1; display: flex; flex-direction: column; gap: 8px; }
.map-box {
    border: 1px dashed var(--border-strong); border-radius: 6px;
    padding: 10px 12px; color: var(--text-muted);
    transition: border-color .15s ease, background-color .15s ease;
}
.map-box span { display: block; font-weight: 500; font-size: .82rem; color: var(--text); }
.map-box small { display: block; font-size: .7rem; margin-top: 2px; }
.map-sidebar { flex: 0 0 27%; }
.map-box.active { border-color: var(--accent); background: var(--accent-soft); color: var(--accent); }
.map-box.active span { color: var(--accent); }
.tour-banner {
    display: flex; gap: 14px; align-items: flex-start;
    margin: .4rem 0 .7rem 0; padding: 14px 16px; border-radius: 10px;
    background: var(--bg-subtle); border: 1px solid var(--border);
}
.tour-badge {
    flex: 0 0 auto; padding: .2rem .55rem; border-radius: 6px;
    background: var(--text); color: #FFFFFF; font-size: .72rem; font-weight: 600;
}
.tour-title { font-weight: 600; color: var(--text); margin-bottom: 3px; }
.tour-text { color: var(--text-muted); font-size: .85rem; line-height: 1.5; }

[data-testid="stExpander"] {
    border: 1px solid var(--border);
    border-radius: var(--radius);
    background: var(--bg);
}
[data-testid="stExpander"] summary { font-weight: 500; }
[data-testid="stAlert"] { border-radius: var(--radius); border: 1px solid var(--border); }
div[role="dialog"] {
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 12px;
    box-shadow: 0 12px 32px rgba(16, 24, 40, .12);
}

hr { border-color: var(--border); }
code, pre, [data-testid="stCode"],
.stApp code, .stApp pre, .stApp [data-testid="stCode"] {
    font-family: ui-monospace, SFMono-Regular, 'SF Mono', Menlo, Consolas, monospace;
    font-size: .85em;
}
[data-testid="stDataFrame"] { border: 1px solid var(--border); border-radius: var(--radius); }
:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }

@media (max-width: 700px) {
    .screen-map { flex-direction: column; }
    .map-sidebar { flex: 1; }
    .tour-banner { flex-direction: column; }
    .block-container { padding-top: 1.5rem; }
}
@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        animation: none !important;
        transition: none !important;
    }
}
</style>
""",
    unsafe_allow_html=True,
)

# CSS untuk memperbaiki layout chat, mode gelap, dan komponen UI
st.markdown("""
<style>
/* Pastikan input chat menempel di bawah */
[data-testid="stChatInput"] {
    position: sticky;
    bottom: 0;
    z-index: 100;
    background-color: var(--background-color);
    padding-top: 10px;
    padding-bottom: 10px;
}

/* Warna sidebar mengikuti tema */
[data-testid="stSidebar"] {
    background-color: var(--secondary-background-color);
}

/* Warna tombol dan input mengikuti tema */
.stButton > button {
    color: var(--text-color) !important;
    border: 1px solid var(--primary-color) !important;
    background-color: transparent !important;
}
.stButton > button:hover {
    background-color: var(--primary-color) !important;
    color: white !important;
}

/* Popover help icon - pastikan kontennya ikut tema */
[data-testid="stPopover"] {
    background-color: var(--bg) !important;
    color: var(--text) !important;
}
[data-testid="stPopover"] [role="button"] {
    background-color: var(--bg) !important;
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
}
[data-testid="stPopover"] svg {
    color: var(--text) !important;
}

/* Konten di dalam popover */
.stPopoverContent {
    background-color: var(--bg-subtle) !important;
    color: var(--text) !important;
}

/* Input di sidebar */
.stSidebar [data-testid="stTextInput"] > label {
    color: var(--text) !important;
}
.stSidebar [data-testid="stTextInput"] > div > div > input {
    background-color: var(--bg) !important;
    color: var(--text) !important;
}

/* Sembunyikan footer Streamlit */
footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

if DARK_MODE:
    st.markdown(
        """
<style>
html { color-scheme: dark; }
:root {
    --bg: #0E1117;
    --bg-subtle: #151A21;
    --bg-muted: #1C232C;
    --border: #2A313B;
    --border-strong: #3A424E;
    --text: #E6E8EB;
    --text-muted: #9AA4B2;
    --accent: #7C86E8;
    --accent-hover: #909AF0;
    --accent-soft: #1B2335;
    --shadow-sm: 0 1px 2px rgba(0, 0, 0, .35);
}
[data-baseweb="popover"] [role="listbox"],
[data-baseweb="menu"] { background: var(--bg-subtle) !important; }
[data-baseweb="popover"] li,
[data-baseweb="menu"] li { color: var(--text) !important; }
[data-baseweb="select"] * { color: var(--text); }
[data-baseweb="input"] input,
[data-baseweb="textarea"] textarea { color: var(--text) !important; }
.stApp pre,
.stApp code { background: var(--bg-subtle); color: var(--text); }
</style>
""",
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner="Memuat dataset film…")
def load_bundle():
    frame = utils.load_movies()
    return frame, utils.select_titles(frame, 800), utils.genre_options(frame)


@st.cache_resource(show_spinner="Memuat embedding…")
def load_embeddings(choice: str):
    return utils.load_embeddings(choice)


@st.cache_resource(show_spinner="Memuat encoder…")
def load_encoder(choice: str):
    return utils.load_embedding_model(choice)


@st.cache_data(show_spinner=False)
def load_training_log():
    return utils.load_training_log()


GUIDE_STEPS = [
    {
        "label": "Mulai",
        "title": "Selamat datang di Movie RAG Agent",
        "area": "all",
        "page": None,
        "target_key": None,
        "location": "Seluruh halaman: sidebar di kiri, delapan halaman di atas, dan area konten di tengah.",
        "action": "Lihat sidebar kiri dan deretan halaman. Kamu bisa mulai dari halaman Cari Film atau RAG Chat.",
        "expect": "Setiap halaman punya tombol Panduan kecil di kanan judulnya untuk bantuan kontekstual.",
        "tip": "Klik Tunjukkan di layar untuk memulai tur yang menyorot elemen satu per satu.",
    },
    {
        "label": "Sidebar",
        "title": "Atur LLM dan retrieval",
        "area": "sidebar",
        "page": None,
        "target_key": "provider",
        "location": "Sidebar kiri, bagian Pengaturan (Bahasa, AI, dan API).",
        "action": "Pilih bahasa, klik tombol Pengaturan AI untuk memilih provider dan model, lalu isi API key jika diperlukan.",
        "expect": "Bahasa antarmuka dan kredensial AI berubah. Tanpa API key, mode rule-based tetap aktif.",
        "tip": "API key hanya dipakai selama sesi dan tidak disimpan.",
    },
    {
        "label": "RAG Chat",
        "title": "Bertanya lewat kolom chat",
        "area": "content",
        "page": "RAG Chat",
        "target_key": "chat_question",
        "location": "Halaman RAG Chat, kolom Pertanyaan di bawah daftar pesan.",
        "action": "Klik kolom Pertanyaan, ketik misal Film tentang perjalanan waktu, lalu klik tombol Kirim. Bisa juga klik salah satu tombol contoh di atas form.",
        "expect": "Jawaban muncul beserta alasan, panel Jejak tool, dan tombol pertanyaan lanjutan.",
        "tip": "Klik tombol pertanyaan lanjutan untuk memperdalam topik tanpa mengetik ulang.",
    },
    {
        "label": "Cari Film",
        "title": "Mencari judul dan film mirip",
        "area": "tabs",
        "page": "Cari Film",
        "target_key": "search_query",
        "location": "Halaman Cari Film, kolom Judul film. Untuk rekomendasi, halaman Film Mirip punya dropdown Film acuan.",
        "action": "Klik halaman Cari Film di atas, lalu isi kolom Judul film dengan potongan judul seperti matrix. Untuk film mirip, klik halaman Film Mirip dan pilih film acuan.",
        "expect": "Kartu film muncul dengan tahun, genre, rating, popularitas, dan overview.",
        "tip": "Naikkan input Maks hasil jika ingin melihat lebih banyak judul.",
    },
    {
        "label": "Budget",
        "title": "Membandingkan dua film",
        "area": "tabs",
        "page": "Bandingkan Budget",
        "target_key": "budget_first",
        "location": "Halaman Bandingkan Budget, dua dropdown Film pertama dan Film kedua.",
        "action": "Klik halaman Bandingkan Budget, pilih film di dropdown Film pertama dan Film kedua.",
        "expect": "Kartu budget, revenue, ROI, dan grafik batang muncul otomatis.",
        "tip": "Coba Avatar vs Titanic untuk melihat perbedaan skala pendapatan.",
    },
    {
        "label": "Genre & Tahun",
        "title": "Menyaring katalog",
        "area": "tabs",
        "page": "Genre & Tahun",
        "target_key": "genre_filter",
        "location": "Halaman Genre & Tahun, baris filter di bagian atas.",
        "action": "Klik halaman Genre & Tahun, pilih genre di multiselect, tentukan mode Salah satu atau Semua, atur rating minimum dan rentang tahun.",
        "expect": "Tabel hasil dan tombol Unduh hasil (CSV) muncul.",
        "tip": "Klik tanda silang pada genre untuk menghapus filter.",
    },
    {
        "label": "Prediksi",
        "title": "Mengisi form prediksi revenue",
        "area": "tabs",
        "page": "Prediksi Revenue",
        "target_key": "predict_submit",
        "location": "Halaman Prediksi Revenue, form di bawah tabel metrik model.",
        "action": "Klik halaman Prediksi Revenue, isi Budget, Runtime, Popularity, Rating, Vote count, pilih Genre dan Tahun, lalu klik tombol Prediksi revenue.",
        "expect": "Tiga kartu metrik dan grafik perbandingan empat model muncul.",
        "tip": "Halaman Plot Q&A di sebelahnya dipakai untuk membaca overview dan tagline.",
    },
    {
        "label": "EDA",
        "title": "Menjelajah hasil EDA",
        "area": "tabs",
        "page": "EDA Dashboard",
        "target_key": "eda_image",
        "location": "Halaman EDA Dashboard, dropdown Gambar EDA dan Tabel ringkasan.",
        "action": "Klik halaman EDA Dashboard, pilih gambar di dropdown Gambar EDA, lalu pilih tabel CSV atau log JSON di bawahnya.",
        "expect": "Gambar, tabel, dan log tampil. Tabel bisa diunduh.",
        "tip": "Buka panduan ini lagi lewat tombol Panduan di kanan bawah.",
    },
]

GUIDE_STEPS_EN = [
    {
        "label": "Start",
        "title": "Welcome to the Movie RAG Agent",
        "area": "all",
        "page": None,
        "target_key": None,
        "location": "The whole page: the sidebar on the left, eight pages on top, and the content area in the middle.",
        "action": "Look at the left sidebar and the row of pages. You can start from Search Movies or RAG Chat.",
        "expect": "Every page has a small Guide button to the right of its title for contextual help.",
        "tip": "Click Show on screen to start a tour that highlights elements one by one.",
    },
    {
        "label": "Sidebar",
        "title": "Configure the LLM and retrieval",
        "area": "sidebar",
        "page": None,
        "target_key": "provider",
        "location": "Left sidebar, under Settings (Language, AI, and API).",
        "action": "Pick a language, click the AI Settings button to choose the provider and model, then fill in the API key if needed.",
        "expect": "The interface language and AI credentials change. Without an API key, rule-based mode stays active.",
        "tip": "The API key is only used for the session and is not stored.",
    },
    {
        "label": "RAG Chat",
        "title": "Ask through the chat box",
        "area": "content",
        "page": "RAG Chat",
        "target_key": "chat_question",
        "location": "RAG Chat page, the Question field below the message list.",
        "action": "Click the Question field, type e.g. Movies about time travel, then click Send. You can also click one of the example buttons above the form.",
        "expect": "An answer appears with reasoning, the Tool trace panel, and follow-up question buttons.",
        "tip": "Click a follow-up button to go deeper without retyping.",
    },
    {
        "label": "Search Movies",
        "title": "Find titles and similar movies",
        "area": "tabs",
        "page": "Cari Film",
        "target_key": "search_query",
        "location": "Search Movies page, the Movie title field. For recommendations, the Similar Movies page has a Reference movie dropdown.",
        "action": "Click the Search Movies page on top, then fill the Movie title field with part of a title like matrix. For similar movies, open the Similar Movies page and pick a reference movie.",
        "expect": "Movie cards appear with year, genre, rating, popularity, and overview.",
        "tip": "Increase the Max results input to see more titles.",
    },
    {
        "label": "Budget",
        "title": "Compare two movies",
        "area": "tabs",
        "page": "Bandingkan Budget",
        "target_key": "budget_first",
        "location": "Compare Budget page, the First movie and Second movie dropdowns.",
        "action": "Open the Compare Budget page, choose movies in the First movie and Second movie dropdowns.",
        "expect": "Budget, revenue, ROI cards, and a bar chart appear automatically.",
        "tip": "Try Avatar vs Titanic to see the difference in revenue scale.",
    },
    {
        "label": "Genre & Year",
        "title": "Filter the catalog",
        "area": "tabs",
        "page": "Genre & Tahun",
        "target_key": "genre_filter",
        "location": "Genre & Year page, the filter row at the top.",
        "action": "Open the Genre & Year page, pick genres in the multiselect, choose the Any or All mode, set the minimum rating and year range.",
        "expect": "A results table and a Download results (CSV) button appear.",
        "tip": "Click the cross on a genre to remove that filter.",
    },
    {
        "label": "Prediction",
        "title": "Fill the revenue prediction form",
        "area": "tabs",
        "page": "Prediksi Revenue",
        "target_key": "predict_submit",
        "location": "Revenue Prediction page, the form below the model metrics table.",
        "action": "Open the Revenue Prediction page, fill Budget, Runtime, Popularity, Rating, Vote count, pick Genre and Year, then click Predict revenue.",
        "expect": "Three metric cards and a comparison chart of four models appear.",
        "tip": "The Plot Q&A page next to it is used to read the overview and tagline.",
    },
    {
        "label": "EDA",
        "title": "Explore the EDA results",
        "area": "tabs",
        "page": "EDA Dashboard",
        "target_key": "eda_image",
        "location": "EDA Dashboard page, the EDA image and Summary table dropdowns.",
        "action": "Open the EDA Dashboard page, pick an image in the EDA image dropdown, then pick a CSV table or JSON log below.",
        "expect": "The image, table, and log appear. The table can be downloaded.",
        "tip": "Open this guide again with the Guide button at the bottom right.",
    },
]


def guide_steps() -> list[dict]:
    return GUIDE_STEPS_EN if globals().get("LANG") == "en" else GUIDE_STEPS


def close_guide(show_toast: bool = True) -> None:
    st.session_state.guide_open = False
    st.session_state.guide_seen = True
    st.session_state.tour_active = False
    if show_toast:
        st.session_state.guide_toast = True


def _guide_dismissed() -> None:
    st.session_state.guide_open = False
    st.session_state.guide_seen = True


def set_tour_step(step: int) -> None:
    steps = guide_steps()
    total = len(steps)
    step = max(0, min(step, total - 1))
    st.session_state.tour_step = step
    page = steps[step].get("page")
    if page:
        st.session_state.active_page = page


def render_map(area: str) -> None:
    def active(name: str) -> str:
        return "active" if area in (name, "all") else ""

    st.markdown(
        f"""
<div class="screen-map">
  <div class="map-box map-sidebar {active('sidebar')}">
    <span>{t('map_sidebar')}</span><small>{t('map_sidebar_sub')}</small>
  </div>
  <div class="map-main">
    <div class="map-box map-tabs {active('tabs')}">
      <span>{t('map_nav')}</span><small>{t('map_nav_sub')}</small>
    </div>
    <div class="map-box map-content {active('content')}">
      <span>{t('map_content')}</span><small>{t('map_content_sub')}</small>
    </div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )


@st.dialog("Panduan / Guide", width="large", on_dismiss=_guide_dismissed)
def render_guide() -> None:
    steps = guide_steps()
    total = len(steps)
    step = int(st.session_state.get("guide_step", 0)) % total
    item = steps[step]

    st.caption(t("step_of", n=step + 1, total=total, label=item["label"]))
    st.progress((step + 1) / total)
    render_map(item["area"])
    st.markdown(f"#### {item['title']}")

    details = st.columns(2)
    details[0].markdown(f"**{t('location_label')}**\n\n{item['location']}")
    details[1].markdown(f"**{t('click_fill')}**\n\n{item['action']}")
    st.markdown(f"**{t('expected')}**\n\n{item['expect']}")
    if item.get("tip"):
        st.info(item["tip"])

    navigation = st.columns([1, 1, 1.2, 1])
    if step > 0 and navigation[0].button(t("prev"), width="stretch"):
        st.session_state.guide_step = step - 1
        st.rerun()
    if navigation[1].button(t("skip"), width="stretch"):
        close_guide()
        st.rerun()
    if navigation[2].button(t("show_on_screen"), width="stretch"):
        st.session_state.guide_open = False
        st.session_state.guide_seen = True
        st.session_state.tour_active = True
        set_tour_step(step)
        st.rerun()
    if step < total - 1:
        if navigation[3].button(t("next"), type="primary", width="stretch"):
            st.session_state.guide_step = step + 1
            st.rerun()
    else:
        if navigation[3].button(t("finish"), type="primary", width="stretch"):
            close_guide()
            st.rerun()


def render_tour() -> None:
    steps = guide_steps()
    total = len(steps)
    step = int(st.session_state.get("tour_step", 0)) % total
    item = steps[step]

    rules: list[str] = []
    target = item.get("target_key")
    if target:
        rules.append(
            f".st-key-{target} {{ outline: 2px solid #5E6AD2; outline-offset: 4px; "
            "border-radius: 10px; }}"
        )
    if rules:
        st.markdown(f"<style>{''.join(rules)}</style>", unsafe_allow_html=True)

    st.markdown(
        f"""
<div class="tour-banner">
  <div class="tour-badge">{t('tour_step_badge', n=step + 1, total=total)}</div>
  <div class="tour-copy">
    <div class="tour-title">{html.escape(item['title'])}</div>
    <div class="tour-text"><b>{t('tour_location')}</b> {html.escape(item['location'])}<br>
    <b>{t('tour_do')}</b> {html.escape(item['action'])}</div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    navigation = st.columns([1, 1, 6])
    if step > 0 and navigation[0].button(t("prev"), key="tour_prev"):
        set_tour_step(step - 1)
        st.rerun()
    label = t("next") if step < total - 1 else t("finish")
    if navigation[1].button(label, key="tour_next", type="primary"):
        if step < total - 1:
            set_tour_step(step + 1)
        else:
            st.session_state.tour_active = False
            st.session_state.tour_toast = True
        st.rerun()
    if navigation[2].button(t("close_tour"), key="tour_end"):
        st.session_state.tour_active = False
        st.session_state.tour_toast = True
        st.rerun()


def section_header(title: str, guide_markdown: str) -> None:
    title_col, guide_col = st.columns([6, 1.1], vertical_alignment="center")
    title_col.markdown(f'<div class="section-title">{html.escape(title)}</div>', unsafe_allow_html=True)
    with guide_col.popover("", icon=":material/help:", width="content", help=t("guide")):
        st.markdown(guide_markdown)


def esc(value) -> str:
    return html.escape(str(value or ""))


def year_of(row) -> str:
    value = row.get("release_year")
    if pd.isna(value):
        return "—"
    try:
        return str(int(float(value)))
    except (TypeError, ValueError):
        return "—"


def genres_of(row, limit: int = 3) -> str:
    items = row.get("genres_list") or []
    if not items:
        return t("genre_missing")
    shown = ", ".join(items[:limit])
    if len(items) > limit:
        shown += "…"
    return shown


def render_cards(frame: pd.DataFrame, show_score: bool = False) -> None:
    if frame.empty:
        st.info(t("no_movies"))
        return
    for _, row in frame.iterrows():
        overview = str(row.get("overview") or "").strip() or t("overview_missing")
        if len(overview) > 320:
            overview = overview[:320] + "…"
        score_html = ""
        if show_score and "score" in row and pd.notna(row.get("score")):
            score_html = f'<span class="score-pill">{t("similarity")} {float(row["score"]) * 100:.1f}%</span>'
        rating = float(row.get("vote_average") or 0)
        popularity = float(row.get("popularity") or 0)
        st.markdown(
            f"""
<div class="movie-card">
  <div class="movie-head">
    <span class="movie-title">{esc(row.get('title'))}</span>
    <span class="movie-year">{year_of(row)}</span>
  </div>
  <div class="movie-meta">{esc(genres_of(row))} · {t('rating_short')} {rating:.1f} · {t('popularity_short')} {popularity:.1f}</div>
  <p class="movie-overview">{esc(overview)}</p>
  {score_html}
</div>
""",
            unsafe_allow_html=True,
        )


def table_view(frame: pd.DataFrame) -> pd.DataFrame:
    view = frame.copy()
    if "genres_list" in view:
        view["genres"] = view["genres_list"].apply(lambda items: ", ".join(items) if items else "—")
    columns = [
        column
        for column in ["title", "release_year", "vote_average", "popularity", "budget", "revenue", "genres"]
        if column in view
    ]
    view = view[columns].rename(
        columns={
            "title": "Judul",
            "release_year": "Tahun",
            "vote_average": "Rating",
            "popularity": "Popularitas",
            "budget": "Budget",
            "revenue": "Revenue",
            "genres": "Genre",
        }
    )
    if "Tahun" in view:
        view["Tahun"] = view["Tahun"].apply(lambda value: int(value) if pd.notna(value) else None)
    return view


def financials(title: str, frame: pd.DataFrame) -> dict | None:
    movie = utils.find_movie(title, frame)
    if movie is None:
        return None
    budget = float(movie.get("budget") or 0)
    revenue = float(movie.get("revenue") or 0)
    return {
        "title": movie["title"],
        "year": year_of(movie),
        "budget": budget,
        "revenue": revenue,
        "roi": revenue / budget if budget > 0 else None,
        "rating": float(movie.get("vote_average") or 0),
    }


df, title_options, genres = load_bundle()
embeddings = load_embeddings("MiniLM-L6-v2")
encoder = load_encoder("MiniLM-L6-v2")
training_log = load_training_log()

_TRANSLATIONS = {
    "hero_desc": {
        "id": "Jelajahi 44.515 film: cari judul, temukan kemiripan konten, bandingkan finansial, saring genre, tanyakan plot, dan prediksi revenue dari satu antarmuka.",
        "en": "Explore 44,515 movies: search titles, find content similarity, compare finances, filter by genre, ask about plots, and predict revenue in one interface.",
    },
    "stat_total": {"id": "Total film", "en": "Total movies"},
    "stat_with_budget": {"id": "Film dengan budget & revenue", "en": "Movies with budget & revenue"},
    "stat_genres": {"id": "Genre unik", "en": "Unique genres"},
    "stat_rating": {"id": "Rata-rata rating", "en": "Average rating"},
    "guide": {"id": "Panduan", "en": "Guide"},
    "guide_help": {"id": "Buka panduan langkah demi langkah", "en": "Open the step-by-step guide"},
    "guide_closed_toast": {"id": "Panduan ditutup. Buka lagi lewat tombol Panduan di sidebar.", "en": "Guide closed. Reopen it with the Guide button in the sidebar."},
    "tour_done_toast": {"id": "Tur selesai. Kamu bisa mengulanginya lewat tombol Panduan.", "en": "Tour finished. You can repeat it with the Guide button."},
    "guide_quick_title": {"id": "Panduan Cepat", "en": "Quick Guide"},
    "step_of": {"id": "Langkah {n} dari {total} · {label}", "en": "Step {n} of {total} · {label}"},
    "location_label": {"id": "Lokasi", "en": "Location"},
    "click_fill": {"id": "Klik atau isi", "en": "Click or fill"},
    "expected": {"id": "Hasil yang diharapkan", "en": "Expected result"},
    "prev": {"id": "Sebelumnya", "en": "Previous"},
    "skip": {"id": "Lewati", "en": "Skip"},
    "show_on_screen": {"id": "Tunjukkan di layar", "en": "Show on screen"},
    "next": {"id": "Lanjut", "en": "Next"},
    "finish": {"id": "Selesai", "en": "Finish"},
    "close_tour": {"id": "Tutup tur", "en": "Close tour"},
    "do_label": {"id": "Lakukan", "en": "Do"},
    "map_sidebar": {"id": "Sidebar", "en": "Sidebar"},
    "map_sidebar_sub": {"id": "Bahasa · AI · API", "en": "Language · AI · API"},
    "map_nav": {"id": "Navigasi halaman", "en": "Page navigation"},
    "map_nav_sub": {"id": "RAG Chat · Cari Film · Film Mirip · ...", "en": "RAG Chat · Search Movies · Similar Movies · ..."},
    "map_content": {"id": "Area konten", "en": "Content area"},
    "map_content_sub": {"id": "Form, tombol, dan hasil halaman aktif", "en": "Forms, buttons, and results of the active page"},
    "tour_step_badge": {"id": "Langkah {n}/{total}", "en": "Step {n}/{total}"},
    "tour_location": {"id": "Lokasi:", "en": "Location:"},
    "tour_do": {"id": "Lakukan:", "en": "Do:"},
    "llm_settings": {"id": "Pengaturan LLM", "en": "LLM Settings"},
    "ai_settings": {"id": "Pengaturan AI", "en": "AI Settings"},
    "settings_section": {"id": "Pengaturan", "en": "Settings"},
    "settings_help": {"id": "Bahasa antarmuka, kredensial AI, dan API key.", "en": "Interface language, AI credentials, and API key."},
    "language_help": {"id": "Ganti bahasa seluruh antarmuka.", "en": "Switch the language of the whole interface."},
    "sidebar_api_help": {"id": "API key dipakai untuk halaman Chat dan fitur LLM. Hanya berlaku selama sesi ini.", "en": "The API key is used by the Chat page and LLM features. It only lasts for this session."},
    "settings_caption": {"id": "Atur provider, kredensial, dan model yang dipakai halaman Chat.", "en": "Configure the provider, credentials, and model used by the Chat page."},
    "save_settings": {"id": "Simpan pengaturan", "en": "Save settings"},
    "active_engine": {"id": "Aktif: {provider} · {model}", "en": "Active: {provider} · {model}"},
    "test_rule_ok": {"id": "Mode rule-based aktif dan tidak memerlukan koneksi API.", "en": "Rule-based mode is active and needs no API connection."},
    "language_label": {"id": "Bahasa", "en": "Language"},
    "dark_mode": {"id": "Mode gelap", "en": "Dark mode"},
    "dark_mode_help": {"id": "Ganti seluruh antarmuka antara mode terang dan gelap.", "en": "Switch the entire interface between light and dark mode."},
    "advanced_settings": {"id": "Retrieval lanjutan", "en": "Advanced retrieval"},
    "llm_caption": {"id": "Atur model LLM dan metode retrieval di bawah ini.", "en": "Configure the LLM model and retrieval method below."},
    "provider": {"id": "Provider", "en": "Provider"},
    "without_llm": {"id": "Tanpa LLM (rule-based)", "en": "Without LLM (rule-based)"},
    "provider_help": {"id": "Mode rule-based tetap menjawab lewat pencarian dan tool lokal tanpa API key.", "en": "Rule-based mode still answers via search and local tools without an API key."},
    "provider_note": {"id": "Halaman Chat memakai pemilih mesin sendiri; provider ini berlaku untuk halaman lain.", "en": "The Chat page uses its own engine selector; this provider applies to other pages."},
    "api_key": {"id": "API key Gemini", "en": "Gemini API key"},
    "test_and_save": {"id": "Tes & simpan", "en": "Test & save"},
    "save_no_test": {"id": "Simpan tanpa tes", "en": "Save without testing"},
    "testing": {"id": "Menguji koneksi, tunggu sebentar...", "en": "Testing the connection, please wait..."},
    "test_failed": {"id": "Koneksi ke {provider} gagal, pengaturan belum disimpan.", "en": "Could not connect to {provider}; settings were not saved."},
    "flash_tested": {"id": "Tersambung dan tersimpan: {provider} · {model}", "en": "Connected and saved: {provider} · {model}"},
    "flash_saved": {"id": "Tersimpan: {provider}", "en": "Saved: {provider}"},
    "status_llm": {"id": "Mesin jawaban: **{provider}** · {model}", "en": "Answer engine: **{provider}** · {model}"},
    "status_no_key": {"id": "Mesin jawaban: **Rule-based** (tanpa LLM). API key {provider} belum disimpan.", "en": "Answer engine: **Rule-based** (no LLM). No {provider} API key saved yet."},
    "status_rule": {"id": "Mesin jawaban: **Rule-based** (tanpa LLM).", "en": "Answer engine: **Rule-based** (no LLM)."},
    "api_key_ph": {"id": "Masukkan API key kamu", "en": "Enter your API key"},
    "api_key_caption": {"id": "API key hanya dipakai selama sesi ini dan tidak disimpan.", "en": "The API key is only used for this session and is not stored."},
    "base_url": {"id": "Base URL (opsional)", "en": "Base URL (optional)"},
    "base_url_ph": {"id": "https://openrouter.ai/api/v1", "en": "https://openrouter.ai/api/v1"},
    "base_url_help": {"id": "Biarkan kosong jika pakai OpenAI resmi. Untuk OpenRouter, DeepSeek, Ollama, dan lainnya.", "en": "Leave empty if using official OpenAI. For OpenRouter, DeepSeek, Ollama, and others."},
    "test_conn": {"id": "Tes koneksi API", "en": "Test API connection"},
    "test_conn_success": {"id": "Koneksi berhasil", "en": "Connection successful"},
    "model": {"id": "Model", "en": "Model"},
    "retrieval": {"id": "Retrieval", "en": "Retrieval"},
    "top_k": {"id": "Top-K hasil", "en": "Top-K results"},
    "followups": {"id": "Tampilkan pertanyaan lanjutan", "en": "Show follow-up questions"},
    "followups_help": {"id": "Setelah jawaban, tampilkan tombol pertanyaan relevan agar percakapan tetap interaktif.", "en": "After an answer, show relevant follow-up buttons to keep the conversation interactive."},
    "encoder_local": {"id": "Encoder: lokal aktif", "en": "Encoder: local active"},
    "encoder_fallback": {"id": "Encoder: fallback TF-IDF", "en": "Encoder: TF-IDF fallback"},
    "embedding": {"id": "Embedding: {count} vektor · {dim} dimensi", "en": "Embedding: {count} vectors · {dim} dimensions"},
    "kb_status": {"id": "Status knowledge base", "en": "Knowledge base status"},
    "install_st": {"id": "Install `sentence-transformers` untuk retrieval semantik penuh.", "en": "Install `sentence-transformers` for full semantic retrieval."},
    "choose_page": {"id": "Pilih halaman", "en": "Choose a page"},
    "nav_pages": {"id": "Navigasi halaman", "en": "Page navigation"},
    "chat_title": {"id": "Tanya Asisten (RAG)", "en": "Ask the Assistant (RAG)"},
    "engine_label": {"id": "Mesin AI", "en": "AI engine"},
    "engine_help": {
        "id": "Pilih sumber jawaban. Gemini 3.5 Flash memakai API key di sidebar; 9Router Combo memakai endpoint OpenAI-compatible.",
        "en": "Choose the answer source. Gemini 3.5 Flash uses the sidebar API key; 9Router Combo uses an OpenAI-compatible endpoint.",
    },
    "source_label": {"id": "Sumber", "en": "Source"},
    "openrouter_api_key": {"id": "API key OpenRouter", "en": "OpenRouter API key"},
    "openrouter_model": {"id": "ID model OpenRouter", "en": "OpenRouter model ID"},
    "openrouter_hint": {
        "id": "openrouter/free memilih model gratis secara acak. Bisa diganti ID model lain yang mendukung tool calling.",
        "en": "openrouter/free picks a free model at random. You can enter another model ID that supports tool calling.",
    },
    "router_config": {"id": "Koneksi 9Router", "en": "9Router connection"},
    "router_base_url": {"id": "Base URL 9Router", "en": "9Router base URL"},
    "router_model": {"id": "ID model 9Router", "en": "9Router model ID"},
    "router_api_key": {"id": "API key 9Router", "en": "9Router API key"},
    "router_hint": {
        "id": "Sudah terisi otomatis. Ubah hanya jika alamat atau ID model 9Router berbeda. localhost hanya bisa dipakai saat aplikasi dijalankan di komputer yang sama.",
        "en": "Pre-filled. Change only if your 9Router address or model ID differs. localhost works only when the app runs on the same computer.",
    },
    "chat_guide": {
        "id": "Ketik pertanyaan bebas, lalu tekan Enter atau tombol Kirim.\n\n- Buka **Pengaturan AI** di kiri kolom chat atau di sidebar untuk memilih provider dan model.\n- Jawaban menyertakan sumber dan model yang dipakai.\n- Klik tombol pertanyaan lanjutan untuk memperdalam topik.\n- Buka **Jejak tool** untuk melihat proses retrieval.",
        "en": "Type any question, then press Enter or the Send button.\n\n- Open **AI Settings** to the left of the chat box or in the sidebar to choose the provider and model.\n- Every answer shows its source and model.\n- Click follow-up buttons to go deeper on a topic.\n- Open **Tool trace** to see the retrieval process.",
    },
    "new_session": {"id": "Sesi baru", "en": "New session"},
    "new_session_done": {"id": "Sesi baru dimulai, riwayat percakapan dikosongkan.", "en": "New session started; chat history cleared."},
    "session_memory": {"id": "Sesi ini mengingat percakapan sebelumnya ({n} pesan). Klik Sesi baru untuk memulai konteks baru.", "en": "This session remembers earlier messages ({n} so far). Click New session to start fresh."},
    "chat_empty": {"id": "Belum ada percakapan. Coba salah satu contoh berikut.", "en": "No conversation yet. Try one of the examples below."},
    "chat_continue": {"id": "Lanjutkan percakapan", "en": "Continue the conversation"},
    "tool_trace": {"id": "Jejak tool", "en": "Tool trace"},
    "question_label": {"id": "Pertanyaan", "en": "Question"},
    "question_ph": {"id": "Ketik pesan...", "en": "Type a message..."},
    "send": {"id": "Kirim", "en": "Send"},
    "analyzing": {"id": "Menganalisis pertanyaan…", "en": "Analyzing the question…"},
    "suggestion_0": {"id": "Rekomendasi film sci-fi mirip Interstellar", "en": "Recommend sci-fi movies similar to Interstellar"},
    "suggestion_1": {"id": "Bandingkan budget Avatar dan Titanic", "en": "Compare the budgets of Avatar and Titanic"},
    "suggestion_2": {"id": "Film action terbaik tahun 2010-2015", "en": "Best action movies from 2010-2015"},
    "suggestion_3": {"id": "Apa plot The Matrix?", "en": "What is the plot of The Matrix?"},
    "search_title": {"id": "Cari film berdasarkan judul", "en": "Search movies by title"},
    "search_guide": {
        "id": "Masukkan potongan judul, misal `matrix` atau `toy story`.\n\n- Hasil diurutkan berdasarkan popularitas.\n- Klik halaman **Film Mirip** jika ingin rekomendasi berbasis konten.\n- Batasi jumlah hasil lewat input di kanan.",
        "en": "Enter part of a title, e.g. `matrix` or `toy story`.\n\n- Results are sorted by popularity.\n- Open **Similar Movies** for content-based recommendations.\n- Limit the number of results with the input on the right.",
    },
    "search_label": {"id": "Judul film", "en": "Movie title"},
    "search_ph": {"id": "Ketik sebagian judul, misal: inception", "en": "Type part of a title, e.g. inception"},
    "max_results": {"id": "Maks hasil", "en": "Max results"},
    "search_found": {"id": "{n} film ditemukan untuk “{q}”.", "en": "{n} movies found for “{q}”."},
    "search_empty_hint": {"id": "Hasil pencarian menampilkan judul, tahun, genre, rating, popularitas, dan overview.", "en": "Search results show title, year, genre, rating, popularity, and overview."},
    "similar_title": {"id": "Rekomendasi film mirip", "en": "Similar movie recommendations"},
    "similar_guide": {
        "id": "Pilih film acuan dari daftar 800 film terpopuler.\n\n- Kemiripan memakai embedding overview dan tagline.\n- Persentase tinggi berarti kontennya dekat, bukan jaminan kualitas.\n- Naikkan jumlah rekomendasi untuk melihat lebih banyak kandidat.",
        "en": "Pick a reference movie from the 800 most popular titles.\n\n- Similarity uses overview and tagline embeddings.\n- A high percentage means close content, not a quality guarantee.\n- Increase the number of recommendations to see more candidates.",
    },
    "reference_movie": {"id": "Film acuan", "en": "Reference movie"},
    "amount": {"id": "Jumlah", "en": "Amount"},
    "similar_caption": {"id": "Kemiripan dihitung dari embedding konten (overview dan tagline).", "en": "Similarity is computed from content embeddings (overview and tagline)."},
    "budget_title": {"id": "Bandingkan budget, revenue, dan ROI", "en": "Compare budget, revenue, and ROI"},
    "budget_guide": {
        "id": "Pilih dua film, lalu baca metrik dan grafiknya.\n\n- **ROI** = revenue dibagi budget.\n- ROI di atas 1x berarti revenue melampaui budget.\n- Jika budget 0, ROI tidak dihitung.",
        "en": "Pick two movies, then read the metrics and chart.\n\n- **ROI** = revenue divided by budget.\n- An ROI above 1x means revenue exceeds budget.\n- If budget is 0, ROI is not computed.",
    },
    "first_movie": {"id": "Film pertama", "en": "First movie"},
    "second_movie": {"id": "Film kedua", "en": "Second movie"},
    "budget": {"id": "Budget", "en": "Budget"},
    "revenue": {"id": "Revenue", "en": "Revenue"},
    "roi": {"id": "ROI", "en": "ROI"},
    "budget_warning": {"id": "Salah satu film tidak memiliki data budget, sehingga ROI tidak bisa dihitung.", "en": "One of the movies has no budget data, so ROI cannot be computed."},
    "budget_diff": {"id": "Selisih budget: {b} · selisih revenue: {r}.", "en": "Budget difference: {b} · revenue difference: {r}."},
    "roi_short": {"id": "ROI = revenue / budget. Ini bukan laba bersih, biaya pemasaran dan bagian bioskop belum dihitung. Angka belum disesuaikan dengan inflasi, jadi film dari tahun berbeda tidak sepenuhnya sebanding.", "en": "ROI = revenue / budget. This is not net profit, marketing costs and theater share are not included. Numbers are not adjusted for inflation, so films from different years are not directly comparable."},
    "data_kosong": {"id": "Di dataset ini nilai 0 berarti tidak ada data. Kalau budget atau revenue 0, tampilkan 'Data tidak tersedia', jangan $0, sebutkan film mana, dan jangan simpulan pemenang untuk nilai itu. Kalau budget di bawah 1000 USD, beri peringatan bahwa datanya kemungkinan keliru sehingga ROI tidak bisa dipercaya.", "en": "In this dataset, 0 means no data. If budget or revenue is 0, display 'Data tidak tersedia', not $0, mention which film, and do not conclude a winner for that value. If budget under 1000 USD, warn that data may be unreliable so ROI cannot be trusted."},
    "genre_title": {"id": "Saring film berdasarkan genre dan tahun", "en": "Filter movies by genre and year"},
    "genre_guide": {
        "id": "Susun filter dari kiri ke kanan.\n\n1. Pilih genre dan mode kombinasi.\n2. Atur rating minimum.\n3. Tentukan rentang tahun.\n4. Unduh hasil sebagai CSV.",
        "en": "Build the filter from left to right.\n\n1. Choose genres and the combination mode.\n2. Set the minimum rating.\n3. Pick the year range.\n4. Download the results as CSV.",
    },
    "genre": {"id": "Genre", "en": "Genre"},
    "genre_mode": {"id": "Kombinasi genre", "en": "Genre combination"},
    "genre_any": {"id": "Salah satu", "en": "Any"},
    "genre_all": {"id": "Semua", "en": "All"},
    "min_rating": {"id": "Rating minimal", "en": "Minimum rating"},
    "max_rows": {"id": "Maks baris", "en": "Max rows"},
    "year_range": {"id": "Rentang tahun", "en": "Year range"},
    "filter_count": {"id": "{n} film sesuai filter.", "en": "{n} movies match the filter."},
    "download_csv": {"id": "Unduh hasil (CSV)", "en": "Download results (CSV)"},
    "plot_title": {"id": "Plot dan sinopsis film", "en": "Movie plot and synopsis"},
    "plot_guide": {
        "id": "Pilih film untuk melihat tagline dan overview.\n\n- Tombol ringkasan LLM muncul jika provider dan API key aktif.\n- Gunakan halaman **Film Mirip** untuk mencari nuansa serupa.\n- Gunakan **Bandingkan Budget** untuk konteks finansial.",
        "en": "Pick a movie to see its tagline and overview.\n\n- The LLM summary button appears when a provider and API key are active.\n- Use **Similar Movies** to find a similar vibe.\n- Use **Compare Budget** for financial context.",
    },
    "choose_movie": {"id": "Pilih film", "en": "Choose a movie"},
    "llm_summary": {"id": "Buat ringkasan dengan LLM", "en": "Generate summary with LLM"},
    "summarizing": {"id": "Menyusun ringkasan…", "en": "Composing summary…"},
    "predict_title": {"id": "Prediksi revenue film", "en": "Movie revenue prediction"},
    "predict_guide": {
        "id": "Isi fitur film, lalu klik **Prediksi revenue**.\n\n- Empat model dijalankan untuk perbandingan.\n- Model terbaik dipilih dari metrik R² pada log training.",
        "en": "Fill in the movie features, then click **Predict revenue**.\n\n- Four models run for comparison.\n- The best model is chosen by R² in the training log.",
    },
    "budget_usd": {"id": "Budget (USD)", "en": "Budget (USD)"},
    "runtime_min": {"id": "Runtime (menit)", "en": "Runtime (minutes)"},
    "popularity": {"id": "Popularity", "en": "Popularity"},
    "rating": {"id": "Rating", "en": "Rating"},
    "vote_count": {"id": "Vote count", "en": "Vote count"},
    "main_genre": {"id": "Genre utama", "en": "Main genre"},
    "release_year": {"id": "Tahun rilis", "en": "Release year"},
    "predict_button": {"id": "Prediksi revenue", "en": "Predict revenue"},
    "predict_revenue": {"id": "Prediksi revenue", "en": "Predicted revenue"},
    "predict_roi": {"id": "Prediksi ROI", "en": "Predicted ROI"},
    
    "predict_failed": {"id": "Prediksi gagal: {e}", "en": "Prediction failed: {e}"},
    "eda_title": {"id": "EDA dashboard", "en": "EDA dashboard"},
    "eda_guide": {
        "id": "Jelajahi hasil eksplorasi data tanpa membuka notebook.\n\n- Pilih gambar EDA di bagian atas.\n- Pilih tabel CSV di kiri dan log JSON di kanan.\n- Semua file dibaca langsung dari folder `output/`.",
        "en": "Explore the data exploration results without opening a notebook.\n\n- Choose an EDA image at the top.\n- Choose a CSV table on the left and a JSON log on the right.\n- All files are read directly from the `output/` folder.",
    },
    "eda_image": {"id": "Gambar EDA", "en": "EDA image"},
    "eda_table": {"id": "Tabel ringkasan", "en": "Summary table"},
    "eda_json": {"id": "Log JSON", "en": "JSON log"},
    "download_table": {"id": "Unduh tabel", "en": "Download table"},
    "no_eda_image": {"id": "Tidak ada gambar EDA di `output/gambar`.", "en": "No EDA images in `output/gambar`."},
    "no_table": {"id": "Tidak ada tabel CSV.", "en": "No CSV tables."},
    "no_json": {"id": "Tidak ada log JSON.", "en": "No JSON logs."},
    "no_movies": {"id": "Tidak ada film yang cocok.", "en": "No matching movies."},
    "overview_missing": {"id": "Overview belum tersedia.", "en": "Overview not available yet."},
    "genre_missing": {"id": "Genre tidak tersedia", "en": "Genre not available"},
    "similarity": {"id": "Kemiripan", "en": "Similarity"},
    "rating_short": {"id": "Rating", "en": "Rating"},
    "popularity_short": {"id": "Popularitas", "en": "Popularity"},
}


def t(key: str, **kwargs) -> str:
    value = _TRANSLATIONS.get(key, {}).get(LANG, key)
    return value.format(**kwargs) if kwargs else value


PAGE_LABELS = {
    "id": {
        "RAG Chat": "Tanya Asisten (RAG)",
        "Cari Film": "Cari Film",
        "Film Mirip": "Film Mirip",
        "Bandingkan Budget": "Bandingkan Budget",
        "Genre & Tahun": "Genre & Tahun",
        # "Plot Q&A": "Plot Q&A",
        "Prediksi Revenue": "Prediksi Revenue",
        "EDA Dashboard": "EDA Dashboard",
    },
    "en": {
        "RAG Chat": "Ask Assistant (RAG)",
        "Cari Film": "Search Movies",
        "Film Mirip": "Similar Movies",
        "Bandingkan Budget": "Compare Budget",
        "Genre & Tahun": "Genre & Year",
        # "Plot Q&A": "Plot Q&A",
        "Prediksi Revenue": "Revenue Prediction",
        "EDA Dashboard": "EDA Dashboard",
    },
}


def page_label(name: str) -> str:
    return PAGE_LABELS[LANG].get(name, name)


PAGE_NAMES = [
    "RAG Chat",
    "Cari Film",
    "Film Mirip",
    "Bandingkan Budget",
    "Genre & Tahun",
    # "Plot Q&A",
    "Prediksi Revenue",
    "EDA Dashboard",
]

PROVIDER_GEMINI = "Gemini"
PROVIDER_ROUTER = "9Router"
PROVIDER_OPENROUTER = "OpenRouter"
PROVIDER_RULE = "Rule-based (Offline)"
PROVIDER_OPTIONS = [PROVIDER_GEMINI, PROVIDER_OPENROUTER, PROVIDER_ROUTER, PROVIDER_RULE]
GEMINI_DEFAULT_MODEL = "gemini-3.5-flash"
GEMINI_MODEL_OPTIONS = ["gemini-3.5-flash", "gemini-2.0-flash", "gemini-1.5-pro"]


def _config_value(name: str, default: str) -> str:
    """Baca dari Streamlit Secrets, lalu environment variable, lalu nilai bawaan."""
    try:
        value = st.secrets.get(name, "")
    except Exception:  # noqa: BLE001 - tidak ada file secrets
        value = ""
    return str(value or os.environ.get(name, "") or default).strip()


ROUTER_DEFAULT_BASE_URL = _config_value("ROUTER_BASE_URL", "http://localhost:20128/v1")
ROUTER_DEFAULT_MODEL = _config_value("ROUTER_MODEL", "combo")

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_DEFAULT_MODEL = _config_value("OPENROUTER_MODEL", "openrouter/free")

AI_STATE_DEFAULTS = {
    "ai_openrouter_api_key": "",
    "ai_openrouter_model": OPENROUTER_DEFAULT_MODEL,
    "ai_provider": PROVIDER_GEMINI,
    "ai_api_key": "",
    "ai_model": GEMINI_DEFAULT_MODEL,
    "ai_base_url": ROUTER_DEFAULT_BASE_URL,
    "ai_router_api_key": "",
    "ai_router_model": ROUTER_DEFAULT_MODEL,
    "ai_top_k": 5,
    "ai_followups": True,
}
for _state_key, _state_value in AI_STATE_DEFAULTS.items():
    if _state_key not in st.session_state:
        st.session_state[_state_key] = _state_value

if "active_page" not in st.session_state:
    st.session_state.active_page = "RAG Chat"


def _preload_settings_dialog(overwrite: bool = True) -> None:
    for dialog_key, saved_key in (
        ("dlg_provider", "ai_provider"),
        ("dlg_api_key", "ai_api_key"),
        ("dlg_model", "ai_model"),
        ("dlg_base_url", "ai_base_url"),
        ("dlg_router_api_key", "ai_router_api_key"),
        ("dlg_router_model", "ai_router_model"),
        ("dlg_openrouter_api_key", "ai_openrouter_api_key"),
        ("dlg_openrouter_model", "ai_openrouter_model"),
        ("dlg_top_k", "ai_top_k"),
        ("dlg_followups", "ai_followups"),
    ):
        if overwrite or dialog_key not in st.session_state:
            st.session_state[dialog_key] = st.session_state.get(saved_key, AI_STATE_DEFAULTS[saved_key])
    if st.session_state["dlg_model"] not in GEMINI_MODEL_OPTIONS:
        st.session_state["dlg_model"] = GEMINI_DEFAULT_MODEL


@st.dialog("Pengaturan AI")
def ai_settings_dialog() -> None:
    # Streamlit menghapus nilai widget yang tidak ditampilkan (misalnya saat ganti provider).
    _preload_settings_dialog(overwrite=False)
    st.caption(t("settings_caption"))
    provider = st.selectbox(t("provider"), PROVIDER_OPTIONS, key="dlg_provider")

    api_key = st.session_state.dlg_api_key
    model = st.session_state.dlg_model
    base_url = st.session_state.dlg_base_url
    router_api_key = st.session_state.dlg_router_api_key
    router_model = st.session_state.dlg_router_model
    openrouter_api_key = st.session_state.dlg_openrouter_api_key
    openrouter_model = st.session_state.dlg_openrouter_model

    if provider == PROVIDER_GEMINI:
        api_key = st.text_input(
            t("api_key"),
            type="password",
            placeholder=t("api_key_ph"),
            key="dlg_api_key",
        )
        model = st.selectbox(t("model"), GEMINI_MODEL_OPTIONS, key="dlg_model")
        st.caption(t("api_key_caption"))
    elif provider == PROVIDER_OPENROUTER:
        openrouter_api_key = st.text_input(
            t("openrouter_api_key"), type="password", placeholder="sk-or-...", key="dlg_openrouter_api_key"
        )
        openrouter_model = st.text_input(
            t("openrouter_model"), help=t("openrouter_hint"), key="dlg_openrouter_model"
        )
        st.caption(t("api_key_caption"))
    elif provider == PROVIDER_ROUTER:
        router_api_key = st.text_input(t("router_api_key"), type="password", key="dlg_router_api_key")
        with st.expander(t("router_config")):
            base_url = st.text_input(
                t("router_base_url"),
                help=t("router_hint"),
                key="dlg_base_url",
            )
            router_model = st.text_input(t("router_model"), key="dlg_router_model")
    else:
        st.info(t("test_rule_ok"))

    with st.expander(t("advanced_settings")):
        top_k = st.slider(t("top_k"), min_value=3, max_value=10, key="dlg_top_k")
        followups = st.checkbox(t("followups"), key="dlg_followups", help=t("followups_help"))

    active_model = (
        model
        if provider == PROVIDER_GEMINI
        else openrouter_model if provider == PROVIDER_OPENROUTER
        else router_model if provider == PROVIDER_ROUTER else "—"
    )

    def save_settings(flash: str) -> None:
        st.session_state.ai_provider = provider
        st.session_state.ai_api_key = api_key
        st.session_state.ai_model = model
        st.session_state.ai_base_url = base_url
        st.session_state.ai_router_api_key = router_api_key
        st.session_state.ai_router_model = router_model
        st.session_state.ai_openrouter_api_key = openrouter_api_key
        st.session_state.ai_openrouter_model = openrouter_model
        st.session_state.ai_top_k = top_k
        st.session_state.ai_followups = followups
        st.session_state.ai_flash = flash
        st.rerun()

    if provider != PROVIDER_RULE and st.button(t("test_and_save"), type="primary", key="dlg_test", width="stretch"):
        with st.spinner(t("testing")):
            if provider == PROVIDER_GEMINI:
                ok, message = agent_module.check_connection("Gemini", api_key, model, "")
            elif provider == PROVIDER_OPENROUTER:
                ok, message = agent_module.check_connection(
                    "OpenAI",
                    openrouter_api_key or _sidebar_openrouter_key(api_key),
                    openrouter_model or OPENROUTER_DEFAULT_MODEL,
                    OPENROUTER_BASE_URL,
                )
            else:
                ok, message = agent_module.check_connection(
                    "OpenAI", router_api_key or api_key, router_model, base_url
                )
        if ok:
            save_settings(t("flash_tested", provider=provider, model=active_model))
        else:
            st.error(t("test_failed", provider=provider))
            st.caption(message.replace("OpenAI-compatible", provider))

    save_label = t("save_settings") if provider == PROVIDER_RULE else t("save_no_test")
    if st.button(save_label, key="dlg_save", width="stretch"):
        save_settings(t("flash_saved", provider=provider))


def _apply_sidebar_api_key() -> None:
    st.session_state.ai_api_key = st.session_state.get("sidebar_api_key", "")


def open_ai_settings() -> None:
    _preload_settings_dialog()
    ai_settings_dialog()


def _sidebar_openrouter_key(key: str) -> str:
    """Pakai key sidebar hanya jika memang key OpenRouter, agar key Gemini tidak terkirim ke sana."""
    return key if str(key).startswith("sk-or-") else ""


def build_llm_config() -> dict:
    choice = st.session_state.get("ai_provider", PROVIDER_GEMINI)
    if choice == PROVIDER_ROUTER:
        return {
            "choice": choice,
            "provider": "OpenAI",
            "api_key": st.session_state.get("ai_router_api_key") or st.session_state.get("ai_api_key", ""),
            "model_name": st.session_state.get("ai_router_model") or ROUTER_DEFAULT_MODEL,
            "base_url": st.session_state.get("ai_base_url", ""),
        }
    if choice == PROVIDER_OPENROUTER:
        return {
            "choice": choice,
            "provider": "OpenAI",
            "api_key": st.session_state.get("ai_openrouter_api_key")
            or _sidebar_openrouter_key(st.session_state.get("ai_api_key", "")),
            "model_name": st.session_state.get("ai_openrouter_model") or OPENROUTER_DEFAULT_MODEL,
            "base_url": OPENROUTER_BASE_URL,
        }
    if choice == PROVIDER_RULE:
        return {
            "choice": choice,
            "provider": "Tanpa LLM (rule-based)",
            "api_key": "",
            "model_name": "",
            "base_url": "",
        }
    return {
        "choice": PROVIDER_GEMINI,
        "provider": "Gemini",
        "api_key": st.session_state.get("ai_api_key", ""),
        "model_name": st.session_state.get("ai_model") or GEMINI_DEFAULT_MODEL,
        "base_url": "",
    }


with st.sidebar:
    st.markdown(f"**{t('nav_pages')}**")
    active_page = st.radio(
        t("nav_pages"),
        PAGE_NAMES,
        format_func=page_label,
        label_visibility="collapsed",
        key="active_page",
    )

    st.divider()
    st.markdown(f"**{t('settings_section')}**")
    st.selectbox(
        t("language_label"),
        ["Indonesia", "English"],
        key="language",
        help=t("language_help"),
    )
    if st.button(
        t("ai_settings"),
        icon=":material/tune:",
        width="stretch",
        key="sidebar_ai_settings",
    ):
        open_ai_settings()

    st.session_state["sidebar_api_key"] = st.session_state.get("ai_api_key", "")
    st.text_input(
        t("api_key"),
        type="password",
        key="sidebar_api_key",
        placeholder=t("api_key_ph"),
        help=t("sidebar_api_help"),
        on_change=_apply_sidebar_api_key,
    )
    if st.button(t("test_conn"), type="secondary", width="stretch", key="sidebar_test_conn"):
        config = build_llm_config()
        if config["provider"] not in ("Gemini", "OpenAI"):
            st.toast(t("test_rule_ok"))
        elif not config["api_key"]:
            st.toast(t("api_key_caption"))
        else:
            ok, message = agent_module.check_connection(
                config["provider"], config["api_key"], config["model_name"], config["base_url"]
            )
            if ok:
                st.toast(t("test_conn_success"))
            else:
                st.error(message)

    _sidebar_config = build_llm_config()
    _sidebar_model = _sidebar_config["model_name"] if _sidebar_config["api_key"] else ""
    st.caption(
        t("active_engine", provider=_sidebar_config["choice"], model=_sidebar_model)
        if _sidebar_model
        else t("status_rule")
    )

    st.divider()
    st.toggle(t("dark_mode"), key="theme_dark", help=t("dark_mode_help"))

LLM_CONFIG = build_llm_config()
if st.session_state.get("ai_flash"):
    st.toast(st.session_state.pop("ai_flash"), icon=":material/check_circle:")
provider = LLM_CONFIG["provider"]
api_key = LLM_CONFIG["api_key"]
model_name = LLM_CONFIG["model_name"]
base_url = LLM_CONFIG["base_url"]
top_k = int(st.session_state.get("ai_top_k", 5))
include_followups = bool(st.session_state.get("ai_followups", True))

def show_engine_status() -> None:
    choice = LLM_CONFIG["choice"]
    if choice == PROVIDER_RULE:
        st.info(t("status_rule"))
    elif not LLM_CONFIG["api_key"]:
        st.warning(t("status_no_key", provider=choice))
    else:
        st.success(t("status_llm", provider=choice, model=LLM_CONFIG["model_name"]))


def ask_agent(question: str, history: list[dict] | None = None) -> dict:
    movie_agent = agent_module.MovieAgent(
        df=df,
        embeddings=embeddings,
        embed_model=encoder,
        provider=provider,
        api_key=api_key,
        model_name=model_name,
        base_url=base_url,
        top_k=top_k,
        include_followups=include_followups,
    )
    result = movie_agent.ask(question, history=history)
    choice = LLM_CONFIG["choice"]
    method = f"LLM API ({choice})" if result.method == "LLM API" else result.method
    return {
        "answer": result.answer.replace("OpenAI gagal dipanggil", f"{choice} gagal dipanggil"),
        "method": method,
        "model_used": result.model_used,
        "trace": result.trace,
        "suggestions": result.suggestions,
        "engine": result.engine,
    }


if active_page == "RAG Chat":
    if st.session_state.pop("clear_chat_input", False):
        st.session_state.chat_question = ""

    with st.container(key="chat_header"):
        section_header(t("chat_title"), t("chat_guide"))
    show_engine_status()

    if "messages" not in st.session_state:
        st.session_state.messages = []
    session_cols = st.columns([4, 1])
    session_cols[0].caption(t("session_memory", n=len(st.session_state.messages)))
    if session_cols[1].button(
        t("new_session"), icon=":material/add_comment:", key="new_chat_session", width="stretch"
    ):
        st.session_state.messages = []
        st.session_state.pop("pending_question", None)
        st.toast(t("new_session_done"))
        st.rerun()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    suggestions = [
        t("suggestion_0"),
        t("suggestion_1"),
        t("suggestion_2"),
        t("suggestion_3"),
    ]

    if not st.session_state.messages:
        st.caption(t("chat_empty"))
        suggestion_cols = st.columns(2)
        for index, suggestion in enumerate(suggestions):
            if suggestion_cols[index % 2].button(suggestion, key=f"suggestion_{index}", width="stretch"):
                st.session_state.pending_question = suggestion

    def render_followups(items: list[str], prefix: str) -> None:
        if not include_followups or not items:
            return
        st.caption(t("chat_continue"))
        columns = st.columns(2)
        for index, item in enumerate(items[:3]):
            if columns[index % 2].button(item, key=f"{prefix}_{index}", width="stretch"):
                st.session_state.pending_question = item

    def transparency_caption(response: dict) -> None:
        method = response.get("method") or "Rule-based"
        model_used = response.get("model_used") or "None (Rule-based fallback)"
        st.caption(f"{t('source_label')}: {method} | {t('model')}: `{model_used}`")

    def render_message(message: dict, index: int, show_followups: bool) -> None:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                transparency_caption(message)
                if message.get("trace"):
                    with st.expander(f"{t('tool_trace')} · {message.get('engine', 'rule-based')}"):
                        st.dataframe(
                            pd.DataFrame(message["trace"])[["tool", "args", "result"]],
                            width="stretch",
                            hide_index=True,
                        )
            if show_followups:
                render_followups(message.get("suggestions") or [], f"hist_{index}")

    last_assistant = max(
        (index for index, message in enumerate(st.session_state.messages) if message["role"] == "assistant"),
        default=-1,
    )
    for index, message in enumerate(st.session_state.messages):
        render_message(message, index, index == last_assistant)

    # --- Kotak Input Chat (sticky di bawah, native Streamlit) ---
    prompt = st.chat_input("Ketik pertanyaan tentang film, misal: 'film horor tahun 2000-2010'")
    prompt = prompt or st.session_state.pop("pending_question", None)
    
    if prompt and prompt.strip():
        question = prompt.strip()
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner(t("analyzing")):
                history = [
                    {"role": m["role"], "content": m["content"]}
                    for m in st.session_state.messages[:-1]
                ]
                response = ask_agent(question, history)
            st.markdown(response["answer"])
            transparency_caption(response)
            if response["trace"]:
                with st.expander(f"{t('tool_trace')} · {response.get('engine', 'rule-based')}"):
                    st.dataframe(
                        pd.DataFrame(response["trace"])[["tool", "args", "result"]],
                        width="stretch",
                        hide_index=True,
                    )
            render_followups(response["suggestions"], f"hist_{len(st.session_state.messages)}")
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": response["answer"],
                "trace": response["trace"],
                "engine": response["engine"],
                "suggestions": response["suggestions"],
                "method": response["method"],
                "model_used": response["model_used"],
            }
        )
        st.rerun()

if active_page == "Cari Film":
    section_header(t("search_title"), t("search_guide"))
    search_col, limit_col = st.columns([4, 1])
    query = search_col.text_input(
        t("search_label"),
        placeholder=t("search_ph"),
        label_visibility="collapsed",
        key="search_query",
    )
    limit = limit_col.number_input(
        t("max_results"), min_value=1, max_value=50, value=10, step=1, key="search_limit"
    )
    if query:
        results = df[df["title_lower"].str.contains(re.escape(query.lower()), na=False)]
        results = results.sort_values(["popularity", "vote_count"], ascending=False).head(int(limit))
        st.caption(t("search_found", n=len(results), q=query))
        render_cards(results)
    else:
        st.caption(t("search_empty_hint"))

if active_page == "Film Mirip":
    section_header(t("similar_title"), t("similar_guide"))
    select_col, k_col = st.columns([3, 1])
    reference = select_col.selectbox(t("reference_movie"), title_options, index=0, key="similar_reference")
    similar_k = k_col.slider(t("amount"), min_value=3, max_value=10, value=5)
    st.caption(t("similar_caption"))
    similar = utils.similar_movies(reference, df, embeddings, encoder, similar_k)
    render_cards(similar, show_score=True)

if active_page == "Bandingkan Budget":
    section_header(t("budget_title"), t("budget_guide"))
    left_title, right_title = st.columns(2)
    first_title = left_title.selectbox(
        t("first_movie"),
        title_options,
        index=title_options.index("Avatar") if "Avatar" in title_options else 0,
        key="budget_first",
    )
    second_title = right_title.selectbox(
        t("second_movie"),
        title_options,
        index=title_options.index("Titanic") if "Titanic" in title_options else min(1, len(title_options) - 1),
        key="budget_second",
    )
    first = financials(first_title, df)
    second = financials(second_title, df)

    if first and second:
        columns = st.columns(2)
        for column, movie in zip(columns, [first, second]):
            with column:
                st.markdown(f"**{movie['title']}** ({movie['year']})")
                budget_str = utils.format_currency(movie["budget"]) if movie["budget"] > 0 else "Data tidak tersedia"
                revenue_str = utils.format_currency(movie["revenue"]) if movie["revenue"] > 0 else "Data tidak tersedia"
                st.metric(t("budget"), budget_str)
                st.metric(t("revenue"), revenue_str)
                roi_str = f"{movie['roi']:.2f}x" if movie["roi"] else "—"
                st.metric(t("roi"), roi_str)

        chart = pd.DataFrame(
            {
                "Film": [first["title"], second["title"]],
                "Budget": [first["budget"], second["budget"]],
                "Revenue": [first["revenue"], second["revenue"]],
            }
        ).set_index("Film")
        st.bar_chart(chart, height=320)

        # Penjelasan: hanya membandingkan nilai yang datanya tersedia
        def teks(id_text, en_text):
            return en_text if LANG == "en" else id_text

        def uang(value):
            # "$" di-escape supaya Streamlit tidak membacanya sebagai rumus
            return utils.format_currency(value).replace("$", "\\$")

        pair = [first, second]
        st.markdown(f"#### {teks('Arti perbandingan ini', 'What this comparison means')}")

        for key, label in (("budget", "Budget"), ("revenue", "Revenue")):
            missing = [m["title"] for m in pair if m[key] <= 0]
            if missing:
                names = ", ".join(dict.fromkeys(missing))
                st.write(teks(
                    f"{label} {names} tidak tersedia di dataset, jadi {label.lower()} tidak dibandingkan.",
                    f"{label} for {names} is not available, so {label.lower()} is not compared.",
                ))
            elif first[key] == second[key]:
                st.write(teks(f"{label} keduanya sama.", f"Both have the same {label.lower()}."))
            else:
                top = max(pair, key=lambda m: m[key])
                diff = uang(abs(first[key] - second[key]))
                st.write(teks(
                    f"{label} **{top['title']}** lebih besar, selisihnya {diff}.",
                    f"**{top['title']}** has the larger {label.lower()}, by {diff}.",
                ))

        suspicious = [m["title"] for m in pair if 0 < m["budget"] < 1000]
        for title in dict.fromkeys(suspicious):
            st.warning(teks(
                f"Budget {title} di bawah 1.000 USD. Datanya kemungkinan keliru, sehingga ROI tidak bisa dipercaya.",
                f"The budget of {title} is under 1,000 USD. It is probably wrong, so ROI cannot be trusted.",
            ))

        if not suspicious and all(m["budget"] > 0 and m["revenue"] > 0 for m in pair):
            roi_first = first["revenue"] / first["budget"]
            roi_second = second["revenue"] / second["budget"]
            if abs(roi_first - roi_second) < 0.005:
                st.write(teks(f"ROI keduanya hampir sama ({roi_first:.2f}x).", f"Both have about the same ROI ({roi_first:.2f}x)."))
            else:
                best, value = (first, roi_first) if roi_first > roi_second else (second, roi_second)
                st.write(teks(
                    f"ROI **{best['title']}** lebih tinggi: setiap 1 USD budget menghasilkan sekitar {value:.2f} USD pendapatan kotor.",
                    f"**{best['title']}** has the higher ROI: each 1 USD of budget brought in about {value:.2f} USD of gross revenue.",
                ))

        st.caption(t("roi_short"))

if active_page == "Genre & Tahun":
    section_header(t("genre_title"), t("genre_guide"))
    filter_cols = st.columns([2, 2, 1, 1])
    selected_genres = filter_cols[0].multiselect(
        t("genre"), genres, default=["Action"] if "Action" in genres else [], key="genre_filter"
    )
    mode = filter_cols[1].radio(
        t("genre_mode"),
        ["Salah satu", "Semua"],
        format_func=lambda value: t("genre_all") if value == "Semua" else t("genre_any"),
        horizontal=True,
    )
    min_rating = filter_cols[2].slider(t("min_rating"), 0.0, 10.0, 6.0, 0.1)
    max_rows = filter_cols[3].number_input(t("max_rows"), min_value=10, max_value=200, value=50, step=10)

    min_year = int(df["release_year"].min()) if df["release_year"].notna().any() else 1900
    max_year = int(df["release_year"].max()) if df["release_year"].notna().any() else 2024
    year_range = st.slider(t("year_range"), min_year, max_year, (max(min_year, 1990), max_year))

    filtered = df[df["release_year"].between(year_range[0], year_range[1]) & (df["vote_average"] >= min_rating)]
    if selected_genres:
        if mode == "Semua":
            mask = filtered["genres_list"].apply(lambda items: all(genre in items for genre in selected_genres))
        else:
            mask = filtered["genres_list"].apply(lambda items: any(genre in items for genre in selected_genres))
        filtered = filtered[mask]

    filtered = filtered.sort_values(["vote_average", "vote_count"], ascending=False).head(int(max_rows))
    st.caption(t("filter_count", n=len(filtered)))
    st.dataframe(table_view(filtered), width="stretch", hide_index=True, height=420)
    st.download_button(
        t("download_csv"),
        data=table_view(filtered).to_csv(index=False).encode("utf-8"),
        file_name="hasil_filter_film.csv",
        mime="text/csv",
    )

if active_page == "Prediksi Revenue":
    section_header(t("predict_title"), t("predict_guide"))
    model_options = [item["model"] for item in training_log] or utils.TRAINING_MODELS
    model_default = utils.best_model_name()
    model_options = sorted(model_options, key=lambda name: name != model_default)

    if training_log:
        metric_frame = pd.DataFrame(training_log)[["model", "rmse", "mae", "r2"]]
        metric_frame.columns = ["Model", "RMSE", "MAE", "R²"]
        st.dataframe(metric_frame, width="stretch", hide_index=True)
        st.caption(
            "MAE is the average gap between predicted and actual revenue. RMSE is similar but penalizes large errors more. Lower is better for both. R² closer to 1 is better."
            if LANG == "en" else
            "MAE adalah rata-rata selisih antara prediksi dan revenue asli. RMSE mirip, tetapi lebih menghukum kesalahan besar. Keduanya makin kecil makin baik. R² makin dekat 1 makin baik."
        )

    with st.expander("How to fill in the inputs" if LANG == "en" else "Cara mengisi input"):
        st.markdown(
            "- **Budget**: production cost in USD.\n- **Runtime**: length in minutes.\n- **Popularity**: popularity score from the dataset.\n- **Rating**: average user score, 0 to 10.\n- **Vote count**: number of votes.\n- **Genre, year**: main genre and release year. Years from 2020 are treated as the 2010s."
            if LANG == "en" else
            "- **Budget**: biaya produksi dalam USD.\n- **Runtime**: durasi dalam menit.\n- **Popularity**: skor popularitas dari dataset.\n- **Rating**: rata-rata nilai penonton, 0 sampai 10.\n- **Vote count**: jumlah penilai.\n- **Genre, tahun**: genre utama dan tahun rilis. Tahun 2020 ke atas diperlakukan sebagai dekade 2010."
        )

    with st.form("prediction_form"):
        row_one = st.columns(4)
        budget = row_one[0].number_input(t("budget_usd"), min_value=0, value=50_000_000, step=1_000_000, format="%d")
        runtime = row_one[1].number_input(t("runtime_min"), min_value=1, max_value=400, value=110)
        popularity = row_one[2].number_input(t("popularity"), min_value=0.0, value=50.0, step=1.0)
        vote_average = row_one[3].number_input(t("rating"), min_value=0.0, max_value=10.0, value=6.5, step=0.1)

        row_two = st.columns(4)
        vote_count = row_two[0].number_input(t("vote_count"), min_value=0, value=2500, step=100)
        main_genre = row_two[1].selectbox(t("main_genre"), genres, index=0)
        release_year = row_two[2].number_input(
            t("release_year"), min_value=1910, max_value=2024, value=2015, step=1
        )
        selected_model = row_two[3].selectbox(t("model"), model_options)
        submitted = st.form_submit_button(t("predict_button"), type="primary", key="predict_submit")

    if submitted:
        payload = {
            "budget": budget,
            "runtime": runtime,
            "popularity": popularity,
            "vote_average": vote_average,
            "vote_count": vote_count,
            "main_genre": main_genre,
            "release_year": release_year,
        }
        predictions = {}
        for name in utils.TRAINING_MODELS:
            try:
                predictions[name] = utils.predict_revenue(payload, name)
            except Exception as e:
                st.warning(f"Prediksi {name} gagal: {e}")
                predictions[name] = None

        chosen_val = predictions.get(selected_model)
        if chosen_val is None:
            st.error(t("predict_failed", e=selected_model))
        else:
            english = LANG == "en"
            budget_val = float(budget)

            def uang(value):
                return utils.format_currency(value).replace("$", "\\$")

            money = uang(chosen_val)

            st.markdown("### " + ("What this result means" if english else "Arti hasil ini"))
            if budget_val > 0:
                ratio = chosen_val / budget_val
                st.info(
                    f"With a budget of {uang(budget_val)}, {selected_model} estimates revenue of about {money}, or {ratio:.2f} times the budget."
                    if english else
                    f"Dengan budget {uang(budget_val)}, model {selected_model} memperkirakan revenue sekitar {money}, atau {ratio:.2f} kali budget."
                )
            else:
                st.info(f"Estimated revenue: {money}." if english else f"Perkiraan revenue: {money}.")

            mae = next((m.get("mae") for m in training_log if m.get("model") == selected_model), None)
            if mae:
                st.write(
                    f"On test data, this model missed by about {uang(mae)} on average. Treat the result as a rough estimate."
                    if english else
                    f"Pada data uji, prediksi model ini rata-rata meleset sekitar {uang(mae)}. Anggap hasilnya perkiraan kasar."
                )
                if mae > chosen_val:
                    st.warning(
                        "The average error is larger than this estimate, so it is not reliable."
                        if english else
                        "Rata-rata kesalahan model lebih besar daripada prediksinya, jadi angka ini kurang bisa diandalkan."
                    )
            if 0 < budget_val < 1000:
                st.warning("This budget is unrealistically small." if english else "Budget yang dimasukkan terlalu kecil untuk ukuran produksi film.")

            st.caption(
                "Gross revenue, not profit: marketing and theater shares are not deducted. Popularity, rating and vote count only exist after release, so this is not a pre-release forecast."
                if english else
                "Ini pendapatan kotor, bukan laba: biaya pemasaran dan bagian bioskop belum dikurangi. Popularity, rating, dan vote count baru ada setelah film rilis, jadi ini bukan ramalan sebelum rilis."
            )

            metric_cols = st.columns(3)
            metric_cols[0].metric(t("predict_revenue"), utils.format_currency(chosen_val))
            metric_cols[1].metric(t("budget"), utils.format_currency(budget_val))
            roi = chosen_val / budget_val if budget_val > 0 else None
            metric_cols[2].metric(t("predict_roi"), f"{roi:.2f}x" if roi else "—")
            chart = pd.DataFrame(
                {"Model": [n for n in predictions if predictions[n] is not None], "Revenue": [p for p in predictions.values() if p is not None]}
            )
            if not chart.empty:
                st.bar_chart(chart.set_index("Model"), height=300)
                st.caption(
                    f"Same input, four models: estimates range from {uang(chart['Revenue'].min())} to {uang(chart['Revenue'].max())}. A wide gap means the models disagree."
                    if LANG == "en" else
                    f"Input yang sama pada empat model menghasilkan {uang(chart['Revenue'].min())} sampai {uang(chart['Revenue'].max())}. Jarak yang lebar berarti model tidak sepakat."
                )

if active_page == "EDA Dashboard":
    st.markdown(
        f"""
<div class="hero">
  <h1>Movie RAG Agent</h1>
  <p>{t('hero_desc')}</p>
</div>
""",
        unsafe_allow_html=True,
    )
    with_budget = int(((df["budget"] > 0) & (df["revenue"] > 0)).sum())
    stat_cols = st.columns(4)
    stat_cols[0].metric(t("stat_total"), f"{len(df):,}".replace(",", "."))
    stat_cols[1].metric(t("stat_with_budget"), f"{with_budget:,}".replace(",", "."))
    stat_cols[2].metric(t("stat_genres"), len(genres))
    stat_cols[3].metric(t("stat_rating"), f"{df['vote_average'].mean():.2f}")

    section_header(t("eda_title"), t("eda_guide"))
    images = sorted(utils.EDA_IMAGE_DIR.glob("*.png"))
    tables = sorted(utils.EDA_TABLE_DIR.glob("*.csv"))
    json_files = sorted(utils.EDA_TABLE_DIR.glob("*.json"))

    image_names = [path.name for path in images]
    table_names = [path.name for path in tables]
    json_names = [path.name for path in json_files]

    if image_names:
        chosen_image = st.selectbox(t("eda_image"), image_names, key="eda_image")
        st.image(str(utils.EDA_IMAGE_DIR / chosen_image), width="stretch")
    else:
        st.info(t("no_eda_image"))

    column_left, column_right = st.columns(2)
    with column_left:
        if table_names:
            chosen_table = st.selectbox(t("eda_table"), table_names, key="eda_table")
            table_path = utils.EDA_TABLE_DIR / chosen_table
            try:
                table = pd.read_csv(table_path)
            except UnicodeDecodeError:
                table = pd.read_csv(table_path, encoding="latin-1")
            st.dataframe(table, width="stretch", hide_index=True, height=340)
            st.download_button(
                t("download_table"),
                data=table.to_csv(index=False).encode("utf-8"),
                file_name=chosen_table,
                mime="text/csv",
            )
        else:
            st.info(t("no_table"))

    with column_right:
        if json_names:
            chosen_json = st.selectbox(t("eda_json"), json_names, key="eda_json")
            with open(utils.EDA_TABLE_DIR / chosen_json, encoding="utf-8") as handle:
                st.json(json.load(handle))
        else:
            st.info(t("no_json"))