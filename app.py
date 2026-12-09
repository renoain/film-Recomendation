from __future__ import annotations

import html
import json
import re

import numpy as np
import pandas as pd
import streamlit as st

import agent as agent_module
import utils

st.set_page_config(
    page_title="Movie RAG Agent",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
.stApp {
    background:
        radial-gradient(1100px 520px at 12% -8%, rgba(242, 181, 68, 0.13), transparent 60%),
        radial-gradient(900px 500px at 95% 0%, rgba(96, 165, 250, 0.10), transparent 55%),
        #0b0e14;
}
.block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1220px;}
.hero {padding: .4rem 0 1.2rem 0;}
.hero .eyebrow {
    color: #f2b544; letter-spacing: .18em; text-transform: uppercase;
    font-size: .72rem; font-weight: 700; margin-bottom: .5rem;
}
.hero h1 {
    font-size: clamp(2.1rem, 4vw, 3.3rem); line-height: 1.05; margin: 0 0 .6rem 0;
    font-weight: 800; letter-spacing: -.03em;
    background: linear-gradient(100deg, #ffffff 20%, #f2b544 55%, #f97316 80%, #ffffff 100%);
    background-size: 220% auto;
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    animation: gradientShift 9s ease-in-out infinite;
}
.hero p {color: #9ca3af; max-width: 760px; font-size: 1rem; line-height: 1.6; margin: 0;}
.movie-card {
    border: 1px solid rgba(255, 255, 255, 0.08);
    background: linear-gradient(180deg, rgba(255,255,255,.045), rgba(255,255,255,.018));
    border-radius: 16px; padding: 16px 18px; margin-bottom: 12px;
    animation: fadeUp .45s ease both;
    transition: transform .25s ease, border-color .25s ease, box-shadow .25s ease;
}
.movie-card:hover {
    transform: translateY(-3px);
    border-color: rgba(242, 181, 68, .32);
    box-shadow: 0 14px 34px rgba(0, 0, 0, .32);
}
.movie-head {display: flex; justify-content: space-between; gap: 12px; align-items: baseline;}
.movie-title {font-weight: 650; font-size: 1.03rem; color: #f5f5f4;}
.movie-year {color: #f2b544; font-size: .86rem; font-variant-numeric: tabular-nums; white-space: nowrap;}
.movie-meta {color: #9ca3af; font-size: .82rem; margin: .35rem 0 .55rem 0;}
.movie-overview {color: #d1d5db; font-size: .9rem; line-height: 1.55; margin: 0;}
.score-pill {
    display: inline-block; margin-top: .6rem; padding: .18rem .55rem; border-radius: 999px;
    background: rgba(242, 181, 68, .12); color: #f2b544; font-size: .75rem; font-weight: 600;
}
.section-title {
    font-size: 1.1rem; font-weight: 700; margin: .2rem 0 .8rem 0;
    padding-left: .7rem; border-left: 3px solid #f2b544;
    animation: fadeUp .3s ease both;
}
.st-key-active_page {margin: .1rem 0 .9rem 0;}
.st-key-active_page button {
    border-radius: 999px; transition: transform .2s ease, background .2s ease;
}
.st-key-active_page button:hover {transform: translateY(-1px);}
[data-testid="stMetric"] {
    background: rgba(255,255,255,.028); border: 1px solid rgba(255,255,255,.07);
    border-radius: 14px; padding: 12px 14px;
    transition: transform .25s ease, border-color .25s ease;
}
[data-testid="stMetric"]:hover {transform: translateY(-2px); border-color: rgba(242, 181, 68, .25);}
[data-testid="stMetricValue"] {font-size: 1.45rem;}
div[data-testid="stSidebar"] {background: #0e1219; border-right: 1px solid rgba(255,255,255,.06);}
.st-key-open_guide {
    position: fixed; right: 24px; bottom: 24px; z-index: 99999;
}
.st-key-open_guide button {
    border-radius: 999px; padding: .55rem 1.05rem;
    background: #121722; color: #f2b544;
    border: 1px solid rgba(242, 181, 68, .38);
    box-shadow: 0 12px 32px rgba(0, 0, 0, .4);
    transition: transform .2s ease, box-shadow .2s ease;
}
.st-key-open_guide button:hover {
    transform: translateY(-2px);
    box-shadow: 0 16px 38px rgba(242, 181, 68, .18);
}
div[role="dialog"] {
    border: 1px solid rgba(242, 181, 68, .22);
    background: #0e1219;
    animation: fadeUp .3s ease both;
}
@keyframes fadeUp {
    from {opacity: 0; transform: translateY(8px);}
    to {opacity: 1; transform: translateY(0);}
}
@keyframes gradientShift {
    0% {background-position: 0% center;}
    50% {background-position: 100% center;}
    100% {background-position: 0% center;}
}
.screen-map {
    display: flex; gap: 10px; margin: .4rem 0 1rem 0;
    padding: 10px; border-radius: 14px;
    background: rgba(255,255,255,.025); border: 1px solid rgba(255,255,255,.07);
}
.map-main {flex: 1; display: flex; flex-direction: column; gap: 8px;}
.map-box {
    border: 1px dashed rgba(255,255,255,.16); border-radius: 10px;
    padding: 10px 12px; color: #9ca3af; transition: all .25s ease;
}
.map-box span {display: block; font-weight: 650; font-size: .82rem; color: #d1d5db;}
.map-box small {display: block; font-size: .7rem; margin-top: 2px;}
.map-sidebar {flex: 0 0 27%;}
.map-box.active {
    border-color: #f2b544; background: rgba(242, 181, 68, .12);
    color: #f2b544; box-shadow: 0 0 0 3px rgba(242, 181, 68, .08);
}
.map-box.active span {color: #f2b544;}
.tour-banner {
    display: flex; gap: 14px; align-items: flex-start;
    margin: .4rem 0 .7rem 0; padding: 14px 16px; border-radius: 14px;
    background: linear-gradient(100deg, rgba(242,181,68,.14), rgba(255,255,255,.03));
    border: 1px solid rgba(242,181,68,.35);
    animation: fadeUp .3s ease both;
}
.tour-badge {
    flex: 0 0 auto; padding: .25rem .6rem; border-radius: 999px;
    background: #f2b544; color: #0b0e14; font-size: .72rem; font-weight: 800;
}
.tour-title {font-weight: 700; color: #f5f5f4; margin-bottom: 3px;}
.tour-text {color: #cbd5e1; font-size: .85rem; line-height: 1.5;}
@keyframes tourPulse {
    0%, 100% {box-shadow: 0 0 0 0 rgba(242, 181, 68, .0);}
    50% {box-shadow: 0 0 0 8px rgba(242, 181, 68, .16);}
}
@media (max-width: 700px) {
    .screen-map {flex-direction: column;}
    .map-sidebar {flex: 1;}
    .tour-banner {flex-direction: column;}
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
        "location": "Sidebar kiri, bagian Pengaturan LLM dan Retrieval.",
        "action": "Klik dropdown Provider. Jika memilih Gemini atau OpenAI, isi kolom API key yang muncul. Atur Top-K lewat slider di bagian Retrieval.",
        "expect": "Status encoder dan pengaturan retrieval berubah. Tanpa API key, mode rule-based tetap aktif.",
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
        "location": "Left sidebar, under LLM Settings and Retrieval.",
        "action": "Click the Provider dropdown. If you pick Gemini or OpenAI, fill in the API key field that appears. Adjust Top-K with the slider under Retrieval.",
        "expect": "The encoder status and retrieval settings change. Without an API key, rule-based mode stays active.",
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
            f".st-key-{target} {{ outline: 2px solid #f2b544; outline-offset: 4px; "
            "border-radius: 12px; animation: tourPulse 1.8s ease-in-out infinite; }}"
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
    title_col, guide_col = st.columns([6, 1], vertical_alignment="center")
    title_col.markdown(f'<div class="section-title">{html.escape(title)}</div>', unsafe_allow_html=True)
    with guide_col.popover("Panduan", icon=":material/help:", width="stretch"):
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

LANGUAGE_OPTIONS = ["Indonesia", "English"]
selected_language = st.sidebar.radio(
    "Language / Bahasa",
    LANGUAGE_OPTIONS,
    index=0 if st.session_state.get("language") != "English" else 1,
    key="language",
)
LANG = "en" if selected_language == "English" else "id"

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
    "guide_closed_toast": {"id": "Panduan ditutup. Buka lagi lewat tombol Panduan di kanan bawah.", "en": "Guide closed. Reopen it with the Guide button at the bottom right."},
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
    "map_sidebar_sub": {"id": "LLM · Top-K · Panduan", "en": "LLM · Top-K · Guide"},
    "map_nav": {"id": "Navigasi halaman", "en": "Page navigation"},
    "map_nav_sub": {"id": "RAG Chat · Cari Film · Film Mirip · ...", "en": "RAG Chat · Search Movies · Similar Movies · ..."},
    "map_content": {"id": "Area konten", "en": "Content area"},
    "map_content_sub": {"id": "Form, tombol, dan hasil halaman aktif", "en": "Forms, buttons, and results of the active page"},
    "tour_step_badge": {"id": "Langkah {n}/{total}", "en": "Step {n}/{total}"},
    "tour_location": {"id": "Lokasi:", "en": "Location:"},
    "tour_do": {"id": "Lakukan:", "en": "Do:"},
    "llm_settings": {"id": "Pengaturan LLM", "en": "LLM Settings"},
    "llm_caption": {"id": "Atur model LLM dan metode retrieval di bawah ini.", "en": "Configure the LLM model and retrieval method below."},
    "provider": {"id": "Provider", "en": "Provider"},
    "without_llm": {"id": "Tanpa LLM (rule-based)", "en": "Without LLM (rule-based)"},
    "provider_help": {"id": "Mode rule-based tetap menjawab lewat pencarian dan tool lokal tanpa API key.", "en": "Rule-based mode still answers via search and local tools without an API key."},
    "api_key": {"id": "API key", "en": "API key"},
    "api_key_ph": {"id": "Masukkan API key kamu", "en": "Enter your API key"},
    "api_key_caption": {"id": "API key hanya dipakai selama sesi ini dan tidak disimpan.", "en": "The API key is only used for this session and is not stored."},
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
    "chat_title": {"id": "Tanya Movie Agent", "en": "Ask the Movie Agent"},
    "chat_guide": {
        "id": "Ketik pertanyaan bebas, atau klik salah satu contoh.\n\n- Jawaban menyertakan alasan, bukan hanya daftar judul.\n- Klik tombol pertanyaan lanjutan untuk memperdalam topik.\n- Buka **Jejak tool** untuk melihat proses retrieval.\n- API key di sidebar hanya diperlukan untuk mode Gemini/OpenAI.",
        "en": "Type any question, or click one of the examples.\n\n- Answers include reasoning, not just a list of titles.\n- Click follow-up buttons to go deeper on a topic.\n- Open **Tool trace** to see the retrieval process.\n- The API key in the sidebar is only needed for Gemini/OpenAI mode.",
    },
    "chat_empty": {"id": "Belum ada percakapan. Coba salah satu contoh berikut.", "en": "No conversation yet. Try one of the examples below."},
    "chat_continue": {"id": "Lanjutkan percakapan", "en": "Continue the conversation"},
    "tool_trace": {"id": "Jejak tool", "en": "Tool trace"},
    "question_label": {"id": "Pertanyaan", "en": "Question"},
    "question_ph": {"id": "Contoh: film horor tahun 2000-2010 dengan rating di atas 7", "en": "Example: horror movies from 2000-2010 with a rating above 7"},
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
        "id": "Pilih film acuan dari daftar 800 film terpopuler.\n\n- Kemiripan memakai embedding overview, genre, dan tagline.\n- Persentase tinggi berarti kontennya dekat, bukan jaminan kualitas.\n- Naikkan jumlah rekomendasi untuk melihat lebih banyak kandidat.",
        "en": "Pick a reference movie from the 800 most popular titles.\n\n- Similarity uses overview, genre, and tagline embeddings.\n- A high percentage means close content, not a quality guarantee.\n- Increase the number of recommendations to see more candidates.",
    },
    "reference_movie": {"id": "Film acuan", "en": "Reference movie"},
    "amount": {"id": "Jumlah", "en": "Amount"},
    "similar_caption": {"id": "Kemiripan dihitung dari embedding konten (overview + genre + tagline).", "en": "Similarity is computed from content embeddings (overview + genre + tagline)."},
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
        "id": "Isi fitur film, lalu klik **Prediksi revenue**.\n\n- Empat model dijalankan untuk perbandingan.\n- Model terbaik dipilih dari metrik R² pada log training.\n- Encoder genre pada artefak hanya mengenali satu kategori, jadi genre belum memengaruhi hasil.",
        "en": "Fill in the movie features, then click **Predict revenue**.\n\n- Four models run for comparison.\n- The best model is chosen by R² in the training log.\n- The genre encoder in the artifact only recognizes one category, so genre does not affect the result yet.",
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
    "predict_note": {"id": "Catatan: encoder genre pada artefak hanya mengenali satu kategori, sehingga genre belum memengaruhi prediksi.", "en": "Note: the genre encoder in the artifact only recognizes one category, so genre does not affect the prediction yet."},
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
        "RAG Chat": "RAG Chat",
        "Cari Film": "Cari Film",
        "Film Mirip": "Film Mirip",
        "Bandingkan Budget": "Bandingkan Budget",
        "Genre & Tahun": "Genre & Tahun",
        "Plot Q&A": "Plot Q&A",
        "Prediksi Revenue": "Prediksi Revenue",
        "EDA Dashboard": "EDA Dashboard",
    },
    "en": {
        "RAG Chat": "RAG Chat",
        "Cari Film": "Search Movies",
        "Film Mirip": "Similar Movies",
        "Bandingkan Budget": "Compare Budget",
        "Genre & Tahun": "Genre & Year",
        "Plot Q&A": "Plot Q&A",
        "Prediksi Revenue": "Revenue Prediction",
        "EDA Dashboard": "EDA Dashboard",
    },
}


def page_label(name: str) -> str:
    return PAGE_LABELS[LANG].get(name, name)


st.markdown(
    f"""
<div class="hero">
  <div class="eyebrow">TMDB · Retrieval-Augmented Generation</div>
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

if "guide_open" not in st.session_state:
    st.session_state.guide_open = True
    st.session_state.guide_step = 0
if "tour_active" not in st.session_state:
    st.session_state.tour_active = False
    st.session_state.tour_step = 0
if "active_page" not in st.session_state:
    st.session_state.active_page = "RAG Chat"

if st.button(t("guide"), key="open_guide", icon=":material/menu_book:", help=t("guide_help")):
    st.session_state.guide_open = True
    st.session_state.guide_step = 0
    st.session_state.tour_active = False

with st.sidebar:
    st.markdown(f"### {t('llm_settings')}")
    st.caption(t("llm_caption"))
    provider = st.selectbox(
        t("provider"),
        ["Tanpa LLM (rule-based)", "Gemini", "OpenAI"],
        format_func=lambda value: t("without_llm") if value == "Tanpa LLM (rule-based)" else value,
        key="provider",
        help=t("provider_help"),
    )
    api_key = ""
    model_name = ""
    if provider != "Tanpa LLM (rule-based)":
        api_key = st.text_input(
            t("api_key"), type="password", placeholder=t("api_key_ph"), key="api_key"
        )
        default_model = "gemini-2.0-flash" if provider == "Gemini" else "gpt-4o-mini"
        model_name = st.text_input(t("model"), value=default_model, key="model_name")
        st.caption(t("api_key_caption"))

    st.divider()
    st.markdown(f"### {t('retrieval')}")
    top_k = st.slider(t("top_k"), min_value=3, max_value=10, value=5, key="top_k")
    include_followups = st.checkbox(
        t("followups"),
        value=True,
        key="followups",
        help=t("followups_help"),
    )
    if encoder is None:
        st.caption(t("encoder_fallback"))
    else:
        st.caption(t("embedding", count=f"{embeddings.shape[0]:,}".replace(",", "."), dim=embeddings.shape[1]))

    st.divider()
    st.markdown(f"### {t('kb_status')}")
    st.caption(f"Dataset: `{utils.MOVIES_CSV.name}`")
    st.caption(f"Vector store: `rag_kb/chroma_movies`")
    st.caption(f"Metadata: `rag_kb/movies.db`")
    if encoder is None:
        st.caption(t("install_st"))

    st.divider()
    if st.button(t("guide"), width="stretch", icon=":material/menu_book:", key="sidebar_guide"):
        st.session_state.guide_open = True
        st.session_state.guide_step = 0
        st.session_state.tour_active = False

if st.session_state.get("guide_open"):
    render_guide()
elif st.session_state.get("tour_active"):
    render_tour()

if st.session_state.pop("guide_toast", False):
    st.toast(t("guide_closed_toast"))
if st.session_state.pop("tour_toast", False):
    st.toast(t("tour_done_toast"))

PAGE_NAMES = [
    "RAG Chat",
    "Cari Film",
    "Film Mirip",
    "Bandingkan Budget",
    "Genre & Tahun",
    "Plot Q&A",
    "Prediksi Revenue",
    "EDA Dashboard",
]

st.caption(t("choose_page"))
active_page = st.pills(
    t("nav_pages"),
    PAGE_NAMES,
    format_func=page_label,
    selection_mode="single",
    key="active_page",
    label_visibility="collapsed",
    width="stretch",
)
if not active_page:
    active_page = "RAG Chat"

if active_page == "RAG Chat":
    section_header(t("chat_title"), t("chat_guide"))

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

    def render_message(message: dict, index: int, show_followups: bool) -> None:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("trace"):
                with st.expander(f"{t('tool_trace')} · {message.get('engine', 'rule-based')}"):
                    st.dataframe(
                        pd.DataFrame(message["trace"])[["tool", "args", "result"]],
                        width="stretch",
                        hide_index=True,
                    )
            elif message.get("engine"):
                st.caption(message["engine"])
            if show_followups:
                render_followups(message.get("suggestions") or [], f"hist_{index}")

    last_assistant = max(
        (index for index, message in enumerate(st.session_state.messages) if message["role"] == "assistant"),
        default=-1,
    )
    for index, message in enumerate(st.session_state.messages):
        render_message(message, index, index == last_assistant)

    pending = st.session_state.pop("pending_question", None)
    with st.form("chat_form", clear_on_submit=True):
        prompt = st.text_input(
            t("question_label"),
            placeholder=t("question_ph"),
            label_visibility="collapsed",
            key="chat_question",
        )
        submitted = st.form_submit_button(t("send"), type="primary", key="chat_submit")

    if pending:
        prompt = pending
        submitted = True

    if submitted and prompt and prompt.strip():
        question = prompt.strip()
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner(t("analyzing")):
                movie_agent = agent_module.MovieAgent(
                    df=df,
                    embeddings=embeddings,
                    embed_model=encoder,
                    provider=provider,
                    api_key=api_key,
                    model_name=model_name,
                    top_k=top_k,
                    include_followups=include_followups,
                )
                result = movie_agent.ask(question)
            st.markdown(result.answer)
            if result.trace:
                with st.expander(f"{t('tool_trace')} · {result.engine}"):
                    st.dataframe(
                        pd.DataFrame(result.trace)[["tool", "args", "result"]],
                        width="stretch",
                        hide_index=True,
                    )
            else:
                st.caption(result.engine)
            render_followups(result.suggestions, f"hist_{len(st.session_state.messages)}")
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": result.answer,
                "trace": result.trace,
                "engine": result.engine,
                "suggestions": result.suggestions,
            }
        )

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
                st.metric(t("budget"), utils.format_currency(movie["budget"]))
                st.metric(t("revenue"), utils.format_currency(movie["revenue"]))
                st.metric(t("roi"), f"{movie['roi']:.2f}x" if movie["roi"] else "—")

        chart = pd.DataFrame(
            {
                "Film": [first["title"], second["title"]],
                "Budget": [first["budget"], second["budget"]],
                "Revenue": [first["revenue"], second["revenue"]],
            }
        ).set_index("Film")
        st.bar_chart(chart, height=320)

        if first["budget"] <= 0 or second["budget"] <= 0:
            st.warning(t("budget_warning"))
        st.caption(
            t(
                "budget_diff",
                b=utils.format_currency(abs(first["budget"] - second["budget"])),
                r=utils.format_currency(abs(first["revenue"] - second["revenue"])),
            )
        )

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

if active_page == "Plot Q&A":
    section_header(t("plot_title"), t("plot_guide"))
    plot_title = st.selectbox(t("choose_movie"), title_options, index=0, key="plot_title")
    movie = utils.find_movie(plot_title, df)
    if movie is not None:
        tagline = str(movie.get("tagline") or "").strip()
        st.markdown(f"**{movie['title']}** ({year_of(movie)}) · {genres_of(movie)} · {t('rating_short')} {float(movie.get('vote_average') or 0):.1f}")
        if tagline:
            st.markdown(f"> *{tagline}*")
        st.write(movie.get("overview") or t("overview_missing"))
        if provider != "Tanpa LLM (rule-based)" and api_key:
            if st.button(t("llm_summary"), type="primary"):
                with st.spinner(t("summarizing")):
                    movie_agent = agent_module.MovieAgent(
                        df=df,
                        embeddings=embeddings,
                        embed_model=encoder,
                        provider=provider,
                        api_key=api_key,
                        model_name=model_name,
                        top_k=top_k,
                        include_followups=False,
                    )
                    result = movie_agent.ask(f"Jelaskan plot film {movie['title']} secara ringkas.")
                st.markdown(result.answer)
                st.caption(result.engine)

if active_page == "Prediksi Revenue":
    section_header(t("predict_title"), t("predict_guide"))
    model_options = [item["model"] for item in training_log] or utils.TRAINING_MODELS
    model_default = utils.best_model_name()
    model_options = sorted(model_options, key=lambda name: name != model_default)

    if training_log:
        metric_frame = pd.DataFrame(training_log)[["model", "rmse", "mae", "r2"]]
        metric_frame.columns = ["Model", "RMSE", "MAE", "R²"]
        st.dataframe(metric_frame, width="stretch", hide_index=True)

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
        try:
            predictions = {
                name: utils.predict_revenue(payload, name) for name in utils.TRAINING_MODELS
            }
            chosen = predictions[selected_model]
            metric_cols = st.columns(3)
            metric_cols[0].metric(t("predict_revenue"), utils.format_currency(chosen))
            metric_cols[1].metric(t("budget"), utils.format_currency(float(budget)))
            roi = chosen / float(budget) if budget > 0 else None
            metric_cols[2].metric(t("predict_roi"), f"{roi:.2f}x" if roi else "—")
            chart = pd.DataFrame(
                {"Model": list(predictions), "Revenue": list(predictions.values())}
            ).set_index("Model")
            st.bar_chart(chart, height=300)
            st.caption(t("predict_note"))
        except Exception as error:
            st.error(t("predict_failed", e=error))

if active_page == "EDA Dashboard":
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

