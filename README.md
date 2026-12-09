# Movie RAG Agent

Aplikasi Streamlit berbasis Retrieval-Augmented Generation untuk mengeksplorasi dataset TMDB berisi 44.515 film. Aplikasi menggabungkan pencarian semantik, query metadata, perbandingan finansial, dan prediksi revenue dalam satu antarmuka.

## Fitur

| Fitur | Deskripsi |
|---|---|
| RAG Chat | Agent menjawab dengan penjelasan kontekstual, alasan rekomendasi, dan tombol pertanyaan lanjutan; jejak tool tetap terlihat |
| Cari Film | Pencarian judul parsial dengan metadata dan overview |
| Film Mirip | Rekomendasi berdasarkan kemiripan embedding konten |
| Bandingkan Budget | Perbandingan budget, revenue, dan ROI dua film |
| Genre & Tahun | Filter genre, rentang tahun, rating minimum, dan unduh CSV |
| Plot Q&A | Overview dan tagline film, dengan opsi ringkasan LLM |
| Prediksi Revenue | Prediksi memakai empat model regresi terlatih |
| EDA Dashboard | Galeri visualisasi dan tabel hasil eksplorasi data |
| Panduan Interaktif | Dialog onboarding delapan langkah dengan peta layar, tombol **Tunjukkan di layar** yang menyorot elemen target, mode tur, dan popover panduan di setiap halaman |

Mode `Tanpa LLM (rule-based)` tetap berfungsi tanpa API key: pertanyaan dirutekan ke tool lokal. Untuk jawaban generatif, masukkan API key Gemini atau OpenAI di sidebar.

## Struktur Repo

```
.
├── app.py                     # UI Streamlit (8 halaman, navigasi pills)
├── agent.py                   # Integrasi LLM + function calling + fallback
├── tools.py                   # Lima tool inti agent
├── utils.py                   # Loader data, embedding, model, retrieval
├── requirements.txt
├── .streamlit/
│   └── config.toml            # Tema gelap
├── dataset/
│   ├── data_movies_clean.csv  # Dataset bersih (44.515 baris)
│   └── movies_metadata.csv    # Dataset mentah
├── model/
│   ├── embeddings_st1.npy     # Embedding konten (44.515 x 384)
│   ├── embeddings_st2.npy     # Embedding alternatif
│   ├── embedding_model/       # Sentence-Transformer lokal
│   ├── preprocessor.pkl
│   ├── feature_names.json
│   ├── linear_regression.pkl
│   ├── random_forest.pkl
│   ├── gradient_boosting.pkl
│   └── xgboost.pkl
├── rag_kb/
│   ├── chroma_movies/         # Vector store persisten
│   ├── movies.db              # Metadata SQLite
│   ├── movies_schema.json
│   └── ingestion_log.json
├── output/
│   ├── gambar/                # Visualisasi EDA dan evaluasi model
│   └── tabel/                 # Ringkasan CSV/JSON
└── docs/
    ├── SETUP.md
    ├── USAGE.md
    ├── ARCHITECTURE.md
    └── TROUBLESHOOTING.md
```

## Teknologi

- Streamlit untuk antarmuka
- Sentence-Transformers `all-MiniLM-L6-v2` untuk embedding
- ChromaDB sebagai vector store persisten
- SQLite untuk metadata terstruktur
- Scikit-learn dan XGBoost untuk empat model regresi revenue
- Gemini atau OpenAI untuk jawaban generatif dengan function calling

Retrieval di aplikasi memakai matriks `embeddings_st1.npy` yang sama dengan isi ChromaDB. Ini membuat pencarian cepat tanpa membuka vector store setiap request. Jika `sentence-transformers` tidak tersedia, aplikasi otomatis memakai TF-IDF.

## Quick Start

```bash
git clone https://github.com/username/movie-rag-agent.git
cd movie-rag-agent
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Buka `http://localhost:8501`, lalu masukkan API key di sidebar bila ingin memakai Gemini atau OpenAI.

## Dataset

- Sumber: [Movies Dataset 45K Films with Budget and Revenue](https://www.kaggle.com/datasets/sibamsamanta07/movies-dataset-45k-films-with-budget-and-revenue)
- File utama: `dataset/data_movies_clean.csv`
- Sumber asli: TMDB

## Tool Agent

| Tool | Fungsi |
|---|---|
| `search_movie_by_title` | Cari film berdasarkan judul |
| `recommend_similar_movies` | Rekomendasi film mirip |
| `compare_movies_budget` | Bandingkan budget, revenue, dan ROI |
| `filter_by_genre_and_year` | Filter genre dan rentang tahun |
| `answer_about_plot` | Ambil overview dan tagline |
| `semantic_search_movies` | Cari berdasarkan deskripsi konsep |
| `predict_revenue` | Prediksi revenue dari fitur film |

## Dokumentasi

- [Setup & Deployment](docs/SETUP.md)
- [Panduan Penggunaan](docs/USAGE.md)
- [Arsitektur Sistem](docs/ARCHITECTURE.md)
- [Troubleshooting](docs/TROUBLESHOOTING.md)

## Catatan Model

Model terbaik adalah `gradient_boosting` dengan R² 0.7637. Encoder genre pada artefak hanya mengenali satu kategori, sehingga genre belum memengaruhi prediksi revenue. Fitur numerik dan dekade tetap berkontribusi.

## Lisensi

Dataset digunakan untuk tujuan akademik. Kode proyek bebas digunakan untuk pembelajaran.

## Tim

- [Nama Anggota 1]
- [Nama Anggota 2]
- [Nama Anggota 3]
