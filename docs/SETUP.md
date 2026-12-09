# Setup & Deployment

## Prasyarat

- Python 3.10 sampai 3.13
- pip
- API key Gemini atau OpenAI (opsional, hanya untuk mode LLM)

## Setup Lokal

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Aplikasi berjalan di `http://localhost:8501`.

Jika ingin memakai retrieval semantik penuh, pastikan `sentence-transformers` terpasang dan folder `model/embedding_model/` tersedia. Tanpa itu aplikasi tetap berjalan memakai TF-IDF.

## Artefak yang Dibutuhkan

| Path | Kegunaan |
|---|---|
| `dataset/data_movies_clean.csv` | Dataset utama, harus 44.515 baris dan sejajar dengan file embedding |
| `model/embeddings_st1.npy` | Matriks embedding konten, 44.515 x 384 |
| `model/embedding_model/` | Sentence-Transformer lokal |
| `model/*.pkl` | Empat pipeline model regresi revenue |
| `model/feature_names.json` | Daftar fitur model |
| `output/gambar/*.png` | Visualisasi EDA |
| `output/tabel/*.csv` dan `*.json` | Tabel ringkasan dan log |
| `rag_kb/chroma_movies/` | Vector store persisten |
| `rag_kb/movies.db` | Metadata SQLite |

Jangan mengubah urutan baris `data_movies_clean.csv`. Indeks baris dipakai untuk mencocokkan embedding dan rekomendasi. Jika dataset diganti, bangun ulang embedding.

## Konfigurasi API Key

API key dimasukkan lewat sidebar dan hanya disimpan di session state. Untuk pengembangan lokal, kamu bisa membuat `.streamlit/secrets.toml`:

```toml
GEMINI_API_KEY = "isi-api-key"
OPENAI_API_KEY = "isi-api-key"
```

File tersebut sudah masuk `.gitignore`. Jangan pernah commit API key.

## Deployment Streamlit Community Cloud

1. Push repo ke GitHub.
2. Buka [share.streamlit.io](https://share.streamlit.io), pilih **New app**.
3. Pilih repo, branch, dan main file `app.py`.
4. Deploy.

Batasan yang perlu diperhatikan:

- Ukuran repo sebaiknya di bawah 1 GB. Folder `chroma_movies/` dan embedding dapat dikompres atau disimpan di Hugging Face Hub.
- Streamlit Cloud menyediakan RAM terbatas. Memuat CSV 44 ribu baris dan matriks 44.515 x 384 membutuhkan sekitar 200 sampai 400 MB.
- Jika memakai Gemini atau OpenAI, pengguna memasukkan API key sendiri di sidebar, sehingga tidak perlu menyimpan secret di server.

## Menjalankan Tanpa Sentence-Transformers

Aplikasi mendeteksi ketiadaan library tersebut dan beralih ke TF-IDF. Fitur film mirip tetap memakai matriks embedding untuk pencarian berbasis judul, sedangkan pencarian deskripsi memakai TF-IDF. Untuk kualitas terbaik, install `sentence-transformers`.
