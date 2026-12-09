# Troubleshooting

## Dataset dan embedding tidak sejajar

**Gejala:** rekomendasi film acak, skor kemiripan rendah untuk sekuel.

**Penyebab:** jumlah baris `data_movies_clean.csv` tidak sama dengan `embeddings_st1.npy`, atau urutan baris berubah.

**Solusi:**

```bash
python -c "import pandas as pd, numpy as np; print(len(pd.read_csv('dataset/data_movies_clean.csv')), np.load('model/embeddings_st1.npy').shape)"
```

Keduanya harus 44.515. Jangan melakukan `dropna` atau mengurutkan ulang CSV sebelum memuat embedding.

## Encoder tidak aktif

**Gejala:** sidebar menampilkan `fallback TF-IDF`, pencarian konsep memakai kata kunci.

**Solusi:**

```bash
pip install sentence-transformers
```

Pastikan folder `model/embedding_model/` berisi `config.json`, `model.safetensors`, `tokenizer.json`, dan folder `1_Pooling`.

## `ModuleNotFoundError: sentence_transformers`

Aplikasi tetap berjalan dengan TF-IDF. Untuk mengaktifkan embedding, install library tersebut. Jika instalasi torch gagal, gunakan Python 3.11 atau 3.12.

## `AttributeError: _RemainderColsList`

**Penyebab:** model `.pkl` dibuat dengan scikit-learn 1.6.1 tetapi dimuat dengan versi lain.

**Solusi:** `utils._patch_sklearn_compat()` sudah menambahkan shim otomatis. Jika masih gagal, pasang versi yang sama:

```bash
pip install scikit-learn==1.6.1
```

## Prediksi revenue error atau hasil aneh

- Pastikan budget dan runtime lebih dari nol.
- Tahun rilis dipetakan ke dekade 1910 sampai 2010; tahun setelah 2019 diperlakukan sebagai 2010.
- Genre tidak berpengaruh karena encoder hanya memiliki satu kategori pada artefak.
- Pipeline memakai scikit-learn 1.6.1. Versi 1.8 masih berjalan lewat shim, tetapi hasil dapat berbeda sangat kecil.

## Gemini gagal dipanggil

- Pastikan API key berasal dari Google AI Studio.
- Coba model `gemini-2.0-flash` atau `gemini-1.5-flash`.
- Cek kuota dan region API key.
- Jika gagal, agent otomatis beralih ke rule-based dan menampilkan pesan error di jawaban.

## OpenAI gagal dipanggil

- Pastikan key valid dan punya akses ke model yang dipilih.
- Default model `gpt-4o-mini`.
- Agent tetap menjawab via rule-based jika panggilan gagal.

## ChromaDB tidak ditemukan

Kode aplikasi tidak membuka ChromaDB saat runtime; ia memakai `embeddings_st1.npy`. Folder `rag_kb/chroma_movies/` hanya dibutuhkan untuk membangun ulang atau memverifikasi vector store. Jika ingin memakai ChromaDB langsung:

```bash
pip install chromadb
```

Pastikan koleksi bernama `movies`.

## Aplikasi lambat saat start

- Pemuatan CSV dan embedding memakan beberapa detik. Streamlit menyimpan hasilnya lewat cache.
- Jika `sentence-transformers` terpasang, model lokal dimuat ke RAM.
- TF-IDF baru dibangun saat pencarian konsep pertama dan membutuhkan beberapa detik.

## Streamlit Cloud kehabisan memori

Kurangi ukuran artefak:

- Simpan embedding di Hugging Face Hub dan unduh saat startup.
- Kompres `chroma_movies/`.
- Gunakan dataset dengan kolom lebih sedikit.

## Plot atau overview kosong

Sebagian film TMDB tidak punya overview atau tagline. UI menampilkan fallback "Overview belum tersedia." Ini bukan error.
