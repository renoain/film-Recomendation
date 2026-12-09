# Arsitektur Sistem

## Alur

```
User
  |
  v
Streamlit app.py
  |
  +--> Halaman langsung (pencarian, filter, prediksi, EDA) --> utils.py
  |
  +--> RAG Chat --> agent.py --> tools.py --> dataset / embeddings
                        |
                        +--> Gemini atau OpenAI (function calling)
```

## Komponen

### `app.py`

Menyusun antarmuka delapan halaman dengan navigasi pills, memuat dataset dan embedding dengan cache Streamlit, serta merender kartu film, tabel, grafik, dan panel jejak tool. Hanya halaman aktif yang dirender, sehingga konten tidak menumpuk. Semua pengaturan LLM berasal dari sidebar.

Onboarding memakai `st.dialog` dengan state `guide_open`, `guide_step`, dan `guide_seen`. Tombol **Lewati**, tombol mengambang **Panduan**, dan tombol sidebar memakai state yang sama. Bantuan kontekstual per halaman dirender lewat `st.popover` di `section_header`.

Mode tur memakai state `tour_active` dan `tour_step`. `render_tour` menyuntikkan CSS berbasis `st-key-<key>` untuk memberi outline berdenyut pada widget target. `set_tour_step` juga memindahkan `active_page`, sehingga halaman tujuan terbuka otomatis. Banner tur menampilkan lokasi dan aksi yang harus dilakukan.

### `agent.py`

Menyediakan `MovieAgent` dengan dua jalur:

1. **LLM** memakai function calling Gemini atau OpenAI. Agent mengirim skema tujuh tool, mengeksekusi tool yang dipilih, lalu mengirim hasilnya kembali ke model.
2. **Rule-based** memakai deteksi intent, judul, genre, dan rentang tahun. Jalur ini menjadi fallback jika API key kosong atau panggilan LLM gagal.

`AgentResult` memuat `answer`, `trace`, `engine`, dan `suggestions`. `suggestions` dihasilkan dari tool terakhir yang dipanggil sehingga tombol pertanyaan lanjutan selalu relevan dengan konteks jawaban.

### `tools.py`

Berisi lima tool inti yang diinisialisasi dengan DataFrame dan matriks embedding:

- `search_movie_by_title`
- `recommend_similar_movies`
- `compare_movies_budget`
- `filter_by_genre_and_year`
- `answer_about_plot`

Dua tool tambahan, `semantic_search_movies` dan `predict_revenue`, dijalankan lewat `utils.py`.

### `utils.py`

- Memuat dan membersihkan CSV, termasuk parsing genre menjadi daftar nama genre TMDB.
- Memuat embedding dan menormalisasinya.
- Memuat Sentence-Transformer lokal; jika gagal, memakai TF-IDF.
- Menjalankan pencarian semantik dengan cosine similarity.
- Memuat pipeline model regresi dengan kompatibilitas scikit-learn 1.6 dan 1.8.
- Menyediakan helper format mata uang dan serialisasi JSON.

### Knowledge Base

- **`embeddings_st1.npy`**: matriks 44.515 x 384 dari `all-MiniLM-L6-v2`.
- **`chroma_movies/`**: vector store persisten dengan koleksi `movies` dan metadata `title`, `release_year`, `vote_average`, `popularity`.
- **`movies.db`**: tabel `movies` dengan kolom id, judul, genre, tahun, rating, popularitas, budget, revenue, overview.
- **`movies_schema.json`**: deskripsi kolom.

Aplikasi memakai matriks embedding in-process karena lebih ringan daripada membuka ChromaDB pada setiap request. ChromaDB tetap menjadi artefak knowledge base dan dapat dipakai untuk membangun ulang atau memverifikasi retrieval.

## Alur Retrieval

1. Query dinormalisasi (glossary Indonesia ke Inggris untuk istilah umum).
2. Jika encoder dan embedding tersedia, query diubah menjadi vektor 384 dimensi.
3. Cosine similarity dihitung terhadap 44.515 vektor.
4. Jika encoder tidak tersedia, TF-IDF dengan 40.000 fitur dan bigram dipakai.
5. Hasil dikembalikan sebagai DataFrame dengan kolom `score`.

Embedding dinormalisasi saat dimuat, sehingga dot product setara cosine similarity.

## Alur Prediksi Revenue

1. Form mengirim budget, runtime, popularity, vote_average, vote_count, main_genre, dan release_year.
2. Tahun dipetakan ke dekade dan dikirim sebagai string, sesuai kategori encoder.
3. Pipeline `.pkl` melakukan scaling dan one-hot encoding lalu memprediksi revenue.
4. Empat model dijalankan untuk perbandingan; model terbaik dipilih dari `log_model_training.json`.

## Kompatibilitas Model

Pipeline disimpan dengan scikit-learn 1.6.1. Saat dimuat dengan versi lain, `utils._patch_sklearn_compat` menambahkan kelas `_RemainderColsList` yang dibutuhkan proses unpickle. `requirements.txt` tetap memakai versi 1.6.1 agar hasil identik.
