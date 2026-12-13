# Panduan Penggunaan

## Panduan Interaktif

Saat pertama membuka aplikasi, muncul dialog **Panduan Cepat** berisi delapan langkah: pengenalan, sidebar, RAG Chat, pencarian, perbandingan budget, filter genre, prediksi revenue, serta EDA.

- Setiap langkah menampilkan **peta layar** dan keterangan **Lokasi**, **Klik atau isi**, serta **Hasil yang diharapkan**.
- Gunakan **Lanjut** dan **Sebelumnya** untuk berpindah langkah.
- Klik **Tunjukkan di layar** untuk menutup dialog dan masuk ke mode tur: halaman tujuan terbuka otomatis, elemen target diberi outline berdenyut, dan banner di atas menjelaskan tombol atau kolom yang harus dipakai.
- Klik **Lewati** untuk menutup panduan, atau **Tutup tur** untuk menghentikan tur.
- Buka lagi kapan saja lewat tombol **Panduan** di kanan bawah atau **Tampilkan panduan** di sidebar.
- Setiap halaman juga punya tombol **Panduan** kecil di kanan judul untuk bantuan kontekstual.

## Sidebar

- **Provider**: pilih `Tanpa LLM (rule-based)`, `Gemini`, atau `OpenAI`.
- **API key**: hanya muncul untuk provider LLM dan tidak disimpan.
- **Model**: default `gemini-2.0-flash` atau `gpt-4o-mini`.
- **Top-K**: jumlah hasil retrieval atau rekomendasi.
- **Status knowledge base**: menunjukkan apakah encoder lokal aktif atau fallback TF-IDF.

## Halaman RAG Chat

Ketik pertanyaan, atau klik salah satu contoh. Agent memilih tool, mengeksekusinya, lalu menyusun jawaban yang menjelaskan alasan di balik hasil, bukan sekadar daftar judul. Setelah jawaban, muncul tombol **pertanyaan lanjutan** yang relevan agar percakapan tetap mengalir. Matikan opsi ini lewat checkbox **Tampilkan pertanyaan lanjutan** di sidebar.

Setiap jawaban punya panel **Jejak tool** berisi nama tool, argumen, dan ringkasan hasil.

Contoh pertanyaan:

| Pertanyaan | Tool |
|---|---|
| Cari film Inception | `search_movie_by_title` |
| Film mirip Interstellar | `recommend_similar_movies` |
| Bandingkan budget Avatar dan Titanic | `compare_movies_budget` |
| Film action terbaik tahun 2010-2015 | `filter_by_genre_and_year` |
| Apa plot The Matrix? | `answer_about_plot` |
| Film tentang perjalanan waktu | `semantic_search_movies` |

Mode rule-based memakai pencocokan kata kunci dan genre. Mode LLM memakai function calling, sehingga pertanyaan bebas yang lebih kompleks dapat dirutekan dengan lebih baik.

## Halaman Cari Film

Masukkan potongan judul. Hasil diurutkan berdasarkan popularitas dan vote count. Setiap kartu menampilkan tahun, genre, rating, popularitas, dan overview.

## Halaman Film Mirip

Pilih film acuan dari 800 film terpopuler. Kemiripan dihitung dari embedding konten (overview, genre, tagline). Skor ditampilkan sebagai persentase.

## Halaman Bandingkan Budget

Pilih dua film. Aplikasi menampilkan budget, revenue, ROI, selisih, dan grafik batang. ROI hanya dihitung jika budget lebih dari nol.

## Halaman Genre & Tahun

Pilih satu atau beberapa genre, mode kombinasi, rating minimum, rentang tahun, dan jumlah baris. Hasil dapat diunduh sebagai CSV.

## Halaman Plot Q&A

Pilih film untuk melihat overview dan tagline. Jika provider LLM aktif, tombol **Buat ringkasan dengan LLM** meminta agent merangkum plot.

## Halaman Prediksi Revenue

Isi budget, runtime, popularitas, rating, vote count, genre, dan tahun rilis. Aplikasi menampilkan prediksi model terpilih, perbandingan keempat model, dan prediksi ROI terhadap budget.

Catatan: encoder genre pada artefak hanya mengenali satu kategori, sehingga genre belum memengaruhi prediksi. Model terbaik adalah `random_forest` dengan R² 0.7686, disusul `gradient_boosting` dengan R² 0.7635.

## Halaman EDA Dashboard

Pilih gambar EDA, tabel ringkasan, atau log JSON. Semua file dibaca langsung dari `output/gambar` dan `output/tabel`.

## Tips

- Gunakan judul yang spesifik untuk pencarian dan perbandingan.
- Naikkan Top-K jika jawaban terasa kurang relevan.
- Untuk pertanyaan konsep, gunakan bahasa yang deskriptif, misal "film tentang misi penyelamatan di luar angkasa".
- Periksa Jejak tool untuk memahami dari mana jawaban berasal.
