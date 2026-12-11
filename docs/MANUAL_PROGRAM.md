# Buku Manual Program

**Sistem Pendukung Keputusan Kinerja Produk Fashion untuk Deteksi Anomali Penilaian Konsumen Menggunakan Isolation Forest dan Penentuan Prioritas Evaluasi Produk Menggunakan Metode TOPSIS**

| Keterangan | Isi |
|---|---|
| Dikembangkan oleh | Abigail |
| NIM | 535230202 |
| Dosen Pembimbing 1 | Bagus Mulyawan, Dr., S.Kom., M.M. |

---

## Daftar Isi

1. [Pendahuluan](#1-pendahuluan)
   - [1.1 Apa itu aplikasi ini?](#11-apa-itu-aplikasi-ini)
   - [1.2 Bagaimana aplikasi menentukan prioritas evaluasi produk?](#12-bagaimana-aplikasi-menentukan-prioritas-evaluasi-produk)
2. [Instalasi](#2-instalasi)
   - [2.1 Persyaratan perangkat](#21-persyaratan-perangkat)
   - [2.2 Cara menjalankan program](#22-cara-menjalankan-program)
3. [Interface dan Alur Program](#3-interface-dan-alur-program)
   - [3.1 Navigasi utama](#31-navigasi-utama)
   - [3.2 Input Dataset](#32-input-dataset)
   - [3.3 Menjalankan Analisis dan Filter](#33-menjalankan-analisis-dan-filter)
   - [3.4 Overview](#34-overview)
   - [3.5 Performa Produk](#35-performa-produk)
   - [3.6 Deteksi Anomali](#36-deteksi-anomali)
   - [3.7 Prioritas Evaluasi](#37-prioritas-evaluasi)
   - [3.8 Detail Pengolahan dan Unduh Hasil](#38-detail-pengolahan-dan-unduh-hasil)
   - [3.9 Pesan yang Mungkin Muncul](#39-pesan-yang-mungkin-muncul)
4. [Sumber Data](#4-sumber-data)

---

## 1. Pendahuluan

### 1.1 Apa itu aplikasi ini?

Aplikasi ini adalah sistem pendukung keputusan berbasis web untuk membantu pengelola toko fashion memantau penilaian konsumen terhadap produknya. Aplikasi membaca ulasan dari Shopee dan Tokopedia, mencari periode ketika penilaian suatu produk berbeda dari pola umum, lalu menyusun daftar produk yang perlu dievaluasi lebih dahulu.

Pengguna cukup mengunggah file ulasan setiap toko. Untuk Shopee, file data penjualan juga diunggah agar nama variasi produk dapat diketahui. Setelah analisis dijalankan, hasil dapat dilihat dalam bentuk angka ringkasan, grafik, dan tabel, serta dapat diunduh.

### 1.2 Bagaimana aplikasi menentukan prioritas evaluasi produk?

Aplikasi mengolah data melalui beberapa tahap berikut.

1. **Pra-pemrosesan dan integrasi.** Ulasan dari setiap toko dirapikan, ulasan ganda dihapus, lalu semua toko digabung menjadi satu dataset.
2. **Product-Month.** Ulasan dikelompokkan per produk per bulan. Dari setiap kelompok dihitung tujuh fitur, misalnya rata-rata rating, proporsi rating rendah, dan perubahan rating dari bulan sebelumnya. Produk yang memiliki kurang dari tiga bulan data tidak diikutkan.
3. **Deteksi anomali.** Model Isolation Forest memberi skor anomali pada setiap Product-Month. Sepuluh persen Product-Month dengan skor tertinggi diberi status Anomali.
4. **Penentuan prioritas.** Setiap produk dinilai dengan lima kriteria: proporsi rating rendah, penurunan rating, variasi rating, frekuensi anomali, dan tingkat keparahan anomali. Bobot kriteria dihitung dengan Entropy Weight, lalu produk diberi peringkat dengan TOPSIS.
5. **Kategori prioritas.** Berdasarkan nilai TOPSIS, produk dibagi menjadi empat kategori: Sangat Tinggi, Tinggi, Sedang, dan Rendah.

Semakin tinggi nilai TOPSIS suatu produk, semakin perlu produk tersebut dievaluasi. Hasil aplikasi merupakan informasi pendukung keputusan dan tidak menggantikan pertimbangan pengelola toko.

Parameter model yang dipakai aplikasi:

| Parameter | Nilai |
|---|---|
| Jumlah pohon Isolation Forest (`n_estimators`) | 200 |
| Ukuran subsampel (`max_samples`) | `auto` (256) |
| `contamination` | 0,10 (uji sensitivitas: 0,05 dan 0,15) |
| `random_state` | 42 |
| Minimal periode per produk | 3 Product-Month |

---

## 2. Instalasi

### 2.1 Persyaratan perangkat

- **Perangkat keras:** komputer atau laptop. Aplikasi diuji pada laptop dengan prosesor Intel Core i5 generasi ke-11 dan RAM 16 GB. Layar lebar disarankan karena aplikasi memakai tata letak lebar.
- **Perangkat lunak:** Python 3.12 dan peramban web versi terbaru, misalnya Microsoft Edge atau Google Chrome.
- **Pustaka Python:** `streamlit`, `pandas`, `numpy`, `scipy`, `scikit-learn`, `plotly`, `openpyxl`, dan `xlrd`. Semuanya tercantum beserta versinya di berkas [`requirements.txt`](../requirements.txt).
- **Koneksi internet:** diperlukan saat memasang pustaka Python.

### 2.2 Cara menjalankan program

Langkah berikut digunakan untuk menjalankan aplikasi secara lokal di komputer.

1. Siapkan folder aplikasi yang berisi berkas `app.py` dan `requirements.txt`. Folder ini dapat diperoleh dengan:
   ```bash
   git clone https://github.com/abigailega/SistemPendukungKeputusan.git
   cd SistemPendukungKeputusan
   ```
   atau dengan mengunduh ZIP melalui tombol **Code → Download ZIP** di halaman repository, lalu mengekstraknya.
2. Buka Command Prompt atau terminal Visual Studio Code, lalu masuk ke folder aplikasi.
3. Buat lingkungan virtual:
   ```bash
   python -m venv .venv
   ```
4. Aktifkan lingkungan virtual.
   - Windows: `.venv\Scripts\activate`
   - macOS atau Linux: `source .venv/bin/activate`
5. Pasang pustaka:
   ```bash
   pip install -r requirements.txt
   ```
6. Jalankan aplikasi:
   ```bash
   streamlit run app.py
   ```
7. Peramban akan terbuka otomatis di alamat <http://localhost:8501>. Jika tidak, buka alamat tersebut secara manual.
8. Untuk menghentikan aplikasi, tekan **Ctrl + C** pada terminal.

![Menjalankan aplikasi melalui terminal](images/01-menjalankan-streamlit.png)

Aplikasi juga dapat dibuka tanpa memasang Python melalui alamat **<https://performa-fashion.streamlit.app>** menggunakan peramban seperti Microsoft Edge atau Google Chrome.

---

## 3. Interface dan Alur Program

### 3.1 Navigasi utama

Aplikasi terdiri atas satu halaman dengan tiga area utama.

- **Sidebar (sisi kiri):** menampilkan **Parameter Model** yang dipakai (jumlah pohon Isolation Forest, contamination, random_state, dan minimal periode). Setelah analisis dijalankan, sidebar juga menampilkan bagian **Filter**.
- **Bagian atas halaman:** tempat memasukkan dataset dan menjalankan analisis.
- **Tab hasil:** muncul di bawah bagian input setelah analisis selesai. Pengguna cukup mengklik nama tab untuk berpindah tampilan.

| Tab | Fungsi |
|---|---|
| Overview | Ringkasan jumlah data, kondisi data setiap toko, distribusi rating, dan distribusi kategori prioritas |
| Performa Produk | Perkembangan rating dan volume ulasan satu produk dari bulan ke bulan |
| Deteksi Anomali | Status Normal atau Anomali setiap Product-Month beserta skor anomalinya |
| Prioritas Evaluasi | Bobot kriteria, peringkat produk, dan kategori prioritas |
| Detail Pengolahan | Hasil setiap tahap pengolahan dan tombol unduh dataset |

Sebelum analisis dijalankan, bagian bawah halaman menampilkan **Selamat datang** yang berisi cara menggunakan aplikasi dan alur analisisnya.

![Tampilan awal aplikasi](images/02-navigasi-utama.jpeg)

### 3.2 Input Dataset

Bagian ini dipakai untuk memasukkan data setiap toko. Data dimasukkan satu toko setiap kali, lalu diulang untuk toko berikutnya.

Langkah memasukkan data sedikit berbeda untuk setiap platform. Dataset Shopee perlu disertai file data penjualan, sedangkan dataset Tokopedia perlu disertai tanggal pengambilan data ulasan.

#### a. Menambahkan dataset Shopee

1. Pada **1. Pilih platform**, pilih **Shopee**.
2. Pada **2. Nama toko**, ketik nama toko, misalnya `MyMoonStar`.
3. Pada **3. Pilih file dataset**, klik **Upload** lalu pilih file ulasan (JSON atau TXT) bersama file data penjualan (XLSX, XLS, atau CSV). Beberapa file dapat dipilih sekaligus.
4. Jika data penjualan masih berbentuk ZIP, ekstrak terlebih dahulu.
5. Klik **Tambahkan Dataset**.
6. Jika berhasil, muncul pesan hijau, misalnya *"Dataset MyMoonStar ditambahkan: 13.060 ulasan dan 45.818 baris data penjualan."*

> Data penjualan wajib untuk Shopee karena ulasan Shopee tidak memuat nama variasi produk. Nama variasi diambil dari data penjualan dengan mencocokkan nomor pesanan dan nama produk.

#### b. Menambahkan dataset Tokopedia

1. Pada **1. Pilih platform**, pilih **Tokopedia**.
2. Isi **2. Nama toko**, misalnya `HJM Clothing`.
3. Pada **3. Tanggal pengambilan data ulasan**, isi tanggal saat ulasan diambil dari Tokopedia. Aplikasi memakainya untuk mengubah label seperti "3 bulan lalu" menjadi tanggal. Nilai bawaannya 25/08/2026, sesuai tanggal pengambilan data penelitian.
4. Pada **4. Pilih file dataset**, pilih file ulasan (JSON atau TXT). Data penjualan tidak diperlukan.
5. Klik **Tambahkan Dataset**.

Ulangi langkah di atas untuk setiap toko. Setelah dataset ditambahkan, kolom unggah dikosongkan otomatis agar file toko sebelumnya tidak ikut terbawa.

#### c. Daftar dataset yang akan dianalisis

Setiap toko yang sudah ditambahkan muncul pada bagian **Dataset yang Akan Dianalisis**.

- Setiap baris menampilkan nama toko, platform, jumlah ulasan, serta jumlah baris penjualan (Shopee) atau tanggal pengambilan data (Tokopedia).
- Klik tulisan jumlah file (misalnya "41 file") untuk melihat daftar file yang diunggah.
- Klik **Hapus** di samping toko untuk menghapus dataset toko tersebut.
- Klik **Hapus Semua Dataset** untuk mengosongkan seluruh daftar.
- Di bawah daftar terdapat ringkasan jumlah Toko, Platform, Ulasan mentah, dan Produk.

![Input dataset](images/03-input-dataset.jpeg)

### 3.3 Menjalankan Analisis dan Filter

#### a. Menjalankan analisis

1. Pastikan semua toko yang ingin dianalisis sudah muncul pada daftar **Dataset yang Akan Dianalisis**.
2. Klik **Jalankan Analisis**.
3. Tunggu hingga proses selesai. Selama proses berjalan, muncul tulisan tahap yang sedang dikerjakan, mulai dari pra-pemrosesan sampai TOPSIS.
4. Setelah muncul pesan **Analisis selesai.**, lima tab hasil tampil di bawahnya.

Semua toko dianalisis bersama dalam satu kali proses. Jika dataset ditambah atau dihapus setelah analisis, hasil sebelumnya dihapus dan tombol **Jalankan Analisis** perlu diklik kembali.

#### b. Menggunakan filter

Setelah analisis selesai, bagian **Filter** muncul di sidebar. Terdapat tiga pilihan:

| Filter | Fungsi |
|---|---|
| Platform | Menampilkan hasil untuk Shopee saja, Tokopedia saja, atau keduanya (Semua) |
| Toko | Menampilkan hasil untuk satu toko tertentu |
| Produk | Menampilkan hasil untuk satu produk tertentu. Nama produk ditampilkan bersama `product_id` |

Filter hanya membatasi data yang ditampilkan. Bobot kriteria dan peringkat tetap dihitung dari seluruh dataset, sehingga peringkat suatu produk tidak berubah walaupun filter diganti.

![Menjalankan analisis dan filter](images/04-analisis-dan-filter.jpeg)

### 3.4 Overview

Tab ini memberikan gambaran umum hasil analisis. Halaman ini hanya untuk dibaca, tidak ada yang perlu diisi.

- **Angka ringkasan** di bagian atas: jumlah toko, ulasan, produk, Product-Month, Product-Month berstatus Anomali, dan produk yang diberi peringkat TOPSIS (Alternatif TOPSIS).
- **Kondisi Data:** tabel per toko berisi jumlah ulasan, jumlah produk, jumlah ulasan tanpa tanggal, serta tanggal ulasan pertama dan terakhir. Ulasan tanpa tanggal tetap disimpan, tetapi tidak dipakai untuk membentuk Product-Month.
- **Distribusi Rating:** grafik batang dan tabel jumlah ulasan untuk rating 1 sampai 5 beserta persentasenya.
- **Distribusi Prioritas:** grafik batang dan tabel jumlah produk pada setiap kategori prioritas.

Jumlah produk pada tab ini bisa berbeda dari ringkasan di bagian input. Perbedaan ini terjadi karena sebagian ulasan dikeluarkan saat pra-pemrosesan.

![Tab Overview](images/05-overview.jpeg)

### 3.5 Performa Produk

Tab ini menampilkan perkembangan penilaian satu produk dari bulan ke bulan.

- Pilih produk pada kotak **Pilih produk**. Jika produk sudah dipilih melalui filter Produk di sidebar, produk tersebut langsung ditampilkan.
- Bagian atas menampilkan jumlah Product-Month, jumlah ulasan, rata-rata rating pada bulan terakhir, dan jumlah periode anomali produk tersebut.
- Grafik **Rata-rata Rating per Product-Month** menampilkan rata-rata rating setiap bulan. Bulan berstatus Anomali ditandai dengan simbol **X**.
- Grafik **Volume Ulasan per Product-Month** menampilkan jumlah ulasan setiap bulan.
- Tabel **Fitur Performa per Periode** menampilkan tujuh fitur, skor anomali, dan status setiap bulan.

Jika produk yang dipilih memiliki kurang dari tiga Product-Month, aplikasi menampilkan keterangan bahwa produk tersebut tidak masuk pemodelan.

![Tab Performa Produk (1)](images/06-performa-produk-1.jpeg)

![Tab Performa Produk (2)](images/07-performa-produk-2.jpeg)

### 3.6 Deteksi Anomali

Tab ini menampilkan hasil Isolation Forest untuk setiap Product-Month.

- **Angka ringkasan:** jumlah Product-Month, jumlah yang berstatus Normal dan Anomali, serta **Batas skor (τ)**. Product-Month dengan skor anomali lebih besar daripada τ berstatus Anomali.
- **Tabel hasil deteksi:** berisi toko, produk, periode, tujuh fitur, skor anomali, dan status. Tabel diurutkan dari skor anomali tertinggi.
- Centang **Tampilkan hanya Product-Month anomali** untuk menyembunyikan baris yang berstatus Normal.
- **Anomaly Frequency dan Anomaly Severity:** tabel per produk berisi jumlah periode, jumlah periode anomali, frekuensi anomali, dan rata-rata skor periode anomali.

Skor anomali bernilai 0 sampai 1. Semakin besar skornya, semakin berbeda periode tersebut dari pola umum. Periode anomali tidak selalu berarti rating turun. Periode dengan jumlah ulasan yang jauh lebih banyak dari biasanya juga dapat berstatus Anomali, sehingga pengguna perlu melihat nilai fiturnya.

![Tab Deteksi Anomali](images/08-deteksi-anomali.jpeg)

### 3.7 Prioritas Evaluasi

Tab ini menampilkan hasil akhir aplikasi, yaitu urutan produk yang perlu dievaluasi.

- **Bobot Kriteria (Entropy Weight):** tabel bobot kelima kriteria. Jumlah seluruh bobot adalah 1. Kriteria dengan bobot lebih besar lebih berpengaruh terhadap peringkat.
- **Peringkat Prioritas Evaluasi:** tabel produk yang diurutkan dari nilai TOPSIS tertinggi. Tabel memuat nilai kelima kriteria, jarak ke solusi ideal, nilai TOPSIS, dan kategori prioritas.
- Gunakan kotak **Kategori prioritas** untuk menampilkan satu kategori saja, misalnya hanya produk Sangat Tinggi.
- Pilih produk pada **Lihat detail produk** untuk melihat peringkat, nilai TOPSIS, kategori, dan nilai kelima kriteria produk tersebut.

Kategori prioritas ditentukan dari kuartil nilai TOPSIS:

| Kategori | Ketentuan |
|---|---|
| Sangat Tinggi | Nilai TOPSIS ≥ Q3 |
| Tinggi | Q2 ≤ nilai TOPSIS < Q3 |
| Sedang | Q1 ≤ nilai TOPSIS < Q2 |
| Rendah | Nilai TOPSIS < Q1 |

Produk dengan kategori **Sangat Tinggi** sebaiknya dievaluasi lebih dahulu, misalnya dengan membaca ulasan pada periode anomali atau memeriksa kualitas variasi produknya.

![Tab Prioritas Evaluasi (1)](images/09-prioritas-evaluasi-1.jpeg)

![Tab Prioritas Evaluasi (2)](images/10-prioritas-evaluasi-2.jpeg)

### 3.8 Detail Pengolahan dan Unduh Hasil

Tab ini menampilkan hasil setiap tahap pengolahan. Tab ini berguna untuk memeriksa bagaimana angka pada tab lain diperoleh.

| Sub-tab | Isi |
|---|---|
| Pra-pemrosesan | Jumlah ulasan mentah, ulasan yang dikeluarkan, dan ulasan bersih per toko, serta hasil pemeriksaan `comment_id` Shopee yang berulang |
| Pencocokan Shopee | Jumlah ulasan Shopee yang berhasil memperoleh nama variasi dan status pencocokannya |
| Integrasi | Hasil lima pemeriksaan setelah data digabung, pratinjau 1.000 baris pertama dataset, dan tombol unduh |
| Product-Month | Ringkasan jumlah data pada setiap tahap dan tabel tujuh fitur |
| Isolation Forest | Parameter model, batas skor τ, uji sensitivitas contamination, dan tabel hasil lengkap |
| Model C | Nilai kelima kriteria setiap produk |
| Entropy Weight | Nilai entropi, derajat divergensi, dan bobot setiap kriteria |
| TOPSIS | Pemeriksaan hasil peringkat dan tabel hasil TOPSIS lengkap |

#### Mengunduh hasil

1. Buka tab **Detail Pengolahan**, lalu sub-tab **Integrasi**.
2. Klik **Unduh Dataset_Final (XLSX)** untuk menyimpan dataset hasil integrasi dalam format Excel, atau **Unduh Dataset_Final (CSV)** untuk format CSV.
3. Tabel lain dapat diunduh sebagai CSV dengan mengarahkan kursor ke tabel, lalu mengklik ikon unduh di pojok kanan atas tabel.
4. Grafik dapat disimpan sebagai gambar PNG dengan mengarahkan kursor ke grafik, lalu mengklik ikon kamera.

![Tab Detail Pengolahan](images/11-detail-pengolahan.jpeg)

### 3.9 Pesan yang Mungkin Muncul

| Pesan | Penyebab | Yang perlu dilakukan |
|---|---|---|
| Nama toko wajib diisi. | Kolom nama toko masih kosong | Isi nama toko, lalu klik **Tambahkan Dataset** |
| Pilih minimal satu file. | Belum ada file yang dipilih | Pilih file ulasan terlebih dahulu |
| Data penjualan Shopee belum diunggah. | Platform Shopee dipilih, tetapi file data penjualan tidak ikut diunggah | Pilih file ulasan dan file data penjualan bersama-sama |
| Toko ... sudah ditambahkan. | Toko dengan nama dan platform yang sama sudah ada di daftar | Hapus dataset lama terlebih dahulu bila ingin menggantinya |
| ... ulasan memiliki product_id yang sudah ada pada dataset sebelumnya. | File toko lain kemungkinan ikut terpilih | Periksa kembali file yang diunggah |
| Tidak ada data ulasan yang berhasil dibaca. | Isi file bukan ulasan Shopee atau Tokopedia yang dikenali, atau platform yang dipilih tidak sesuai | Pastikan platform sesuai dengan file yang diunggah |
| File gagal diproses / File/lembar kerja tidak dikenali | Sebagian file rusak, formatnya tidak didukung, atau isinya tidak dikenali | Klik pesan tersebut untuk melihat nama file yang bermasalah, lalu periksa file itu |
| Tidak ada ulasan yang tersisa setelah pra-pemrosesan. | Semua ulasan dikeluarkan saat pembersihan data | Periksa kembali dataset yang diunggah |

---

## 4. Sumber Data

Data yang digunakan adalah ulasan konsumen dari tiga toko fashion pada dua platform e-commerce. Untuk Shopee, data penjualan dari Seller Centre juga digunakan untuk memperoleh nama variasi produk.

| Toko | Platform | Data yang digunakan | Jumlah ulasan mentah | Rentang tanggal ulasan |
|---|---|---|---|---|
| MyMoonStar | Shopee | File ulasan (TXT berisi JSON) dan data penjualan Seller Centre (Excel) | 13.060 | 7 Juni 2022 sampai 26 Agustus 2025 |
| HJM Clothing | Tokopedia | File ulasan (JSON) | 5.739 | 25 Agustus 2025 sampai 25 Agustus 2026 |
| Elavozofc | Tokopedia | File ulasan (JSON) | 3.575 | 25 Agustus 2025 sampai 24 Agustus 2026 |

Tanggal ulasan Tokopedia merupakan tanggal perkiraan yang dihitung dari label waktu relatif terhadap tanggal pengambilan data, yaitu 25 Agustus 2026. Ulasan berlabel "Lebih dari 1 tahun lalu" tidak memiliki tanggal sehingga tidak dipakai dalam analisis per bulan.

> Dataset penelitian tidak disertakan di repository ini. Siapkan file ulasan (dan data penjualan untuk Shopee) sendiri, lalu unggah melalui bagian Input Dataset.

Dari data ulasan tersebut, aplikasi membentuk tujuh fitur untuk setiap Product-Month.

| Fitur | Keterangan |
|---|---|
| `avg_rating` | Rata-rata rating pada bulan tersebut |
| `rating_std` | Simpangan baku rating, menunjukkan seberapa beragam rating dalam satu bulan |
| `low_rating_ratio` | Proporsi ulasan dengan rating 1 atau 2 |
| `positive_rating_ratio` | Proporsi ulasan dengan rating 4 atau 5 |
| `review_volume` | Jumlah ulasan pada bulan tersebut |
| `rating_change` | Selisih rata-rata rating dengan bulan sebelumnya |
| `rating_trend` | Arah perubahan rata-rata rating pada paling banyak tiga bulan terakhir |

Rating 3 dianggap netral, sehingga tidak termasuk rating rendah maupun rating positif.

Lima kriteria (Model C) yang dipakai pada Entropy Weight dan TOPSIS:

| Kode | Kriteria | Kolom |
|---|---|---|
| C1 | Proporsi rating rendah | `low_rating_ratio_overall` |
| C2 | Penurunan rating | `rating_decline` |
| C3 | Variasi rating | `rating_variability` |
| C4 | Frekuensi anomali | `anomaly_frequency` |
| C5 | Tingkat keparahan anomali | `anomaly_severity` |
