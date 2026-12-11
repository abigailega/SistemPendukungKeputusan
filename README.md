# Sistem Pendukung Keputusan Kinerja Produk Fashion

**Deteksi Anomali Penilaian Konsumen Menggunakan Isolation Forest dan Penentuan Prioritas Evaluasi Produk Menggunakan Metode TOPSIS**

| Keterangan | Isi |
|---|---|
| Dikembangkan oleh | Abigail (NIM 535230202) |
| Dosen Pembimbing | Bagus Mulyawan, Dr., S.Kom., M.M. |
| Institusi | Universitas Tarumanagara |
| Aplikasi daring | https://performa-fashion.streamlit.app |

Aplikasi web berbasis [Streamlit](https://streamlit.io) untuk membantu pengelola toko fashion memantau penilaian konsumen terhadap produknya. Aplikasi membaca ulasan dari **Shopee** dan **Tokopedia**, mencari periode ketika penilaian suatu produk berbeda dari pola umum, lalu menyusun daftar produk yang perlu dievaluasi lebih dahulu.

Panduan penggunaan lengkap tersedia di **[docs/MANUAL_PROGRAM.md](docs/MANUAL_PROGRAM.md)**.

---

## Alur Analisis

```
Ulasan → Pra-pemrosesan → Integrasi → Product-Month → Isolation Forest
       → Anomaly Frequency & Severity → Model C → Entropy Weight → TOPSIS → Prioritas Evaluasi
```

1. **Pra-pemrosesan dan integrasi.** Ulasan setiap toko dirapikan, ulasan ganda dihapus, lalu semua toko digabung menjadi satu dataset.
2. **Product-Month.** Ulasan dikelompokkan per produk per bulan dan dihitung tujuh fitur (`avg_rating`, `rating_std`, `low_rating_ratio`, `positive_rating_ratio`, `review_volume`, `rating_change`, `rating_trend`). Produk dengan kurang dari tiga bulan data tidak diikutkan.
3. **Deteksi anomali.** Isolation Forest (200 pohon, `contamination` 0,10, `random_state` 42) memberi skor anomali pada setiap Product-Month. Sepuluh persen skor tertinggi berstatus **Anomali**.
4. **Penentuan prioritas.** Setiap produk dinilai dengan lima kriteria (proporsi rating rendah, penurunan rating, variasi rating, frekuensi anomali, tingkat keparahan anomali). Bobot dihitung dengan **Entropy Weight**, lalu produk diberi peringkat dengan **TOPSIS**.
5. **Kategori prioritas.** Berdasarkan kuartil nilai TOPSIS, produk dibagi menjadi **Sangat Tinggi**, **Tinggi**, **Sedang**, dan **Rendah**.

> Hasil aplikasi merupakan informasi pendukung keputusan dan tidak menggantikan pertimbangan pengelola toko.

---

## Struktur Repository

```
SistemPendukungKeputusan/
├── app.py                      # Source code aplikasi Streamlit
├── requirements.txt            # Daftar pustaka Python beserta versinya
├── README.md                   # Ringkasan dan cara instalasi
└── docs/
    ├── MANUAL_PROGRAM.md       # Manual penggunaan program
    └── images/                 # Tangkapan layar untuk manual
```

---

## Cara Instalasi

### 1. Persyaratan perangkat

| Komponen | Kebutuhan |
|---|---|
| Perangkat keras | Komputer atau laptop. Diuji pada Intel Core i5 generasi ke-11 dengan RAM 16 GB. Layar lebar disarankan karena aplikasi memakai tata letak lebar. |
| Sistem operasi | Windows, macOS, atau Linux |
| Python | **Python 3.12** ([unduh di python.org](https://www.python.org/downloads/)) |
| Peramban | Versi terbaru Microsoft Edge atau Google Chrome |
| Koneksi internet | Diperlukan saat memasang pustaka Python |
| Pustaka Python | `streamlit`, `pandas`, `numpy`, `scipy`, `scikit-learn`, `plotly`, `openpyxl`, `xlrd` (versi tercantum di [requirements.txt](requirements.txt)) |

> Saat memasang Python di Windows, centang **Add python.exe to PATH** pada jendela instalasi.

### 2. Mengunduh source code

**Cara A — menggunakan Git**

```bash
git clone https://github.com/abigailega/SistemPendukungKeputusan.git
cd SistemPendukungKeputusan
```

**Cara B — tanpa Git**

1. Buka https://github.com/abigailega/SistemPendukungKeputusan.
2. Klik **Code → Download ZIP**.
3. Ekstrak file ZIP, lalu buka folder hasil ekstrak.

### 3. Membuat dan mengaktifkan lingkungan virtual

Buka **Command Prompt**, **PowerShell**, atau terminal **Visual Studio Code** di dalam folder aplikasi (folder yang berisi `app.py` dan `requirements.txt`).

```bash
python -m venv .venv
```

Aktifkan lingkungan virtual:

| Sistem | Perintah |
|---|---|
| Windows (Command Prompt / PowerShell) | `.venv\Scripts\activate` |
| macOS / Linux | `source .venv/bin/activate` |

Jika berhasil, awalan `(.venv)` muncul di baris perintah.

### 4. Memasang pustaka

```bash
pip install -r requirements.txt
```

### 5. Menjalankan aplikasi

```bash
streamlit run app.py
```

Peramban akan terbuka otomatis di alamat **http://localhost:8501**. Jika tidak, buka alamat tersebut secara manual.

![Menjalankan aplikasi dengan streamlit run app.py](docs/images/01-menjalankan-streamlit.png)

Untuk menghentikan aplikasi, tekan **Ctrl + C** pada terminal.

Untuk menjalankan aplikasi lagi di lain waktu, cukup buka folder aplikasi, aktifkan lingkungan virtual (langkah 3), lalu jalankan `streamlit run app.py`. Pemasangan pustaka tidak perlu diulang.

### 6. Menggunakan aplikasi tanpa instalasi

Aplikasi juga dapat dibuka tanpa memasang Python melalui **https://performa-fashion.streamlit.app** menggunakan Microsoft Edge atau Google Chrome.

### Kendala instalasi yang umum

| Kendala | Solusi |
|---|---|
| `python` tidak dikenali sebagai perintah | Python belum masuk PATH. Pasang ulang Python dan centang **Add python.exe to PATH**, atau gunakan `py -3.12 -m venv .venv` di Windows. |
| PowerShell menolak menjalankan `activate` (*running scripts is disabled*) | Jalankan `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, lalu aktifkan ulang. Atau gunakan Command Prompt. |
| `pip install` gagal memasang `scipy`/`numpy` | Pastikan versi Python adalah 3.12 (`python --version`) dan koneksi internet tersedia. |
| `streamlit` tidak dikenali | Lingkungan virtual belum aktif. Ulangi langkah 3, atau jalankan `python -m streamlit run app.py`. |
| Port 8501 sudah dipakai | Jalankan di port lain: `streamlit run app.py --server.port 8502`. |

---

## Penggunaan Singkat

1. **Tambahkan dataset per toko** pada bagian *Input Dataset*:
   - **Shopee:** pilih platform Shopee, isi nama toko, unggah file ulasan (JSON/TXT) **bersama** file data penjualan Seller Centre (XLSX/XLS/CSV), lalu klik **Tambahkan Dataset**.
   - **Tokopedia:** pilih platform Tokopedia, isi nama toko, isi tanggal pengambilan data ulasan, unggah file ulasan (JSON/TXT), lalu klik **Tambahkan Dataset**.
2. Ulangi untuk setiap toko, lalu klik **Jalankan Analisis**.
3. Lihat hasil pada lima tab: **Overview**, **Performa Produk**, **Deteksi Anomali**, **Prioritas Evaluasi**, dan **Detail Pengolahan**.
4. Unduh dataset hasil integrasi melalui tab **Detail Pengolahan → Integrasi**.

Penjelasan setiap tampilan, filter, dan pesan kesalahan ada di **[Manual Program](docs/MANUAL_PROGRAM.md)**.
