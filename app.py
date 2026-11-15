# app.py
# Sistem Pendukung Keputusan Kinerja Produk Fashion
#
# Aplikasi ini membaca ulasan konsumen dari Shopee dan Tokopedia, mengubahnya
# menjadi data per produk per bulan (Product-Month), lalu mencari periode yang
# polanya menyimpang dengan Isolation Forest. Hasil deteksi tersebut digabung
# dengan kriteria rating dan diberi peringkat dengan Entropy Weight-TOPSIS,
# sehingga pengelola toko dapat melihat produk mana yang perlu dievaluasi
# lebih dahulu.


import io                                # Menyimpan file di memori, misalnya file Excel yang akan diunduh
import json                              # Membaca isi file JSON hasil scraping ulasan
import re                                # Mencari dan merapikan pola teks, misalnya spasi ganda dan format tanggal
from pathlib import Path                 # Mengambil nama dan ekstensi file yang diunggah
from collections import defaultdict      # Mengelompokkan baris penjualan berdasarkan nomor pesanan
from datetime import date                # Menentukan tanggal acuan bawaan untuk label waktu Tokopedia

import numpy as np                       # Perhitungan angka, seperti rata-rata, akar, logaritma, dan persentil
import pandas as pd                      # Mengolah data dalam bentuk tabel (DataFrame)
import streamlit as st                   # Membuat tampilan website, seperti halaman, tombol, tabel, dan filter
import plotly.express as px              # Membuat grafik interaktif di dashboard

from sklearn.ensemble import IsolationForest   # Model Isolation Forest untuk mendeteksi anomali

# ------------------------------------------------------------
# Pengaturan halaman dan parameter model
# ------------------------------------------------------------

st.set_page_config(page_title="Product Performance DSS", page_icon="📊", layout="wide")

# Parameter Isolation Forest dan syarat minimal jumlah bulan per produk.
RANDOM_STATE = 42
IF_N_ESTIMATORS = 200
IF_CONTAMINATION = 0.10
MIN_PERIODS = 3

# Tanggal pengambilan data ulasan Tokopedia pada penelitian ini. Nilai ini menjadi
# isian bawaan di halaman input dan dapat diganti bila data diambil pada tanggal lain.
DEFAULT_TANGGAL_PENGAMBILAN = date(2026, 8, 25)

# Lima kriteria Model C yang dipakai pada Entropy Weight dan TOPSIS.
MODEL_C = [
    "low_rating_ratio_overall",
    "rating_decline",
    "rating_variability",
    "anomaly_frequency",
    "anomaly_severity",
]

# Tujuh fitur Product-Month yang menjadi masukan Isolation Forest.
IF_FEATURES = [
    "avg_rating",
    "rating_std",
    "low_rating_ratio",
    "positive_rating_ratio",
    "review_volume",
    "rating_change",
    "rating_trend",
]


# ------------------------------------------------------------
# Fungsi bantu umum
# ------------------------------------------------------------

def clean_string(value):
    """Mengubah nilai apa pun menjadi teks tanpa spasi di awal dan akhir. Nilai kosong
    (None atau NaN) menjadi teks kosong.
    """
    if value is None:
        return ""

    try:
        if pd.isna(value):
            return ""
    except Exception:
        pass

    return str(value).strip()


# Teks yang dianggap sebagai nilai kosong.
MISSING_TOKENS = {"", "nan", "none", "null", "nat", "<na>"}


def normalize_id(value):
    """Merapikan nilai ID agar disimpan sebagai teks.

    Akhiran ".0" yang muncul ketika ID terbaca sebagai angka dibuang, dan nilai
    seperti "nan" atau "None" dianggap kosong. Huruf tidak diubah supaya ID tetap
    sama dengan data asal.
    """
    value = clean_string(value)

    if value.lower() in MISSING_TOKENS:
        return ""

    if re.fullmatch(r"\d+\.0", value):
        value = value[:-2]

    return value.strip()


def normalize_text(value):
    """Membuat versi teks yang seragam untuk keperluan pencocokan.

    Teks dijadikan huruf kecil, spasi tak terputus diganti spasi biasa, dan
    spasi ganda disatukan. Hasilnya hanya dipakai sebagai kunci pembanding,
    bukan untuk mengganti nilai yang disimpan.
    """
    value = clean_string(value).lower()
    value = value.replace("\u00a0", " ")
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def clean_text_value(value):
    """Membersihkan teks biasa. Teks yang isinya kosong atau "nan" dianggap tidak ada."""
    value = clean_string(value)
    if value.lower() in MISSING_TOKENS:
        return ""
    return value


def to_integer_rating(series):
    """Mengubah kolom rating menjadi bilangan bulat 1 sampai 5.

    Nilai yang bukan angka, bukan bilangan bulat, atau di luar 1 sampai 5
    dianggap tidak valid dan dikosongkan.
    """
    numeric = pd.to_numeric(series, errors="coerce")
    valid = numeric.notna() & (numeric == np.floor(numeric)) & numeric.between(1, 5)
    return numeric.where(valid).astype("Int64")


def parse_absolute_date(value):
    """Membaca tanggal yang ditulis lengkap, misalnya 2025-03-01 atau 01/03/2025.

    Format tahun-bulan-hari dibaca lebih dahulu supaya tidak tertukar. Format
    lain dibaca dengan anggapan hari ditulis di depan, sesuai kebiasaan di
    Indonesia. Teks yang bukan tanggal menghasilkan NaT.
    """
    text = clean_text_value(value)
    if not text:
        return pd.NaT

    if re.match(r"^\d{4}-\d{1,2}-\d{1,2}", text):
        parsed = pd.to_datetime(text, errors="coerce", format="ISO8601")
    elif re.match(r"^\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}", text):
        parsed = pd.to_datetime(text, errors="coerce", dayfirst=True)
    else:
        return pd.NaT

    if pd.isna(parsed):
        return pd.NaT

    if getattr(parsed, "tzinfo", None) is not None:
        parsed = parsed.tz_convert("UTC").tz_localize(None)

    return parsed


def normalize_column_name(value):
    """Menyeragamkan nama kolom (huruf kecil, spasi rapi) agar mudah dicari."""
    value = clean_string(value).lower()
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def first_existing_column(df, candidates):
    """Mencari kolom pertama yang tersedia dari beberapa kemungkinan nama.

    Dipakai karena nama kolom pada file Shopee, Tokopedia, dan file yang sudah
    dirapikan bisa berbeda. Pencarian tidak membedakan huruf besar dan kecil.
    """
    if df is None or df.empty:
        return None

    lookup = {normalize_column_name(c): c for c in df.columns}

    for candidate in candidates:
        key = normalize_column_name(candidate)

        if key in lookup:
            return lookup[key]

    return None


def fmt_int(value):
    """Menampilkan bilangan bulat dengan titik sebagai pemisah ribuan, misalnya 20.509."""
    return f"{int(value):,}".replace(",", ".")


def fmt_dec(value, digits=6):
    """Menampilkan bilangan desimal dengan koma, misalnya 0,535922."""
    return f"{float(value):.{digits}f}".replace(".", ",")


def parse_date_series(series):
    """Membaca kolom tanggal pada data penjualan Shopee."""
    text = series.map(clean_text_value)
    iso = pd.to_datetime(text.where(text.str.match(r"^\d{4}-")), errors="coerce", format="ISO8601")
    other_mask = iso.isna() & text.ne("")
    if other_mask.any():
        iso.loc[other_mask] = pd.to_datetime(
            text[other_mask], errors="coerce", dayfirst=True, format="mixed"
        )
    return iso


def safe_numeric(series):
    """Mengubah kolom menjadi angka. Nilai yang tidak bisa diubah menjadi NaN."""
    return pd.to_numeric(series, errors="coerce")


# ------------------------------------------------------------
# Nama toko dan platform
# ------------------------------------------------------------

def infer_shop_from_filename(filename):
    """Mengambil nama toko dari nama file. Hanya dipakai bila nama toko tidak diisi."""
    stem = Path(filename).stem
    stem = re.sub(r"[_\-]+", " ", stem).strip()
    return stem if stem else "Toko Tidak Diketahui"


def infer_platform_from_filename(filename):
    """Menebak platform dari nama file. Hanya dipakai bila platform tidak dipilih."""
    name = clean_string(filename).lower()

    if any(token in name for token in ["shopee"]):
        return "Shopee"

    if any(token in name for token in ["tokopedia"]):
        return "Tokopedia"

    return ""


def normalize_shop_name(shop):
    """Merapikan nama toko tanpa mengubah penulisannya."""
    return clean_string(shop)


# ------------------------------------------------------------
# Membaca file JSON
# ------------------------------------------------------------

def read_json_objects(file_bytes):
    """Membaca isi file JSON atau TXT menjadi daftar objek.

    File hasil scraping bisa berisi satu objek, satu array, atau beberapa objek
    JSON yang ditulis berurutan dalam satu file. Ketiga bentuk itu didukung.
    """
    text = file_bytes.decode("utf-8-sig", errors="ignore").strip()

    if not text:
        return []

    try:
        parsed = json.loads(text)

        if isinstance(parsed, list):
            return parsed

        if isinstance(parsed, dict):
            return [parsed]

    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    objects = []
    pos = 0

    while pos < len(text):
        while pos < len(text) and text[pos].isspace():
            pos += 1

        if pos >= len(text):
            break

        try:
            obj, next_pos = decoder.raw_decode(text, pos)

            objects.append(obj)
            pos = next_pos

        except json.JSONDecodeError as exc:
            raise ValueError(f"JSON tidak dapat dibaca pada posisi {pos}: {exc}")

    return objects


# ------------------------------------------------------------
# Membaca ulasan Shopee
# ------------------------------------------------------------

def extract_shopee_records(obj):
    """Mengambil daftar ulasan dari satu objek JSON Shopee.

    Ulasan Shopee umumnya berada di dalam {"data": {"list": [...]}}, tetapi
    beberapa bentuk lain juga dicek agar file tetap terbaca.
    """
    if not isinstance(obj, dict):
        return []

    data = obj.get("data")

    if isinstance(data, dict):
        for key in ["list", "reviews", "items", "data"]:
            value = data.get(key)

            if isinstance(value, list):
                return [x for x in value if isinstance(x, dict)]

    if isinstance(data, list):
        return [x for x in data if isinstance(x, dict)]

    for key in ["list", "reviews", "items"]:
        value = obj.get(key)

        if isinstance(value, list):
            return [x for x in value if isinstance(x, dict)]

    markers = {"comment_id", "rating_star", "order_sn", "product_name"}

    if len(markers.intersection(obj.keys())) >= 3:
        return [obj]

    return []


def parse_shopee_json(file_bytes, filename):
    """Membaca file ulasan Shopee dan mengubahnya menjadi DataFrame."""
    records = []

    for obj in read_json_objects(file_bytes):
        records.extend(extract_shopee_records(obj))

    if not records:
        return pd.DataFrame()

    df = pd.json_normalize(records)

    df["_source_file"] = filename

    return df


# ------------------------------------------------------------
# Membaca ulasan Tokopedia
# ------------------------------------------------------------

def is_tokopedia_review_object(obj):
    """Memeriksa apakah sebuah objek JSON merupakan satu ulasan Tokopedia.

    Sebuah objek dianggap ulasan bila memiliki product.productID,
    product.productName, rating, dan reviewTime.
    """
    if not isinstance(obj, dict):
        return False

    product = obj.get("product")

    if not isinstance(product, dict):
        return False

    return (
        product.get("productID") is not None
        and product.get("productName") is not None
        and obj.get("rating") is not None
        and obj.get("reviewTime") is not None
    )


def collect_tokopedia_records(obj):
    """Mencari semua ulasan Tokopedia di dalam objek JSON.

    Pencarian dilakukan ke dalam (rekursif) sehingga ulasan tetap ditemukan
    walaupun dibungkus beberapa lapis objek.
    """
    if isinstance(obj, list):
        result = []

        for item in obj:
            result.extend(collect_tokopedia_records(item))

        return result

    if not isinstance(obj, dict):
        return []

    if is_tokopedia_review_object(obj):
        return [obj]

    result = []

    for key in ["data", "list", "reviews", "items", "result", "results"]:
        value = obj.get(key)

        if isinstance(value, (dict, list)):
            result.extend(collect_tokopedia_records(value))

    return result


def parse_tokopedia_json(file_bytes, filename):
    """Membaca file ulasan Tokopedia dan mengubahnya menjadi DataFrame."""
    records = []

    for obj in read_json_objects(file_bytes):
        records.extend(collect_tokopedia_records(obj))

    if not records:
        return pd.DataFrame()

    df = pd.json_normalize(records)

    df["_source_file"] = filename

    return df


# ------------------------------------------------------------
# Membaca file CSV dan Excel
# ------------------------------------------------------------

def read_tables(file_bytes, filename):
    """Membaca file CSV atau Excel. Setiap sheet Excel yang berisi data dibaca
    terpisah, dan semua kolom dibaca sebagai teks agar ID tidak berubah.
    """
    ext = Path(filename).suffix.lower()

    try:
        if ext == ".csv":
            df = pd.read_csv(io.BytesIO(file_bytes), dtype=str, low_memory=False)

            return [(filename, "CSV", df)]

        if ext in [".xlsx", ".xls"]:
            excel = pd.ExcelFile(io.BytesIO(file_bytes))

            result = []

            for sheet in excel.sheet_names:
                df = pd.read_excel(excel, sheet_name=sheet, dtype=str)

                if not df.empty:
                    result.append((filename, sheet, df))

            return result

    except Exception:
        return []

    return []


# ------------------------------------------------------------
# Mengenali isi tabel
# ------------------------------------------------------------

def looks_like_standard_review(df):
    """Mengecek apakah tabel berisi ulasan yang kolomnya sudah dirapikan."""
    if df is None or df.empty:
        return False

    cols = {normalize_column_name(c) for c in df.columns}

    required = {"review_id", "product_id", "product_name", "rating"}

    return required.issubset(cols)


def looks_like_shopee_sales(df):
    """Mengecek apakah tabel berisi data penjualan Shopee.

    Data dari Seller Centre dikenali dari kolom "No. Pesanan" dan "Nama Produk".
    """
    if df is None or df.empty:
        return False

    cols = {normalize_column_name(c) for c in df.columns}

    if {"no. pesanan", "nama produk"}.issubset(cols):
        return True

    if {"order_sn", "product_name", "quantity"}.issubset(cols):
        return True

    return False


# ------------------------------------------------------------
# Tanggal ulasan
# ------------------------------------------------------------

def convert_unix_timestamp(value):
    """Mengubah waktu Unix (ctime pada ulasan Shopee) menjadi tanggal.

    Nilai dalam detik maupun milidetik sama-sama dapat dibaca.
    """
    if value is None:
        return pd.NaT

    try:
        if pd.isna(value):
            return pd.NaT
    except Exception:
        pass

    try:
        number = float(value)

        if number <= 0:
            return pd.NaT

        if number >= 1e11:
            return pd.to_datetime(number, unit="ms", errors="coerce")

        return pd.to_datetime(number, unit="s", errors="coerce")

    except Exception:
        return pd.NaT


def subtract_months(reference, months):
    """Mengurangi tanggal sebanyak beberapa bulan kalender.

    Jika tanggalnya tidak ada pada bulan tujuan, dipakai tanggal terakhir bulan
    tersebut. Contoh: 31 Agustus dikurangi 1 bulan menjadi 31 Juli, sedangkan
    31 Maret dikurangi 1 bulan menjadi 28 atau 29 Februari.
    """
    ref = pd.Timestamp(reference)

    month = ref.month - months
    year = ref.year

    while month <= 0:
        month += 12
        year -= 1

    day = min(ref.day, pd.Timestamp(year=year, month=month, day=1).days_in_month)

    return pd.Timestamp(year=year, month=month, day=day)


def parse_relative_time(value, reference_date):
    """Mengubah label waktu Tokopedia seperti "3 bulan lalu" menjadi tanggal.

    Perhitungan memakai tanggal acuan, yaitu tanggal data diambil:
    - "Hari ini", "... jam lalu", "... menit lalu", "... detik lalu": tanggal acuan
    - "N hari lalu": tanggal acuan dikurangi N hari
    - "N minggu lalu": tanggal acuan dikurangi 7 x N hari
    - "N bulan lalu": tanggal acuan dikurangi N bulan kalender
    Label lain, termasuk "Lebih dari 1 tahun lalu", tidak dapat ditentukan
    tanggalnya sehingga dibiarkan kosong.
    """
    text = re.sub(r"\s+", " ", clean_string(value).lower()).strip()

    if not text:
        return pd.NaT

    ref = pd.Timestamp(reference_date).normalize()

    if text == "hari ini":
        return ref

    match = re.fullmatch(r"(\d+) (detik|menit|jam|hari|minggu|bulan) (yang )?lalu", text)

    if not match:
        return pd.NaT

    number = int(match.group(1))
    unit = match.group(2)

    if unit in ["detik", "menit", "jam"]:
        return ref

    if unit == "hari":
        return ref - pd.Timedelta(days=number)

    if unit == "minggu":
        return ref - pd.Timedelta(days=7 * number)

    return subtract_months(ref, number)


def build_review_date(ctime_series, review_time_series, explicit_date_series, reference_date):
    """Menentukan review_date untuk setiap ulasan.

    Urutan sumber yang dipakai:
    1. kolom review_date bila file sudah memilikinya;
    2. ctime dari Shopee;
    3. review_time yang sudah berupa tanggal;
    4. label waktu relatif Tokopedia.
    """
    result = []

    for ctime, relative, explicit in zip(ctime_series, review_time_series, explicit_date_series):
        if isinstance(explicit, pd.Timestamp) and pd.notna(explicit):
            result.append(explicit)
            continue

        parsed = parse_absolute_date(explicit)
        if pd.notna(parsed):
            result.append(parsed)
            continue

        parsed_ctime = convert_unix_timestamp(ctime)

        if pd.notna(parsed_ctime):
            result.append(parsed_ctime)
            continue

        text = clean_string(relative)

        absolute = parse_absolute_date(text)
        if pd.notna(absolute):
            result.append(absolute)
            continue

        result.append(parse_relative_time(text, reference_date))

    return pd.to_datetime(
        pd.Series(result, index=review_time_series.index, dtype="object"), errors="coerce"
    )


# ------------------------------------------------------------
# Standardisasi data ulasan
# ------------------------------------------------------------

def standardize_review_dataframe(df, platform, shop_name, reference_date):
    """Mengubah data ulasan mentah menjadi susunan kolom yang sama untuk semua toko.

    Nama kolom asli Shopee dan Tokopedia berbeda, sehingga setiap kolom dicari
    dari beberapa kemungkinan nama. Hasilnya berisi atribut standar ditambah
    beberapa kolom bantu (diawali garis bawah) untuk tahap pencocokan dan
    pemeriksaan duplikat.
    """
    if df is None or df.empty:
        return pd.DataFrame()

    raw = df.copy()

    # Nama kolom yang mungkin dipakai pada data Tokopedia.
    if platform == "Tokopedia":
        review_id_col = first_existing_column(raw, ["id", "review_id", "reviewID"])

        product_id_col = first_existing_column(
            raw, ["product.productID", "productID", "product_id"]
        )

        product_name_col = first_existing_column(
            raw, ["product.productName", "productName", "product_name"]
        )

        variant_id_col = first_existing_column(
            raw, ["product.productVariant.variantID", "variantID", "variant_id"]
        )

        variant_name_col = first_existing_column(
            raw, ["product.productVariant.variantName", "variantName", "variant_name"]
        )

        rating_col = first_existing_column(raw, ["rating", "rating_star"])

        review_time_col = first_existing_column(
            raw, ["reviewTime", "review_time", "review_time_original", "time"]
        )

        explicit_date_col = first_existing_column(raw, ["review_date", "reviewDate"])

        review_text_col = first_existing_column(raw, ["reviewText", "review_text", "comment"])

        shop_col = first_existing_column(raw, ["shop_name", "shop"])

        if shop_col:
            detected_shop = raw[shop_col].dropna().astype(str).replace("", np.nan).dropna()

            if not detected_shop.empty:
                shop_name = normalize_shop_name(detected_shop.iloc[0])

    else:
        # Nama kolom yang mungkin dipakai pada data Shopee.
        review_id_col = first_existing_column(raw, ["comment_id", "cmtid", "review_id", "reviewID"])

        product_id_col = first_existing_column(
            raw, ["product_id", "itemid", "productID", "item_id"]
        )

        product_name_col = first_existing_column(raw, ["product_name", "productName"])

        variant_id_col = first_existing_column(raw, ["variant_id", "modelid", "model_id"])

        variant_name_col = first_existing_column(
            raw, ["model_name", "nama_variasi", "variant_name", "variation"]
        )

        rating_col = first_existing_column(raw, ["rating_star", "rating"])

        order_sn_col = first_existing_column(raw, ["order_sn", "orderSN", "order_sn"])

        review_time_col = first_existing_column(
            raw, ["review_time", "reviewTime", "comment_date", "time"]
        )

        ctime_col = first_existing_column(raw, ["ctime", "timestamp", "review_timestamp"])

        explicit_date_col = first_existing_column(raw, ["review_date", "reviewDate"])

        review_text_col = first_existing_column(raw, ["comment", "review_text", "reviewText"])

        shop_col = first_existing_column(raw, ["shop_name", "shop"])

        if shop_col:
            detected_shop = raw[shop_col].dropna().astype(str).replace("", np.nan).dropna()

            if not detected_shop.empty:
                shop_name = normalize_shop_name(detected_shop.iloc[0])

    # Tiga kolom ini wajib ada. Tanpa salah satunya data tidak bisa dianalisis.
    if product_name_col is None:
        raise ValueError(f"product_name tidak ditemukan untuk {platform}.")

    if product_id_col is None:
        raise ValueError(f"product_id tidak ditemukan untuk {platform}.")

    if rating_col is None:
        raise ValueError(f"rating tidak ditemukan untuk {platform}.")

    def _col(candidates):
        """Mencari kolom pada data mentah."""
        return first_existing_column(raw, candidates)

    def _ids(col):
        """Mengambil kolom ID sebagai teks, atau teks kosong bila kolomnya tidak ada."""
        return raw[col].map(normalize_id) if col else ""

    def _texts(col):
        """Mengambil kolom teks yang sudah dibersihkan, atau teks kosong bila kolomnya
        tidak ada.
        """
        return raw[col].map(clean_text_value) if col else ""

    # Kolom tambahan yang boleh tidak ada.
    reviewer_id_col = _col(["reviewer_id", "reviewerID", "user_id", "userid"])
    reviewer_name_col = _col(["reviewer_name", "reviewerName", "user_name", "username"])
    order_id_col = _col(["order_id", "orderid"]) if platform == "Shopee" else None
    model_id_col = _col(["model_id", "modelid"]) if platform == "Shopee" else None
    item_id_col = _col(["item_id", "itemid"]) if platform == "Shopee" else None
    model_name_col = _col(["model_name"]) if platform == "Shopee" else None

    # Susun ulang data ke dalam atribut standar.
    result = pd.DataFrame(index=raw.index)

    shop_value = clean_string(shop_name) or "Toko Tidak Diketahui"

    result["shop_name"] = shop_value
    result["review_id"] = _ids(review_id_col)
    result["product_id"] = raw[product_id_col].map(normalize_id)
    result["product_name"] = raw[product_name_col].map(clean_text_value)

    if platform == "Shopee":
        # Shopee tidak punya variant_id, dan nama variasinya diambil dari data
        # penjualan pada tahap pencocokan. Kolom variant_name hanya diisi bila
        # file yang diunggah sudah memilikinya.
        result["variant_id"] = (
            _ids(variant_id_col)
            if (variant_id_col and normalize_column_name(variant_id_col) == "variant_id")
            else ""
        )
        standard_variant_col = _col(["variant_name", "variant_name_from_sales"])
        result["variant_name"] = _texts(standard_variant_col)
    else:
        result["variant_id"] = _ids(variant_id_col)
        result["variant_name"] = _texts(variant_name_col)

    result["rating"] = to_integer_rating(raw[rating_col])
    result["review_text"] = raw[review_text_col].map(clean_string) if review_text_col else ""
    result["review_time"] = (
        raw[review_time_col].map(clean_text_value)
        if review_time_col and platform == "Tokopedia"
        else ""
    )

    # Sumber tanggal: ctime untuk Shopee, label waktu relatif untuk Tokopedia.
    if platform == "Shopee":
        ctime = raw[ctime_col] if ctime_col else pd.Series(np.nan, index=raw.index)
        relative_source = (
            raw[review_time_col].map(clean_text_value)
            if review_time_col
            else pd.Series("", index=raw.index)
        )
    else:
        ctime = pd.Series(np.nan, index=raw.index)
        relative_source = result["review_time"]

    explicit_date = (
        raw[explicit_date_col] if explicit_date_col else pd.Series(np.nan, index=raw.index)
    )

    result["review_date"] = build_review_date(ctime, relative_source, explicit_date, reference_date)

    result["reviewer_id"] = _ids(reviewer_id_col)
    result["reviewer_name"] = _texts(reviewer_name_col)
    result["order_id"] = _ids(order_id_col)
    result["order_sn"] = _ids(order_sn_col) if platform == "Shopee" else ""
    result["data_source"] = shop_value
    result["platform"] = platform

    # Kolom bantu untuk pemeriksaan comment_id Shopee yang berulang.
    result["_ctime"] = _ids(ctime_col) if platform == "Shopee" and ctime_col else ""
    result["_model_id"] = _ids(model_id_col)
    result["_item_id"] = _ids(item_id_col)
    result["_model_name"] = _texts(model_name_col)

    # Bulan ulasan (YYYY-MM) dan kunci teks untuk pencocokan.
    result["period"] = result["review_date"].dt.to_period("M").astype("string")

    result["_order_sn_key"] = result["order_sn"].map(normalize_text)
    result["_product_name_key"] = result["product_name"].map(normalize_text)

    return result.reset_index(drop=True)


# ------------------------------------------------------------
# Data penjualan dan pencocokan variasi Shopee
# ------------------------------------------------------------

def standardize_sales(df, source_file, sheet_name, shop_name=""):
    """Merapikan data penjualan Shopee.

    Kolom yang diambil hanya yang dibutuhkan untuk mencari variasi produk,
    yaitu nomor pesanan, nama produk, nama variasi, jumlah, dan tanggal pesanan.
    Baris tanpa nomor pesanan dibuang.
    """
    if df is None or df.empty:
        return pd.DataFrame()

    order_col = first_existing_column(df, ["No. Pesanan", "Order SN", "order_sn"])
    product_col = first_existing_column(df, ["Nama Produk", "Product Name", "product_name"])
    variant_col = first_existing_column(
        df, ["Nama Variasi", "Variation", "Variant Name", "variant_name"]
    )
    qty_col = first_existing_column(df, ["Jumlah", "Quantity", "qty", "quantity"])
    date_col = first_existing_column(
        df,
        [
            "Waktu Pesanan Dibuat",
            "Waktu Pesanan",
            "Order Time",
            "Order Date",
            "order_time",
            "order_date",
        ],
    )

    if order_col is None:
        raise ValueError("Kolom No. Pesanan/order_sn tidak ditemukan.")
    if product_col is None:
        raise ValueError("Kolom Nama Produk/product_name tidak ditemukan.")

    result = pd.DataFrame(index=df.index)
    result["platform"] = "Shopee"
    result["shop_name"] = clean_string(shop_name) or "Toko Tidak Diketahui"
    result["order_sn"] = df[order_col].map(normalize_id)
    result["product_name"] = df[product_col].map(clean_text_value)
    result["variant_name"] = df[variant_col].map(clean_text_value) if variant_col else ""
    result["quantity"] = safe_numeric(df[qty_col]).fillna(0) if qty_col else 0
    result["order_date"] = parse_date_series(df[date_col]) if date_col else pd.NaT
    result["period"] = result["order_date"].dt.to_period("M").astype("string")
    result["_order_sn_key"] = result["order_sn"].map(normalize_text)
    result["_product_name_key"] = result["product_name"].map(normalize_text)
    result["_sales_source_file"] = source_file
    result["_sales_sheet"] = sheet_name

    # Baris tanpa nomor pesanan tidak bisa dicocokkan, sehingga dibuang.
    result = result[result["order_sn"].ne("")]

    return result.reset_index(drop=True)


def match_shopee_reviews_to_sales(reviews, sales):
    """Mencari nama variasi produk untuk setiap ulasan Shopee dari data penjualan.

    Ulasan Shopee tidak menyimpan nama variasi, sehingga diambil dari data
    penjualan dengan dua langkah:
    1. cari pesanan yang order_sn-nya sama dengan ulasan;
    2. dari barang-barang dalam pesanan itu, pilih yang nama produknya paling
       mirip dengan nama produk pada ulasan.

    Skor kemiripan nama produk:
    100 = sama persis
     80 = salah satu nama merupakan bagian dari nama lainnya
     70, 60, 40 = indeks Jaccard kata minimal 0,80; 0,60; 0,40
      0 = tidak mirip

    Pencocokan dilakukan di dalam toko yang sama supaya nomor pesanan dari
    toko lain tidak ikut terambil. Fungsi mengembalikan data ulasan beserta
    ringkasan hasil pencocokan.
    """
    df = reviews.copy()

    df["variation_match_status"] = False
    df["variation_match_method"] = "not_applicable"
    df["variant_name_from_sales"] = ""
    df["sales_source_file"] = ""
    df["match_status"] = "NOT_APPLICABLE"
    df["match_method"] = "NONE"
    df["match_product_score"] = np.nan
    df["match_sales_rows"] = 0
    df["match_matched_product_rows"] = 0
    df["match_candidate_rows"] = 0

    shopee_mask = df["platform"].eq("Shopee")

    # Ulasan Tokopedia sudah memiliki variasi, jadi tidak ikut dicocokkan.
    df.loc[~shopee_mask, "variation_match_status"] = True
    df.loc[~shopee_mask, "variation_match_method"] = "not_applicable_tokopedia"

    stats = {
        "shopee_reviews": int(shopee_mask.sum()),
        "matched": 0,
        "unmatched": 0,
        "match_percentage": 0.0,
        "order_not_found": 0,
        "product_not_found": 0,
        "product_match_variant_empty": 0,
        "no_order_sn": 0,
        "multiple_sales_rows": 0,
        "single_sales_row": 0,
        "matched_single_variant": 0,
        "matched_multiple_variant": 0,
        "tokopedia_reviews": int((~shopee_mask).sum()),
        "status_counts": {},
    }

    if sales is None or sales.empty or not shopee_mask.any():
        stats["unmatched"] = stats["shopee_reviews"]
        stats["status_counts"] = df.loc[shopee_mask, "match_status"].value_counts().to_dict()
        return df, stats

    sales_df = sales.copy()

    # Pastikan kolom kunci tersedia, termasuk bila data penjualan berasal dari
    # file yang sudah dirapikan sebelumnya.
    if "_order_sn_key" not in sales_df.columns:
        source_order = sales_df["order_sn"] if "order_sn" in sales_df.columns else ""
        sales_df["_order_sn_key"] = source_order.map(normalize_text)

    if "_product_name_key" not in sales_df.columns:
        source_product = sales_df["product_name"] if "product_name" in sales_df.columns else ""
        sales_df["_product_name_key"] = source_product.map(normalize_text)

    if "variant_name" not in sales_df.columns:
        sales_df["variant_name"] = ""

    if "_sales_source_file" not in sales_df.columns:
        sales_df["_sales_source_file"] = ""

    sales_df["_order_sn_norm"] = sales_df["_order_sn_key"].map(normalize_text)
    sales_df["_product_name_norm"] = sales_df["_product_name_key"].map(normalize_text)
    sales_df["_variant_name_clean"] = sales_df["variant_name"].map(clean_string)

    sales_shop_col = "shop_name" if "shop_name" in sales_df.columns else None

    # Kelompokkan baris penjualan berdasarkan (toko, nomor pesanan) agar
    # pencarian per ulasan lebih cepat.
    sales_by_scope_order = defaultdict(list)

    for sales_idx, sales_row in sales_df.iterrows():
        order_key = clean_string(sales_row["_order_sn_norm"])
        if not order_key:
            continue

        if sales_shop_col:
            shop_key = normalize_text(sales_row[sales_shop_col])
        else:
            shop_key = ""

        sales_by_scope_order[(shop_key, order_key)].append(sales_idx)

    def _score(review_product, sales_product):
        """Menghitung skor kemiripan dua nama produk."""
        review_product = normalize_text(review_product)
        sales_product = normalize_text(sales_product)

        if not review_product or not sales_product:
            return 0

        if review_product == sales_product:
            return 100

        if review_product in sales_product or sales_product in review_product:
            return 80

        review_tokens = set(review_product.split())
        sales_tokens = set(sales_product.split())

        if not review_tokens or not sales_tokens:
            return 0

        union = review_tokens | sales_tokens
        intersection = review_tokens & sales_tokens
        jaccard = len(intersection) / len(union)

        if jaccard >= 0.80:
            return 70
        if jaccard >= 0.60:
            return 60
        if jaccard >= 0.40:
            return 40
        return 0

    for idx, row in df.loc[shopee_mask].iterrows():
        order_key = normalize_text(row.get("_order_sn_key", row.get("order_sn", "")))
        review_product = normalize_text(row.get("_product_name_key", row.get("product_name", "")))

        if not order_key:
            df.loc[idx, "match_status"] = "NO_ORDER_SN"
            df.loc[idx, "match_method"] = "NONE"
            stats["no_order_sn"] += 1
            continue

        if sales_shop_col:
            review_shop_key = normalize_text(row.get("shop_name", ""))
        else:
            review_shop_key = ""

        scoped_key = (review_shop_key, order_key)
        candidates = sales_by_scope_order.get(scoped_key, [])

        if not candidates:
            df.loc[idx, "match_status"] = "ORDER_NOT_FOUND"
            df.loc[idx, "match_method"] = "NONE"
            stats["order_not_found"] += 1
            continue

        order_rows = sales_df.loc[candidates].copy()
        sales_row_count = len(order_rows)

        order_rows["_product_score"] = order_rows["_product_name_norm"].map(
            lambda value: _score(review_product, value)
        )

        # Ambil barang dengan skor kemiripan tertinggi pada pesanan tersebut.
        max_score = order_rows["_product_score"].max()

        if max_score <= 0:
            df.loc[idx, "match_status"] = "PRODUCT_NOT_FOUND"
            df.loc[idx, "match_method"] = "ORDER_ONLY_NO_PRODUCT_MATCH"
            df.loc[idx, "match_sales_rows"] = sales_row_count
            stats["product_not_found"] += 1
            continue

        matched_rows = order_rows[order_rows["_product_score"].eq(max_score)].copy()

        variants = [
            clean_string(v) for v in matched_rows["_variant_name_clean"].tolist() if clean_string(v)
        ]

        variants_unique = list(dict.fromkeys(variants))

        if not variants_unique:
            status = "PRODUCT_MATCH_VARIANT_EMPTY"
            method = "ORDER_PRODUCT_EXACT" if max_score == 100 else "ORDER_PRODUCT_FUZZY"
            stats["product_match_variant_empty"] += 1
        elif len(variants_unique) == 1:
            status = "MATCHED_SINGLE_VARIANT"
            method = "ORDER_PRODUCT_EXACT" if max_score == 100 else "ORDER_PRODUCT_FUZZY"
            stats["matched_single_variant"] += 1
        else:
            status = "MATCHED_MULTIPLE_VARIANT"
            method = "ORDER_PRODUCT_EXACT" if max_score == 100 else "ORDER_PRODUCT_FUZZY"
            stats["matched_multiple_variant"] += 1

        variant_value = " | ".join(variants_unique)

        source_values = list(
            dict.fromkeys(
                [
                    clean_string(v)
                    for v in matched_rows["_sales_source_file"].tolist()
                    if clean_string(v)
                ]
            )
        )

        df.loc[idx, "match_status"] = status
        df.loc[idx, "match_method"] = method
        df.loc[idx, "match_product_score"] = max_score
        df.loc[idx, "match_sales_rows"] = sales_row_count
        df.loc[idx, "match_matched_product_rows"] = len(matched_rows)
        df.loc[idx, "match_candidate_rows"] = len(matched_rows)
        df.loc[idx, "variant_name_from_sales"] = variant_value
        df.loc[idx, "sales_source_file"] = " | ".join(source_values)

        # Ulasan dianggap berhasil dicocokkan bila nama variasinya ditemukan.
        if variant_value:
            df.loc[idx, "variation_match_status"] = True
            df.loc[idx, "variation_match_method"] = method
            stats["matched"] += 1
        else:
            df.loc[idx, "variation_match_method"] = status

        if sales_row_count == 1:
            stats["single_sales_row"] += 1
        else:
            stats["multiple_sales_rows"] += 1

    stats["unmatched"] = stats["shopee_reviews"] - stats["matched"]

    if stats["shopee_reviews"] > 0:
        stats["match_percentage"] = stats["matched"] / stats["shopee_reviews"] * 100

    stats["status_counts"] = df.loc[shopee_mask, "match_status"].value_counts().to_dict()

    return df, stats


# ------------------------------------------------------------
# Memproses file yang diunggah
# ------------------------------------------------------------

def process_one_review_file(
    file_bytes, filename, reference_date, platform_override="", shop_name_override=""
):
    """Membaca satu file ulasan JSON/TXT sesuai platform yang dipilih, lalu merapikannya."""
    platform_hint = (
        platform_override
        if platform_override in ["Shopee", "Tokopedia"]
        else infer_platform_from_filename(filename)
    )
    shop_hint = clean_string(shop_name_override) or infer_shop_from_filename(filename)

    if platform_hint == "Tokopedia":
        raw = parse_tokopedia_json(file_bytes, filename)
        if raw.empty:
            raise ValueError("Struktur raw Tokopedia tidak ditemukan.")
        platform = "Tokopedia"

    elif platform_hint == "Shopee":
        raw = parse_shopee_json(file_bytes, filename)
        if raw.empty:
            raise ValueError("Struktur raw Shopee tidak ditemukan.")
        platform = "Shopee"

    else:
        raw = parse_tokopedia_json(file_bytes, filename)
        if not raw.empty:
            platform = "Tokopedia"
        else:
            raw = parse_shopee_json(file_bytes, filename)
            if raw.empty:
                raise ValueError(
                    "File JSON/TXT bukan raw review Shopee atau Tokopedia yang dikenali."
                )
            platform = "Shopee"

    standardized = standardize_review_dataframe(raw, platform, shop_hint, reference_date)
    standardized["platform"] = platform
    standardized["shop_name"] = shop_hint
    return standardized


def process_uploaded_files(
    uploaded_files, reference_date, platform_override="", shop_name_override=""
):
    """Memproses semua file yang diunggah untuk satu toko.

    File JSON/TXT dibaca sebagai ulasan. File CSV/Excel dicek isinya: bisa
    berupa ulasan yang sudah rapi atau data penjualan Shopee. File yang tidak
    dikenali atau gagal dibaca dicatat agar bisa ditampilkan ke pengguna.
    """
    review_frames = []
    sales_frames = []
    detected = []
    unknown = []
    failed = []

    platform = clean_string(platform_override)
    shop = clean_string(shop_name_override)

    if platform not in ["Shopee", "Tokopedia"]:
        raise ValueError("Platform harus Shopee atau Tokopedia.")
    if not shop:
        raise ValueError("Nama toko wajib diisi.")

    for uploaded_file in uploaded_files or []:
        filename = uploaded_file.name
        file_bytes = uploaded_file.getvalue()
        ext = Path(filename).suffix.lower()

        # File JSON/TXT berisi ulasan mentah.
        if ext in [".json", ".txt"]:
            try:
                standardized = process_one_review_file(
                    file_bytes,
                    filename,
                    reference_date,
                    platform_override=platform,
                    shop_name_override=shop,
                )
                if not standardized.empty:
                    standardized["platform"] = platform
                    standardized["shop_name"] = shop
                    review_frames.append(standardized)
                    detected.append(
                        {
                            "Platform": platform,
                            "Toko": shop,
                            "Tipe": "Review",
                            "Sumber": filename,
                            "Baris": len(standardized),
                        }
                    )
                else:
                    unknown.append(filename)
            except Exception as exc:
                failed.append(f"{filename}: {exc}")
            continue

        # File CSV/Excel bisa berisi ulasan yang sudah rapi atau data penjualan.
        if ext in [".csv", ".xlsx", ".xls"]:
            try:
                tables = read_tables(file_bytes, filename)
                if not tables:
                    failed.append(f"{filename}: spreadsheet tidak dapat dibaca.")
                    continue

                for source_file, sheet_name, df in tables:
                    source = f"{filename} → {sheet_name}"

                    try:
                        if looks_like_standard_review(df):
                            standardized = standardize_review_dataframe(
                                df, platform, shop, reference_date
                            )
                            if not standardized.empty:
                                standardized["platform"] = platform
                                standardized["shop_name"] = shop
                                review_frames.append(standardized)
                                detected.append(
                                    {
                                        "Platform": platform,
                                        "Toko": shop,
                                        "Tipe": "Review",
                                        "Sumber": source,
                                        "Baris": len(standardized),
                                    }
                                )
                            else:
                                unknown.append(source)
                            continue

                        if looks_like_shopee_sales(df):
                            if platform != "Shopee":
                                unknown.append(
                                    f"{source}: data penjualan hanya digunakan untuk Shopee"
                                )
                                continue

                            standardized = standardize_sales(df, source_file, sheet_name, shop)
                            if not standardized.empty:
                                standardized["platform"] = "Shopee"
                                standardized["shop_name"] = shop
                                sales_frames.append(standardized)
                                detected.append(
                                    {
                                        "Platform": "Shopee",
                                        "Toko": shop,
                                        "Tipe": "Penjualan",
                                        "Sumber": source,
                                        "Baris": len(standardized),
                                    }
                                )
                            else:
                                unknown.append(source)
                            continue

                        unknown.append(source)
                    except Exception as exc:
                        failed.append(f"{source}: {exc}")
            except Exception as exc:
                failed.append(f"{filename}: {exc}")
            continue

        unknown.append(f"{filename}: format tidak didukung")

    return {
        "reviews": (
            pd.concat(review_frames, ignore_index=True) if review_frames else pd.DataFrame()
        ),
        "sales": (pd.concat(sales_frames, ignore_index=True) if sales_frames else pd.DataFrame()),
        "detected": detected,
        "unknown": unknown,
        "failed": failed,
    }


# ------------------------------------------------------------
# Product-Month dan tujuh fitur
# ------------------------------------------------------------

def build_product_month_features(reviews):
    """Membentuk data Product-Month beserta tujuh fiturnya.

    Satu baris Product-Month adalah satu produk pada satu bulan. Hanya ulasan
    yang memiliki tanggal, rating, dan product_id yang dipakai. Produk yang
    memiliki kurang dari MIN_PERIODS bulan tidak diikutkan.

    Fitur yang dihitung: avg_rating, rating_std, low_rating_ratio,
    positive_rating_ratio, review_volume, rating_change, dan rating_trend.
    """
    if reviews is None or reviews.empty:
        return pd.DataFrame()

    # Hanya ulasan yang punya tanggal, rating, dan product_id yang dipakai.
    valid = reviews[
        reviews["review_date"].notna()
        & reviews["period"].notna()
        & reviews["rating"].notna()
        & reviews["product_id"].ne("")
    ].copy()

    if valid.empty:
        return pd.DataFrame()

    valid["product_id"] = valid["product_id"].astype(str).str.strip()

    valid["rating"] = pd.to_numeric(valid["rating"], errors="coerce").astype(float)

    valid = valid[valid["rating"].between(1, 5)].copy()

    if valid.empty:
        return pd.DataFrame()

    # Satu baris = satu product_id pada satu bulan.
    keys = ["product_id", "period"]

    grouped = valid.groupby(keys, as_index=False, sort=True).agg(
        avg_rating=("rating", "mean"),
        rating_std=("rating", lambda x: (x.std(ddof=1) if len(x) > 1 else 0.0)),
        review_volume=("rating", "count"),
    )

    # Rating rendah = 1 dan 2, rating positif = 4 dan 5. Rating 3 netral.
    low = (
        valid.assign(_low=valid["rating"].isin([1, 2]))
        .groupby(keys)["_low"]
        .sum()
        .reset_index(name="_low_count")
    )

    positive = (
        valid.assign(_positive=valid["rating"].isin([4, 5]))
        .groupby(keys)["_positive"]
        .sum()
        .reset_index(name="_positive_count")
    )

    grouped = grouped.merge(low, on=keys, how="left", sort=False)

    grouped = grouped.merge(positive, on=keys, how="left", sort=False)

    grouped["low_rating_ratio"] = grouped["_low_count"] / grouped["review_volume"]

    grouped["positive_rating_ratio"] = grouped["_positive_count"] / grouped["review_volume"]

    grouped.drop(columns=["_low_count", "_positive_count"], inplace=True)

    grouped["rating_std"] = grouped["rating_std"].fillna(0.0)

    def _mode_or_first(series):
        """Mengambil nama produk yang paling sering muncul."""
        series = series.dropna().astype(str).str.strip()

        series = series[series.ne("")]

        if series.empty:
            return ""

        counts = series.value_counts()

        return counts.index[0]

    # Platform, toko, dan nama produk hanya untuk tampilan, bukan kunci
    # pengelompokan.
    metadata = valid.groupby("product_id", as_index=False, sort=False).agg(
        platform=("platform", "first"),
        shop_name=("shop_name", "first"),
        product_name=("product_name", _mode_or_first),
    )

    grouped = grouped.merge(metadata, on="product_id", how="left", sort=False)

    # Urutkan berdasarkan product_id (sebagai angka) lalu bulan. Urutan baris
    # memengaruhi pengambilan sampel Isolation Forest, jadi urutannya harus
    # selalu sama agar hasil bisa diulang. product_id sendiri tetap berupa teks.
    grouped["period_dt"] = pd.to_datetime(grouped["period"].astype(str) + "-01", errors="coerce")

    grouped["_product_id_sort"] = pd.to_numeric(grouped["product_id"], errors="coerce")

    grouped["_product_id_is_numeric"] = grouped["_product_id_sort"].notna()

    grouped = grouped.sort_values(
        ["_product_id_is_numeric", "_product_id_sort", "product_id", "period_dt", "period"],
        ascending=[False, True, True, True, True],
        kind="mergesort",
    ).reset_index(drop=True)

    grouped.drop(columns=["_product_id_is_numeric", "_product_id_sort"], inplace=True)

    # rating_change = selisih avg_rating dengan bulan sebelumnya yang tersedia.
    grouped["rating_change"] = (
        grouped.groupby("product_id", sort=False)["avg_rating"].diff().fillna(0.0)
    )

    def rolling_slope(series, window=3):
        """Menghitung rating_trend, yaitu kemiringan garis regresi dari avg_rating
        pada paling banyak tiga Product-Month terakhir milik produk yang sama.

        Rumusnya ditulis langsung:
            TR = sum((x - x_rata) * (y - y_rata)) / sum((x - x_rata)^2)
        Pada periode pertama hanya ada satu titik, sehingga nilainya 0.
        """
        values = series.to_numpy(dtype=float)
        result = np.zeros(len(values), dtype=float)

        for i in range(len(values)):
            start_idx = max(0, i - window + 1)
            y = values[start_idx : i + 1]
            k = len(y)

            if k < 2:
                result[i] = 0.0
                continue

            x = np.arange(1, k + 1, dtype=float)
            x_bar = x.mean()
            y_bar = y.mean()
            numerator = float(((x - x_bar) * (y - y_bar)).sum())
            denominator = float(((x - x_bar) ** 2).sum())
            result[i] = numerator / denominator

        return result

    # Hitung rating_trend per produk. Bulan tanpa ulasan tidak dibuat barisnya,
    # jadi tiga periode terakhir adalah tiga Product-Month yang benar-benar ada.
    grouped["rating_trend"] = 0.0

    for _, idx in grouped.groupby("product_id", sort=False).groups.items():
        idx = list(idx)

        grouped.loc[idx, "rating_trend"] = rolling_slope(grouped.loc[idx, "avg_rating"], window=3)

    grouped["rating_trend"] = pd.to_numeric(grouped["rating_trend"], errors="coerce").fillna(0.0)

    # Buang produk yang memiliki kurang dari MIN_PERIODS bulan.
    periods_count = grouped.groupby("product_id", sort=False)["period"].transform("count")

    result = grouped[periods_count >= MIN_PERIODS].copy()

    result.drop(columns=["period_dt"], inplace=True, errors="ignore")

    # Fitur dibulatkan 12 desimal agar sisa pembulatan yang sangat kecil tidak
    # memengaruhi hasil. "+ 0.0" mengubah -0.0 menjadi 0.0.
    for col in IF_FEATURES:
        result[col] = result[col].astype(float).round(12) + 0.0

    return result.reset_index(drop=True)


# ------------------------------------------------------------
# Isolation Forest
# ------------------------------------------------------------

def run_isolation_forest(product_month):
    """Mendeteksi Product-Month yang menyimpang dengan Isolation Forest.

    Model memakai 200 pohon, ukuran subsampel otomatis (256), contamination
    0,10, dan random_state 42, lalu dilatih sekali pada seluruh Product-Month.
    anomaly_score diambil dari nilai negatif score_samples() sehingga semakin
    besar nilainya, semakin menyimpang periode tersebut. Batas tau adalah
    persentil ke-90 dari anomaly_score. Periode dengan skor di atas tau diberi
    status Anomali.

    Selain hasil utama, fungsi ini juga menghitung tau dan jumlah anomali untuk
    contamination 0,05 dan 0,15 sebagai uji sensitivitas.
    """
    if product_month.empty:
        return pd.DataFrame(), {}

    df = product_month.copy()

    # Tujuh fitur dipakai apa adanya tanpa penskalaan.
    X = df[IF_FEATURES].apply(pd.to_numeric, errors="coerce").astype(float)

    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

    model = IsolationForest(
        n_estimators=IF_N_ESTIMATORS,
        max_samples="auto",
        contamination=IF_CONTAMINATION,
        random_state=RANDOM_STATE,
    )

    model.fit(X)

    # score_samples() menghasilkan nilai negatif dari skor anomali, jadi tandanya
    # dibalik.
    anomaly_score = -model.score_samples(X)
    tau = float(np.percentile(anomaly_score, 100 - 100 * IF_CONTAMINATION))

    anomaly_pred = np.where(anomaly_score > tau, -1, 1)

    # Pembanding: status dari predict() scikit-learn seharusnya sama.
    sklearn_pred = model.predict(X)

    df["anomaly_pred"] = anomaly_pred
    df["anomaly_score"] = anomaly_score
    df["anomaly_status"] = np.where(anomaly_pred == -1, "Anomali", "Normal")

    # Uji sensitivitas contamination. Skor tidak berubah, hanya batas tau yang
    # bergeser.
    sensitivity = []
    for c in [0.05, 0.10, 0.15]:
        tau_c = float(np.percentile(anomaly_score, 100 - 100 * c))
        n_anom = int((anomaly_score > tau_c).sum())
        sensitivity.append(
            {
                "contamination": c,
                "tau": tau_c,
                "Product-Month anomali": n_anom,
                "Proporsi": n_anom / len(df),
            }
        )

    info = {
        "tau": tau,
        "psi": int(model.max_samples_),
        "max_depth": int(np.ceil(np.log2(max(model.max_samples_, 2)))),
        "n_rows": int(len(df)),
        "predict_mismatch": int((sklearn_pred != anomaly_pred).sum()),
        "sensitivity": pd.DataFrame(sensitivity),
    }

    return df, info


# ------------------------------------------------------------
# Rangkuman anomali per produk
# ------------------------------------------------------------

def aggregate_anomalies(anomaly_data):
    """Merangkum hasil deteksi anomali per produk.

    anomaly_frequency = jumlah periode anomali / jumlah seluruh periode.
    anomaly_severity = rata-rata anomaly_score pada periode anomali, atau 0
    bila produk tidak pernah berstatus Anomali.
    """
    if anomaly_data.empty:
        return pd.DataFrame()

    keys = ["platform", "shop_name", "product_id", "product_name"]

    result = anomaly_data.groupby(keys, as_index=False).agg(
        observation_periods=("period", "nunique"),
        anomaly_periods=("anomaly_status", lambda s: int((s == "Anomali").sum())),
    )

    result["anomaly_frequency"] = result["anomaly_periods"] / result["observation_periods"]

    severity = (
        anomaly_data[anomaly_data["anomaly_status"].eq("Anomali")]
        .groupby(keys)["anomaly_score"]
        .mean()
        .reset_index(name="anomaly_severity")
    )

    result = result.merge(severity, on=keys, how="left")

    result["anomaly_severity"] = result["anomaly_severity"].fillna(0)

    return result


# ------------------------------------------------------------
# Model C
# ------------------------------------------------------------

def build_model_c(anomaly_data, anomaly_summary):
    """Menyusun matriks keputusan Model C dengan lima kriteria per produk.

    C1 low_rating_ratio_overall = rata-rata low_rating_ratio
    C2 rating_decline = rata-rata penurunan rating (kenaikan dihitung 0)
    C3 rating_variability = rata-rata rating_std
    C4 anomaly_frequency dan C5 anomaly_severity diambil dari aggregate_anomalies().
    """
    if anomaly_data.empty:
        return pd.DataFrame()

    keys = ["platform", "shop_name", "product_id", "product_name"]

    overall = anomaly_data.groupby(keys, as_index=False).agg(
        low_rating_ratio_overall=("low_rating_ratio", "mean"),
        rating_variability=("rating_std", "mean"),
    )

    decline = (
        anomaly_data.assign(_decline=(-anomaly_data["rating_change"].clip(upper=0)))
        .groupby(keys, as_index=False)
        .agg(rating_decline=("_decline", "mean"))
    )

    result = overall.merge(decline, on=keys, how="left")

    result = result.merge(
        anomaly_summary[keys + ["anomaly_frequency", "anomaly_severity"]], on=keys, how="left"
    )

    for col in ["rating_decline", "rating_variability", "anomaly_frequency", "anomaly_severity"]:
        result[col] = result[col].fillna(0)

    return result[keys + MODEL_C]


# ------------------------------------------------------------
# Entropy Weight
# ------------------------------------------------------------

def entropy_weight_method(model_c):
    """Menghitung bobot kriteria dengan metode Entropy Weight.

    Langkahnya: normalisasi setiap kolom menjadi proporsi, hitung entropi,
    hitung derajat divergensi (1 - entropi), lalu bagi setiap divergensi dengan
    jumlahnya. Kriteria yang nilainya lebih bervariasi antarproduk akan
    mendapat bobot lebih besar.
    """
    if model_c.empty:
        return pd.DataFrame()

    X = model_c[MODEL_C].astype(float).copy()

    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

    X = X.clip(lower=0)

    # Normalisasi: setiap nilai dibagi jumlah kolomnya.
    totals = X.sum(axis=0)

    P = pd.DataFrame(0.0, index=X.index, columns=X.columns)

    for col in MODEL_C:
        if totals[col] > 0:
            P[col] = X[col] / totals[col]

    m = len(X)

    if m <= 1:
        entropy = pd.Series(0.0, index=MODEL_C)
    else:
        k = 1 / np.log(m)

        values = []

        for col in MODEL_C:
            p = P[col].to_numpy(dtype=float)

            safe_p = np.where(p > 0, p, 1.0)
            # Untuk p = 0, nilai p ln p dianggap 0.
            terms = np.where(p > 0, p * np.log(safe_p), 0.0)

            values.append(-k * terms.sum())

        entropy = pd.Series(values, index=MODEL_C)

    # Derajat divergensi, lalu dibagi jumlahnya menjadi bobot.
    divergence = 1 - entropy

    if divergence.sum() <= 0 or not np.isfinite(divergence.sum()):
        weights = pd.Series(np.ones(len(MODEL_C)) / len(MODEL_C), index=MODEL_C)
    else:
        weights = divergence / divergence.sum()

    return pd.DataFrame(
        {
            "criterion": MODEL_C,
            "entropy": [entropy[c] for c in MODEL_C],
            "divergence": [divergence[c] for c in MODEL_C],
            "weight": [weights[c] for c in MODEL_C],
        }
    )


# ------------------------------------------------------------
# TOPSIS
# ------------------------------------------------------------

def topsis(model_c, entropy_df):
    """Memberi peringkat produk dengan metode TOPSIS.

    Kelima kriteria diperlakukan sebagai benefit, artinya semakin besar nilainya
    semakin perlu produk dievaluasi. Hasilnya berupa jarak ke solusi ideal
    positif dan negatif, nilai preferensi (topsis_score), peringkat, dan
    kategori prioritas berdasarkan kuartil nilai preferensi.
    """
    if model_c.empty or entropy_df.empty:
        return pd.DataFrame()

    X = model_c[MODEL_C].astype(float).copy()

    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

    # Normalisasi vektor setiap kriteria.
    denominator = np.sqrt((X**2).sum(axis=0))

    R = X.copy()

    for col in MODEL_C:
        if denominator[col] > 0:
            R[col] = X[col] / denominator[col]
        else:
            R[col] = 0.0

    # Matriks ternormalisasi terbobot.
    weights = entropy_df.set_index("criterion")["weight"].reindex(MODEL_C)

    V = R.multiply(weights, axis=1)

    # Semua kriteria benefit: ideal positif = nilai maksimum, ideal negatif =
    # nilai minimum.
    ideal_positive = V.max(axis=0)

    ideal_negative = V.min(axis=0)

    # Jarak Euclidean ke kedua solusi ideal dan nilai preferensi.
    d_plus = np.sqrt((V - ideal_positive).pow(2).sum(axis=1))

    d_minus = np.sqrt((V - ideal_negative).pow(2).sum(axis=1))

    denom = d_plus + d_minus

    score = np.where(denom > 0, d_minus / denom, 0)

    result = model_c.copy()

    result["distance_positive"] = d_plus
    result["distance_negative"] = d_minus
    result["topsis_score"] = score

    # Urutkan dari nilai preferensi terbesar. Jika ada nilai yang sama, urutan
    # ditentukan oleh product_id agar peringkat selalu sama setiap dijalankan.
    result["_pid_num"] = pd.to_numeric(result["product_id"], errors="coerce")
    result = (
        result.sort_values(
            ["topsis_score", "_pid_num", "product_id"],
            ascending=[False, True, True],
            kind="mergesort",
        )
        .drop(columns="_pid_num")
        .reset_index(drop=True)
    )

    result["rank"] = np.arange(len(result)) + 1

    # Batas kategori: Q3 ke atas Sangat Tinggi, Q2 Tinggi, Q1 Sedang, sisanya
    # Rendah.
    if len(result) >= 4:
        q1 = result["topsis_score"].quantile(0.25)

        q2 = result["topsis_score"].quantile(0.50)

        q3 = result["topsis_score"].quantile(0.75)
    else:
        q1 = q2 = q3 = 0

    def priority(score):
        """Menentukan kategori prioritas dari nilai preferensi."""
        if score >= q3:
            return "Sangat Tinggi"

        if score >= q2:
            return "Tinggi"

        if score >= q1:
            return "Sedang"

        return "Rendah"

    result["priority_category"] = result["topsis_score"].apply(priority)

    return result


def validate_ranking(ranking):
    """Memeriksa hasil peringkat: jumlah produk, peringkat terkecil dan terbesar,
    peringkat yang dobel, dan urutan nilai preferensi.
    """
    if ranking is None or ranking.empty:
        return pd.DataFrame()

    ranks = ranking["rank"]
    scores = ranking["topsis_score"].to_numpy()
    violations = int((np.diff(scores) > 0).sum())

    return pd.DataFrame(
        [
            {"Pemeriksaan": "Jumlah produk (alternatif)", "Hasil": fmt_int(len(ranking))},
            {"Pemeriksaan": "Peringkat minimum", "Hasil": fmt_int(ranks.min())},
            {"Pemeriksaan": "Peringkat maksimum", "Hasil": fmt_int(ranks.max())},
            {"Pemeriksaan": "Peringkat ganda", "Hasil": fmt_int(ranks.duplicated().sum())},
            {"Pemeriksaan": "Pelanggaran urutan skor", "Hasil": fmt_int(violations)},
        ]
    )


# ------------------------------------------------------------
# Pemeriksaan duplikat, integrasi, dan validasi
# ------------------------------------------------------------

def _norm_compare(value):
    """Menyeragamkan nilai sebelum dibandingkan (huruf kecil, spasi rapi)."""
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except Exception:
        pass
    return re.sub(r"\s+", " ", str(value).strip().lower())


def _variant_compare(value):
    """Menyeragamkan nama variasi. Jika ada beberapa variasi yang dipisah "|",
    urutannya diabaikan.
    """
    text = _norm_compare(value)
    if not text:
        return ""
    parts = [x.strip() for x in text.split("|") if x.strip()]
    parts = sorted(dict.fromkeys(parts))
    return " | ".join(parts)


# Sebelas kolom pembanding untuk comment_id Shopee yang berulang.
# model_name tidak ikut dibandingkan karena urutan teksnya bisa berubah.
SHOPEE_DUP_COMPARE = [
    "rating",
    "review_text",
    "_ctime",
    "reviewer_id",
    "order_id",
    "order_sn",
    "product_id",
    "product_name",
    "_model_id",
    "_item_id",
    "variant_name_from_sales",
]

# Tujuh kolom pembanding untuk review_id Tokopedia yang berulang.
TOKOPEDIA_DUP_COMPARE = [
    "product_id",
    "variant_id",
    "product_name",
    "variant_name",
    "rating",
    "review_text",
    "review_date",
]


def audit_shopee_duplicates(df):
    """Memeriksa comment_id Shopee yang muncul lebih dari sekali.

    Setiap kelompok comment_id yang sama dimasukkan ke salah satu kategori:
    - TIDAK_ADA_VARIASI_SALES: tidak ada baris yang mendapat variasi
    - VARIASI_SALES_BERBEDA: variasi antarbaris berbeda
    - DUPLIKAT_KUAT: variasi sama dan sebelas kolom pembanding identik
    - PERLU_PEMERIKSAAN: variasi sama, tetapi ada kolom yang berbeda
    """
    columns = ["shop_name", "review_id", "jumlah_baris", "kategori"]
    if df.empty:
        return pd.DataFrame(columns=columns)

    has_id = df["review_id"].ne("")
    dup_mask = has_id & df.duplicated(["shop_name", "review_id"], keep=False)
    if not dup_mask.any():
        return pd.DataFrame(columns=columns)

    compare_cols = [c for c in SHOPEE_DUP_COMPARE if c in df.columns]
    rows = []

    for (shop, review_id), group in df.loc[dup_mask].groupby(
        ["shop_name", "review_id"], sort=False
    ):
        variants = group["variant_name_from_sales"].map(_variant_compare)

        if variants.eq("").all():
            category = "TIDAK_ADA_VARIASI_SALES"
        elif variants.nunique() > 1:
            category = "VARIASI_SALES_BERBEDA"
        else:
            signatures = {
                tuple(
                    (
                        _variant_compare(row[c])
                        if c == "variant_name_from_sales"
                        else _norm_compare(row[c])
                    )
                    for c in compare_cols
                )
                for _, row in group.iterrows()
            }
            category = "DUPLIKAT_KUAT" if len(signatures) == 1 else "PERLU_PEMERIKSAAN"

        rows.append(
            {
                "shop_name": shop,
                "review_id": review_id,
                "jumlah_baris": len(group),
                "kategori": category,
            }
        )

    return pd.DataFrame(rows, columns=columns)


def deduplicate_tokopedia(df):
    """Menghapus ulasan Tokopedia yang tercatat dua kali.

    Baris dengan review_id yang sama hanya dihapus bila tujuh kolom
    pembandingnya sama persis. Jika ada yang berbeda, semua baris disimpan dan
    dicatat sebagai peringatan.
    """
    if df.empty:
        return df, 0, []

    has_id = df["review_id"].ne("")
    dup_mask = has_id & df.duplicated(["shop_name", "review_id"], keep=False)
    if not dup_mask.any():
        return df, 0, []

    compare_cols = [c for c in TOKOPEDIA_DUP_COMPARE if c in df.columns]
    drop_index = []
    warnings = []

    for (shop, review_id), group in df.loc[dup_mask].groupby(
        ["shop_name", "review_id"], sort=False
    ):
        signatures = {
            tuple(_norm_compare(row[c]) for c in compare_cols) for _, row in group.iterrows()
        }
        if len(signatures) == 1:
            drop_index.extend(group.index[1:].tolist())
        else:
            warnings.append(
                f"{shop}: review_id {review_id} muncul {len(group)} kali "
                "dengan isi berbeda, seluruh baris dipertahankan."
            )

    return df.drop(index=drop_index), len(drop_index), warnings


def integrate_reviews(df):
    """Menggabungkan ulasan semua toko ke dalam satu tabel.

    Setiap ulasan diberi review_key (nama toko + review_id) sebagai kunci unik,
    serta review_year dan review_month. Lima belas atribut standar diletakkan
    di depan, kolom bantu di belakang.
    """
    df = df.copy()
    df["review_key"] = df["shop_name"].astype(str) + "_" + df["review_id"].astype(str)
    df["review_year"] = df["review_date"].dt.year.astype("Int64")
    df["review_month"] = df["review_date"].dt.to_period("M").astype("string")

    standard_cols = [
        "shop_name",
        "review_id",
        "product_id",
        "variant_id",
        "product_name",
        "variant_name",
        "rating",
        "review_text",
        "review_time",
        "review_date",
        "reviewer_id",
        "reviewer_name",
        "order_id",
        "order_sn",
        "data_source",
    ]
    derived_cols = ["review_key", "review_year", "review_month"]
    for col in standard_cols:
        if col not in df.columns:
            df[col] = ""

    other_cols = [c for c in df.columns if c not in standard_cols + derived_cols]
    return df[standard_cols + derived_cols + other_cols]


def validate_integrated(df):
    """Melakukan lima pemeriksaan setelah data digabung."""
    n = len(df)
    dup_keys = int(df.loc[df["review_key"].duplicated(keep=False), "review_key"].nunique())
    invalid_rating = int(df["rating"].isna().sum())
    empty_product = int(df["product_id"].eq("").sum())
    shops_per_product = df[df["product_id"].ne("")].groupby("product_id")["shop_name"].nunique()
    cross_shop = int((shops_per_product > 1).sum())
    no_date = int(df["review_date"].isna().sum())

    return pd.DataFrame(
        [
            {
                "No.": 1,
                "Pemeriksaan": "review_key yang muncul lebih dari satu kali",
                "Tujuan": "Memastikan tidak ada ulasan ganda setelah penggabungan",
                "Hasil": fmt_int(dup_keys),
            },
            {
                "No.": 2,
                "Pemeriksaan": "Rating di luar nilai 1, 2, 3, 4, dan 5",
                "Tujuan": "Memastikan seluruh rating sah",
                "Hasil": fmt_int(invalid_rating),
            },
            {
                "No.": 3,
                "Pemeriksaan": "product_id kosong",
                "Tujuan": "Memastikan setiap ulasan dapat dikelompokkan ke produk",
                "Hasil": fmt_int(empty_product),
            },
            {
                "No.": 4,
                "Pemeriksaan": "product_id yang muncul pada lebih dari satu toko",
                "Tujuan": "Memastikan tidak ada produk yang tertukar antartoko",
                "Hasil": fmt_int(cross_shop),
            },
            {
                "No.": 5,
                "Pemeriksaan": "Ulasan tanpa review_date",
                "Tujuan": "Mengetahui banyaknya ulasan yang tidak masuk analisis temporal",
                "Hasil": (f"{fmt_int(no_date)} ({fmt_dec(no_date / n * 100, 2)}%)" if n else "0"),
            },
        ]
    )


def preprocess_reviews(reviews, sales):
    """Menjalankan pra-pemrosesan dan integrasi untuk semua toko.

    Urutannya:
    1. mencari variasi produk Shopee dari data penjualan;
    2. memeriksa comment_id Shopee yang berulang;
    3. mengeluarkan ulasan Shopee yang tidak mendapat variasi;
    4. menghapus duplikat (Shopee: kategori DUPLIKAT_KUAT, Tokopedia: tujuh
       kolom sama);
    5. menggabungkan data dan menambahkan review_key, review_year, review_month;
    6. memeriksa hasil gabungan.

    Ulasan tanpa tanggal tetap disimpan, tetapi tidak dipakai pada analisis per
    bulan.
    """
    if reviews is None or reviews.empty:
        return pd.DataFrame(), pd.DataFrame(), {"matching": {}}

    df = reviews.copy()
    df["_row_order"] = np.arange(len(df))

    for col in ["review_id", "product_id", "variant_id", "order_sn"]:
        if col in df.columns:
            df[col] = df[col].map(normalize_id)
    for col in ["platform", "shop_name", "product_name"]:
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].map(clean_text_value)

    # Jumlah ulasan mentah per toko untuk tabel ringkasan.
    raw_counts = df.groupby(["platform", "shop_name"], sort=False).size()

    # 1. Cari variasi produk Shopee dari data penjualan.
    df, matching = match_shopee_reviews_to_sales(df, sales)

    shopee_mask = df["platform"].eq("Shopee")
    sales_variant = df["variant_name_from_sales"].map(clean_text_value)

    # File Shopee yang sudah rapi dan diunggah tanpa data penjualan memakai
    # variasi yang sudah ada di file tersebut.
    no_sales_mask = shopee_mask & df["match_status"].eq("NOT_APPLICABLE")
    sales_variant = sales_variant.where(~no_sales_mask, df["variant_name"].map(clean_text_value))
    df["variant_name_from_sales"] = sales_variant
    df.loc[shopee_mask, "variant_name"] = sales_variant[shopee_mask]

    # 2. Periksa comment_id yang berulang. Dilakukan sebelum ulasan tanpa variasi
    #    dibuang supaya semua pengulangan ikut tercatat.
    shopee_dup_audit = audit_shopee_duplicates(df[shopee_mask])

    # 3. Keluarkan ulasan Shopee yang tidak mendapat variasi.
    no_variant_mask = shopee_mask & sales_variant.eq("")
    removed_no_variant = df[no_variant_mask].groupby(["platform", "shop_name"], sort=False).size()
    df = df.loc[~no_variant_mask].copy()

    # 4a. Shopee: comment_id berkategori DUPLIKAT_KUAT disisakan baris pertama.
    strong = shopee_dup_audit[shopee_dup_audit["kategori"].eq("DUPLIKAT_KUAT")]
    strong_keys = set(zip(strong["shop_name"], strong["review_id"]))
    is_shopee = df["platform"].eq("Shopee")
    key_series = pd.Series(list(zip(df["shop_name"], df["review_id"])), index=df.index)
    in_strong = is_shopee & key_series.isin(strong_keys)
    drop_shopee = in_strong & df.duplicated(["shop_name", "review_id"], keep="first")
    removed_dup = df[drop_shopee].groupby(["platform", "shop_name"], sort=False).size()
    df = df.loc[~drop_shopee].copy()

    # 4b. Tokopedia: hapus baris yang tujuh kolom pembandingnya sama.
    tokopedia_part = df[df["platform"].eq("Tokopedia")]
    tokopedia_clean, _, dedup_warnings = deduplicate_tokopedia(tokopedia_part)
    removed_tokopedia = (
        tokopedia_part.loc[~tokopedia_part.index.isin(tokopedia_clean.index)]
        .groupby(["platform", "shop_name"], sort=False)
        .size()
    )
    df = df.loc[df["platform"].ne("Tokopedia") | df.index.isin(tokopedia_clean.index)].copy()
    removed_dup = removed_dup.add(removed_tokopedia, fill_value=0)

    # Kembalikan urutan baris seperti data awal.
    df = df.sort_values("_row_order", kind="mergesort").drop(columns="_row_order")

    # 5. Gabungkan data, lalu 6. periksa hasilnya.
    df = integrate_reviews(df).reset_index(drop=True)
    validation = validate_integrated(df)

    # Tabel ringkasan jumlah ulasan per toko.
    rows = []
    for (platform, shop), raw_n in raw_counts.items():
        clean = df[(df["platform"] == platform) & (df["shop_name"] == shop)]
        rows.append(
            {
                "Toko": f"{shop} ({platform})",
                "Ulasan mentah": int(raw_n),
                "Dikeluarkan karena tanpa variasi": (
                    int(removed_no_variant.get((platform, shop), 0))
                    if platform == "Shopee"
                    else "–"
                ),
                "Dikeluarkan karena duplikat": int(removed_dup.get((platform, shop), 0)),
                "Ulasan bersih": len(clean),
                "Ulasan tanpa tanggal (disimpan)": int(clean["review_date"].isna().sum()),
            }
        )
    summary = pd.DataFrame(rows)
    if not summary.empty:
        total = {"Toko": "Jumlah"}
        for col in summary.columns[1:]:
            numeric = pd.to_numeric(summary[col], errors="coerce")
            total[col] = int(numeric.sum()) if numeric.notna().any() else "–"
        summary = pd.concat([summary, pd.DataFrame([total])], ignore_index=True)
        # Ditulis sebagai teks supaya tanda "-" dan angka bisa berada di kolom
        # yang sama.
        for col in summary.columns[1:]:
            summary[col] = summary[col].map(lambda v: v if isinstance(v, str) else fmt_int(v))

    info = {
        "matching": matching,
        "shopee_dup_audit": shopee_dup_audit,
        "dedup_warnings": dedup_warnings,
        "validation": validation,
        "input_rows": int(raw_counts.sum()),
        "output_rows": len(df),
    }

    return df, summary, info


# ------------------------------------------------------------
# Alur analisis lengkap
# ------------------------------------------------------------

def run_analysis(reviews, sales):
    """Menjalankan seluruh analisis dari awal sampai akhir.

    Alurnya: pra-pemrosesan, integrasi, Product-Month, Isolation Forest,
    agregasi anomali, Model C, Entropy Weight, lalu TOPSIS. Semua hasil antara
    disimpan dalam satu dictionary agar bisa ditampilkan di dashboard.
    """
    empty_result = {
        "reviews": pd.DataFrame(),
        "sales": sales,
        "matching": {},
        "preprocessing_audit": pd.DataFrame(),
        "preprocessing_info": {},
        "dataset_flow": pd.DataFrame(),
        "product_month": pd.DataFrame(),
        "anomaly": pd.DataFrame(),
        "if_info": {},
        "anomaly_summary": pd.DataFrame(),
        "model_c": pd.DataFrame(),
        "entropy": pd.DataFrame(),
        "ranking": pd.DataFrame(),
        "ranking_checks": pd.DataFrame(),
    }

    # 1. Pra-pemrosesan dan integrasi.
    clean_reviews, preprocessing_audit, preprocessing_info = preprocess_reviews(reviews, sales)

    result = dict(empty_result)
    result.update(
        {
            "reviews": clean_reviews,
            "matching": preprocessing_info.get("matching", {}),
            "preprocessing_audit": preprocessing_audit,
            "preprocessing_info": preprocessing_info,
        }
    )

    if clean_reviews.empty:
        return result

    # 2. Product-Month dan tujuh fitur.
    product_month = build_product_month_features(clean_reviews)

    # Jumlah data pada setiap tahap untuk tabel alur dataset.
    dated = clean_reviews[
        clean_reviews["review_date"].notna()
        & clean_reviews["rating"].notna()
        & clean_reviews["product_id"].ne("")
    ]
    selected_products = set(product_month["product_id"]) if not product_month.empty else set()
    flow_rows = [
        ("Data ulasan mentah", preprocessing_info.get("input_rows", 0), "ulasan"),
        ("Dataset hasil integrasi", len(clean_reviews), "ulasan"),
        ("Ulasan dengan tanggal valid", len(dated), "ulasan"),
        ("Produk dengan tanggal valid", dated["product_id"].nunique(), "produk"),
        (
            "Product-Month sebelum seleksi",
            dated.groupby(["product_id", "period"]).ngroups if not dated.empty else 0,
            "Product-Month",
        ),
        (
            f"Produk dengan sekurang-kurangnya {MIN_PERIODS} periode",
            len(selected_products),
            "produk",
        ),
        (
            "Ulasan pada produk terpilih",
            int(dated["product_id"].isin(selected_products).sum()),
            "ulasan",
        ),
        ("Product-Month masukan Isolation Forest", len(product_month), "Product-Month"),
    ]

    if product_month.empty:
        result["dataset_flow"] = pd.DataFrame(flow_rows, columns=["Tahap", "Jumlah", "Satuan"])
        return result

    # 3. Isolation Forest.
    anomaly, if_info = run_isolation_forest(product_month)

    n_anom = int(anomaly["anomaly_status"].eq("Anomali").sum())
    flow_rows += [
        ("Product-Month anomali", n_anom, "Product-Month"),
        ("Product-Month normal", len(anomaly) - n_anom, "Product-Month"),
    ]

    # 4. Rangkuman anomali, Model C, Entropy Weight, dan TOPSIS.
    anomaly_summary = aggregate_anomalies(anomaly)

    model_c = build_model_c(anomaly, anomaly_summary)

    entropy = entropy_weight_method(model_c)

    ranking = topsis(model_c, entropy)

    result.update(
        {
            "dataset_flow": pd.DataFrame(flow_rows, columns=["Tahap", "Jumlah", "Satuan"]),
            "product_month": product_month,
            "anomaly": anomaly,
            "if_info": if_info,
            "anomaly_summary": anomaly_summary,
            "model_c": model_c,
            "entropy": entropy,
            "ranking": ranking,
            "ranking_checks": validate_ranking(ranking),
        }
    )
    return result


# ------------------------------------------------------------
# Fungsi bantu tampilan dan unduhan
# ------------------------------------------------------------

def csv_bytes(df):
    """Mengubah DataFrame menjadi file CSV yang bisa diunduh."""
    return df.to_csv(index=False).encode("utf-8-sig")


# Urutan kolom Dataset_Final: 15 atribut standar lalu 3 atribut turunan.
DATASET_FINAL_COLUMNS = [
    "shop_name",
    "review_id",
    "product_id",
    "variant_id",
    "product_name",
    "variant_name",
    "rating",
    "review_text",
    "review_time",
    "review_date",
    "reviewer_id",
    "reviewer_name",
    "order_id",
    "order_sn",
    "data_source",
    "review_key",
    "review_year",
    "review_month",
]


def dataset_final_view(df):
    """Mengambil 18 kolom Dataset_Final (15 atribut standar dan 3 atribut turunan)."""
    return df[[c for c in DATASET_FINAL_COLUMNS if c in df.columns]]


def dataset_final_xlsx(df):
    """Membuat file Excel Dataset_Final untuk diunduh."""
    buffer = io.BytesIO()
    out = dataset_final_view(df)
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        out.to_excel(writer, sheet_name="Dataset_Final", index=False)
    return buffer.getvalue()


def product_label(product_id, product_name):
    """Membuat label produk untuk pilihan dropdown, berisi nama dan product_id."""
    name = clean_string(product_name) or "(tanpa nama)"
    return f"{name} ({product_id})"


def show_table(df, decimals=6, height=None):
    """Menampilkan tabel dengan angka desimal enam digit."""
    config = {}
    for col in df.columns:
        if pd.api.types.is_float_dtype(df[col]):
            config[col] = st.column_config.NumberColumn(format=f"%.{decimals}f")
    kwargs = dict(width="stretch", hide_index=True, column_config=config)
    if height:
        kwargs["height"] = height
    st.dataframe(df, **kwargs)


# Catatan yang ditampilkan di bawah hasil analisis.
DISCLAIMER = (
    "Hasil sistem merupakan informasi pendukung keputusan dan "
    "tidak menggantikan pertimbangan pengelola toko."
)

# Nama kriteria yang ditampilkan di dashboard.
CRITERIA_LABEL = {
    "low_rating_ratio_overall": "C1 Low rating ratio overall",
    "rating_decline": "C2 Rating decline",
    "rating_variability": "C3 Rating variability",
    "anomaly_frequency": "C4 Anomaly frequency",
    "anomaly_severity": "C5 Anomaly severity",
}


# ------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------

with st.sidebar:
    st.header("⚙️ Parameter Model")
    st.caption(f"Isolation Forest: {IF_N_ESTIMATORS} pohon")
    st.caption(f"Contamination: {IF_CONTAMINATION:.2f}")
    st.caption(f"random_state: {RANDOM_STATE}")
    st.caption(f"Minimal periode: {MIN_PERIODS} Product-Month")


# ------------------------------------------------------------
# Judul halaman
# ------------------------------------------------------------

st.title("📊 Product Performance Decision Support System")

st.caption(
    "Deteksi Anomali Penilaian Konsumen dengan Isolation Forest dan "
    "Prioritas Evaluasi Produk Fashion dengan Entropy Weight-TOPSIS"
)


# ------------------------------------------------------------
# Data yang disimpan selama aplikasi dibuka (session state)
# ------------------------------------------------------------

for key, default in [
    ("analysis_result", None),
    ("pending_reviews", pd.DataFrame()),
    ("pending_sales", pd.DataFrame()),
    ("pending_sources", []),
    ("batch_counter", 0),
    ("uploader_version", 0),
]:
    if key not in st.session_state:
        st.session_state[key] = default


def remove_batch(batch_id):
    """Menghapus dataset satu toko dari daftar yang akan dianalisis."""
    for key in ["pending_reviews", "pending_sales"]:
        df = st.session_state[key]
        if not df.empty and "_batch_id" in df.columns:
            st.session_state[key] = df[df["_batch_id"] != batch_id].reset_index(drop=True)
    st.session_state["pending_sources"] = [
        x for x in st.session_state["pending_sources"] if x["batch_id"] != batch_id
    ]
    st.session_state["analysis_result"] = None


# ------------------------------------------------------------
# Input dataset
# ------------------------------------------------------------

st.header("📂 Input Dataset")
st.write(
    "Masukkan data satu toko setiap kali menambahkan dataset. Setelah satu toko "
    "ditambahkan, toko berikutnya dapat dimasukkan dengan cara yang sama."
)

input_platform = st.selectbox("1. Pilih platform", ["Shopee", "Tokopedia"], key="input_platform")

input_shop = st.text_input(
    "2. Nama toko",
    placeholder="Contoh: MyMoonStar",
    help="Nama toko ditentukan oleh pengguna sebagai identitas dataset.",
    key="input_shop",
).strip()

if input_platform == "Shopee":
    st.info(
        "Shopee: unggah file ulasan (JSON/TXT) bersama file data penjualan "
        "(XLSX/XLS/CSV) secara bersamaan. Data penjualan diperlukan untuk "
        "mengambil nama variasi produk. Jika data penjualan berbentuk ZIP, "
        "ekstrak terlebih dahulu."
    )
else:
    st.info(
        "Tokopedia: unggah file ulasan (JSON/TXT). Data penjualan tidak diperlukan. "
        "Isi juga tanggal pengambilan data, karena ulasan Tokopedia hanya mencantumkan "
        "waktu seperti \"3 bulan lalu\"."
    )

# Ulasan Tokopedia hanya berisi waktu relatif, sehingga tanggalnya dihitung mundur
# dari tanggal pengambilan data. Ulasan Shopee sudah memiliki waktu yang pasti,
# jadi isian ini hanya ditampilkan untuk Tokopedia.
if input_platform == "Tokopedia":
    reference_date = st.date_input(
        "3. Tanggal pengambilan data ulasan",
        value=DEFAULT_TANGGAL_PENGAMBILAN,
        format="DD/MM/YYYY",
        help=(
            "Tanggal saat ulasan diambil dari Tokopedia. Label seperti '3 bulan lalu' "
            "dihitung mundur dari tanggal ini."
        ),
        key="input_reference_date",
    )
    file_label = "4. Pilih file dataset"
else:
    reference_date = DEFAULT_TANGGAL_PENGAMBILAN
    file_label = "3. Pilih file dataset"

# Kunci pengunggah diganti setiap kali dataset ditambahkan, supaya file toko
# sebelumnya tidak ikut terbawa ke toko berikutnya.
uploaded_files = st.file_uploader(
    file_label,
    type=["json", "txt", "csv", "xlsx", "xls"],
    accept_multiple_files=True,
    key=f"dataset_uploader_{st.session_state['uploader_version']}",
    help="Beberapa file dapat dipilih sekaligus.",
)

c_add, c_clear = st.columns(2)

with c_add:
    add_dataset = st.button("➕ Tambahkan Dataset", type="primary", width="stretch")

with c_clear:
    clear_dataset = st.button("🗑️ Hapus Semua Dataset", width="stretch")

if clear_dataset:
    st.session_state["pending_reviews"] = pd.DataFrame()
    st.session_state["pending_sales"] = pd.DataFrame()
    st.session_state["pending_sources"] = []
    st.session_state["analysis_result"] = None
    st.rerun()

# Saat tombol Tambahkan Dataset ditekan: baca file, periksa, lalu simpan.
if add_dataset:
    if not input_shop:
        st.error("Nama toko wajib diisi.")
    elif not uploaded_files:
        st.error("Pilih minimal satu file.")
    else:
        with st.spinner(f"Membaca data {input_shop} ({input_platform})..."):
            processed = process_uploaded_files(
                uploaded_files,
                pd.Timestamp(reference_date),
                platform_override=input_platform,
                shop_name_override=input_shop,
            )

        reviews_new = processed["reviews"]
        sales_new = processed["sales"]

        # Pemeriksaan sebelum dataset disimpan: data harus terbaca, toko belum
        # pernah ditambahkan, product_id tidak bentrok dengan toko lain, dan
        # data penjualan Shopee ikut diunggah.
        needs_sales = (
            input_platform == "Shopee"
            and not reviews_new.empty
            and sales_new.empty
            and reviews_new["variant_name"].map(clean_text_value).eq("").any()
        )

        existing = st.session_state["pending_reviews"]
        overlap = (
            0
            if existing.empty or reviews_new.empty
            else int(reviews_new["product_id"].isin(existing["product_id"]).sum())
        )

        if reviews_new.empty:
            st.error("Tidak ada data ulasan yang berhasil dibaca.")
        elif any(
            src["shop_name"].strip().lower() == input_shop.lower()
            and src["platform"] == input_platform
            for src in st.session_state["pending_sources"]
        ):
            st.error(
                f"Toko {input_shop} ({input_platform}) sudah ditambahkan. "
                "Hapus dataset lama terlebih dahulu bila ingin menggantinya."
            )
        elif overlap:
            st.error(
                f"{fmt_int(overlap)} ulasan memiliki product_id yang sudah ada pada "
                "dataset sebelumnya. Kemungkinan file toko lain ikut terpilih. "
                "Periksa kembali file yang diunggah."
            )
        elif needs_sales:
            st.error(
                "Data penjualan Shopee belum diunggah. Pilih file ulasan "
                "dan file penjualan bersama-sama, lalu tambahkan kembali."
            )
        else:
            st.session_state["batch_counter"] += 1
            batch_id = st.session_state["batch_counter"]
            reviews_new = reviews_new.assign(_batch_id=batch_id)
            st.session_state["pending_reviews"] = pd.concat(
                [st.session_state["pending_reviews"], reviews_new], ignore_index=True
            )
            if not sales_new.empty:
                sales_new = sales_new.assign(_batch_id=batch_id)
                st.session_state["pending_sales"] = pd.concat(
                    [st.session_state["pending_sales"], sales_new], ignore_index=True
                )
            st.session_state["pending_sources"].append(
                {
                    "batch_id": batch_id,
                    "platform": input_platform,
                    "shop_name": input_shop,
                    "files": [f.name for f in uploaded_files],
                    "review_rows": len(reviews_new),
                    "sales_rows": len(sales_new),
                    "reference_date": (
                        pd.Timestamp(reference_date) if input_platform == "Tokopedia" else None
                    ),
                }
            )
            st.session_state["analysis_result"] = None
            st.session_state["last_added_message"] = (
                f"Dataset {input_shop} ditambahkan: {fmt_int(len(reviews_new))} ulasan"
                + (
                    f" dan {fmt_int(len(sales_new))} baris data penjualan."
                    if not sales_new.empty
                    else "."
                )
            )
            st.session_state["last_added_issues"] = {
                "failed": processed["failed"],
                "unknown": processed["unknown"],
            }
            # Kosongkan pengunggah untuk toko berikutnya.
            st.session_state["uploader_version"] += 1
            st.rerun()

        if processed["failed"]:
            with st.expander("❌ File gagal diproses"):
                for item in processed["failed"]:
                    st.write(f"- {item}")

        if processed["unknown"]:
            with st.expander("⚠️ File/lembar kerja tidak dikenali"):
                for item in processed["unknown"]:
                    st.write(f"- {item}")

# Pesan berhasil ditampilkan setelah halaman dimuat ulang.
if st.session_state.get("last_added_message"):
    st.success(st.session_state.pop("last_added_message"))
    issues = st.session_state.pop("last_added_issues", {})
    if issues.get("failed"):
        with st.expander("❌ File gagal diproses"):
            for item in issues["failed"]:
                st.write(f"- {item}")
    if issues.get("unknown"):
        with st.expander("⚠️ File/lembar kerja tidak dikenali"):
            for item in issues["unknown"]:
                st.write(f"- {item}")


# ------------------------------------------------------------
# Daftar dataset yang akan dianalisis
# ------------------------------------------------------------

pending_reviews = st.session_state["pending_reviews"]
pending_sales = st.session_state["pending_sales"]

if st.session_state["pending_sources"]:
    st.subheader("📋 Dataset yang Akan Dianalisis")

    for source in st.session_state["pending_sources"]:
        c1, c2 = st.columns([5, 1])
        with c1:
            st.markdown(
                f"**{source['shop_name']}** ({source['platform']}): "
                f"{fmt_int(source['review_rows'])} ulasan"
                + (
                    f", {fmt_int(source['sales_rows'])} baris penjualan"
                    if source["sales_rows"]
                    else ""
                )
                + (
                    f", data diambil {source['reference_date'].strftime('%d-%m-%Y')}"
                    if source.get("reference_date") is not None
                    else ""
                )
            )
            with st.expander(f"{len(source['files'])} file"):
                st.write("\n".join(f"- {name}" for name in source["files"]))
        if c2.button("Hapus", key=f"remove_batch_{source['batch_id']}"):
            remove_batch(source["batch_id"])
            st.rerun()

    if not pending_reviews.empty:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Toko", pending_reviews["shop_name"].nunique())
        c2.metric("Platform", pending_reviews["platform"].nunique())
        c3.metric("Ulasan mentah", fmt_int(len(pending_reviews)))
        c4.metric("Produk", fmt_int(pending_reviews["product_id"].nunique()))

        if st.button("🚀 Jalankan Analisis", type="primary", width="stretch"):
            with st.spinner(
                "Pra-pemrosesan → Integrasi → Product-Month → "
                "Isolation Forest → Entropy Weight → TOPSIS..."
            ):
                st.session_state["analysis_result"] = run_analysis(
                    pending_reviews.drop(columns="_batch_id", errors="ignore").copy(),
                    pending_sales.drop(columns="_batch_id", errors="ignore").copy(),
                )
            st.success("Analisis selesai.")


# ------------------------------------------------------------
# Dashboard hasil analisis
# ------------------------------------------------------------

result = st.session_state.get("analysis_result")

if result is not None and not result["reviews"].empty:
    reviews = result["reviews"]
    sales = result["sales"]
    matching = result["matching"]
    product_month = result["product_month"]
    anomaly = result["anomaly"]
    if_info = result["if_info"]
    anomaly_summary = result["anomaly_summary"]
    preprocessing_audit = result["preprocessing_audit"]
    preprocessing_info = result["preprocessing_info"]
    dataset_flow = result["dataset_flow"]
    model_c = result["model_c"]
    entropy = result["entropy"]
    ranking = result["ranking"]
    ranking_checks = result["ranking_checks"]

    # Filter hanya membatasi data yang ditampilkan. Bobot dan peringkat tetap
    # dihitung dari seluruh dataset.
    st.sidebar.divider()
    st.sidebar.header("🔎 Filter")

    selected_platform = st.sidebar.selectbox(
        "Platform", ["Semua"] + sorted(reviews["platform"].dropna().unique()), key="filter_platform"
    )
    scope = (
        reviews
        if selected_platform == "Semua"
        else reviews[reviews["platform"] == selected_platform]
    )

    selected_shop = st.sidebar.selectbox(
        "Toko", ["Semua"] + sorted(scope["shop_name"].dropna().unique()), key="filter_shop"
    )
    if selected_shop != "Semua":
        scope = scope[scope["shop_name"] == selected_shop]

    product_names = scope.groupby("product_id")["product_name"].agg(
        lambda x: x.value_counts().index[0] if len(x.dropna()) else ""
    )
    product_map = {product_label(pid, name): pid for pid, name in product_names.items()}
    selected_product_label = st.sidebar.selectbox(
        "Produk", ["Semua"] + sorted(product_map.keys()), key="filter_product"
    )
    selected_product = product_map.get(selected_product_label)

    st.sidebar.caption(
        "Filter hanya membatasi informasi yang ditampilkan. Bobot dan "
        "peringkat tetap dihitung dari seluruh dataset yang dianalisis."
    )

    def apply_filter(df, use_product=True):
        """Menyaring tabel sesuai filter platform, toko, dan produk di sidebar."""
        if df is None or df.empty:
            return df
        out = df
        if selected_platform != "Semua" and "platform" in out.columns:
            out = out[out["platform"] == selected_platform]
        if selected_shop != "Semua" and "shop_name" in out.columns:
            out = out[out["shop_name"] == selected_shop]
        if use_product and selected_product and "product_id" in out.columns:
            out = out[out["product_id"] == selected_product]
        return out

    pages = st.tabs(
        [
            "🏠 Overview",
            "📈 Performa Produk",
            "🚨 Deteksi Anomali",
            "🎯 Prioritas Evaluasi",
            "⚙️ Detail Pengolahan",
        ]
    )

    # Halaman Overview
    with pages[0]:
        st.subheader("🏠 Overview")

        rv = apply_filter(reviews, use_product=False)
        pmv = apply_filter(product_month, use_product=False)
        av = apply_filter(anomaly, use_product=False)
        rkv = apply_filter(ranking, use_product=False)

        k = st.columns(6)
        k[0].metric("Toko", fmt_int(rv["shop_name"].nunique()))
        k[1].metric("Ulasan", fmt_int(len(rv)))
        k[2].metric("Produk", fmt_int(rv["product_id"].nunique()))
        k[3].metric("Product-Month", fmt_int(len(pmv)) if pmv is not None else "0")
        k[4].metric(
            "Anomali",
            (
                fmt_int(av["anomaly_status"].eq("Anomali").sum())
                if av is not None and not av.empty
                else "0"
            ),
        )
        k[5].metric("Alternatif TOPSIS", fmt_int(len(rkv)) if rkv is not None else "0")

        st.markdown("### Kondisi Data")
        condition = rv.groupby(["platform", "shop_name"], as_index=False).agg(
            ulasan=("review_key", "size"),
            produk=("product_id", "nunique"),
            tanpa_tanggal=("review_date", lambda x: int(x.isna().sum())),
            tanggal_awal=("review_date", "min"),
            tanggal_akhir=("review_date", "max"),
        )
        condition["tanggal_awal"] = condition["tanggal_awal"].dt.strftime("%d-%m-%Y")
        condition["tanggal_akhir"] = condition["tanggal_akhir"].dt.strftime("%d-%m-%Y")
        show_table(condition)
        st.caption(
            "Ulasan tanpa tanggal tetap disimpan, tetapi tidak digunakan "
            "pada pembentukan Product-Month."
        )

        left, right = st.columns(2)

        with left:
            st.markdown("### ⭐ Distribusi Rating")
            dist = (
                rv["rating"]
                .dropna()
                .astype(int)
                .value_counts()
                .reindex([1, 2, 3, 4, 5], fill_value=0)
                .rename_axis("Rating")
                .reset_index(name="Jumlah ulasan")
            )
            total = dist["Jumlah ulasan"].sum()
            dist["Persentase"] = (dist["Jumlah ulasan"] / total * 100).round(2) if total else 0.0
            st.plotly_chart(
                px.bar(dist, x="Rating", y="Jumlah ulasan", title="Distribusi Rating Konsumen"),
                width="stretch",
            )
            show_table(dist, decimals=2)

        with right:
            st.markdown("### 🎯 Distribusi Prioritas")
            if rkv is not None and not rkv.empty:
                dist_p = (
                    rkv["priority_category"]
                    .value_counts()
                    .reindex(["Sangat Tinggi", "Tinggi", "Sedang", "Rendah"], fill_value=0)
                    .rename_axis("Prioritas")
                    .reset_index(name="Jumlah produk")
                )
                st.plotly_chart(
                    px.bar(
                        dist_p,
                        x="Prioritas",
                        y="Jumlah produk",
                        title="Kategori Prioritas Evaluasi",
                    ),
                    width="stretch",
                )
                show_table(dist_p)

        st.caption(DISCLAIMER)

    # Halaman Performa Produk
    with pages[1]:
        st.subheader("📈 Performa Produk")

        pm_scope = apply_filter(product_month, use_product=False)
        if pm_scope is None or pm_scope.empty:
            st.warning("Belum ada Product-Month pada filter saat ini.")
        else:
            pm_names = pm_scope.groupby("product_id")["product_name"].first()
            pm_map = {product_label(pid, name): pid for pid, name in pm_names.items()}
            labels = sorted(pm_map.keys())

            if selected_product and selected_product in pm_map.values():
                chosen = selected_product
            elif selected_product:
                chosen = None
                st.info(
                    f"Produk terpilih memiliki kurang dari {MIN_PERIODS} "
                    "Product-Month sehingga tidak masuk pemodelan."
                )
            else:
                chosen = pm_map[st.selectbox("Pilih produk", labels, key="performance_product")]

            if chosen:
                pm = pm_scope[pm_scope["product_id"] == chosen].copy()
                pm = pm.merge(
                    anomaly[["product_id", "period", "anomaly_score", "anomaly_status"]],
                    on=["product_id", "period"],
                    how="left",
                )

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Product-Month", fmt_int(len(pm)))
                c2.metric("Ulasan", fmt_int(pm["review_volume"].sum()))
                c3.metric("Rata-rata rating terakhir", fmt_dec(pm["avg_rating"].iloc[-1], 2))
                c4.metric("Periode anomali", fmt_int(pm["anomaly_status"].eq("Anomali").sum()))

                pm["period_dt"] = pd.to_datetime(pm["period"] + "-01")
                fig = px.line(
                    pm,
                    x="period_dt",
                    y="avg_rating",
                    markers=True,
                    title="Rata-rata Rating per Product-Month",
                    labels={"period_dt": "Periode", "avg_rating": "avg_rating"},
                )
                anomalous = pm[pm["anomaly_status"] == "Anomali"]
                if not anomalous.empty:
                    fig.add_scatter(
                        x=anomalous["period_dt"],
                        y=anomalous["avg_rating"],
                        mode="markers",
                        marker=dict(size=13, symbol="x"),
                        name="Anomali",
                    )
                fig.update_yaxes(range=[0.8, 5.2])
                st.plotly_chart(fig, width="stretch")

                st.plotly_chart(
                    px.bar(
                        pm,
                        x="period_dt",
                        y="review_volume",
                        title="Volume Ulasan per Product-Month",
                        labels={"period_dt": "Periode"},
                    ),
                    width="stretch",
                )

                st.markdown("### Fitur Performa per Periode")
                show_table(pm[["period"] + IF_FEATURES + ["anomaly_score", "anomaly_status"]])

    # Halaman Deteksi Anomali
    with pages[2]:
        st.subheader("🚨 Deteksi Anomali")

        av = apply_filter(anomaly)
        if av is None or av.empty:
            st.warning("Tidak ada hasil deteksi pada filter saat ini.")
        else:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Product-Month", fmt_int(len(av)))
            c2.metric("Normal", fmt_int(av["anomaly_status"].eq("Normal").sum()))
            c3.metric("Anomali", fmt_int(av["anomaly_status"].eq("Anomali").sum()))
            c4.metric("Batas skor (τ)", fmt_dec(if_info.get("tau", 0)))

            st.caption(
                "anomaly_score = s(x, ψ). Product-Month dengan anomaly_score "
                "lebih besar daripada τ berstatus Anomali."
            )

            only_anomaly = st.checkbox("Tampilkan hanya Product-Month anomali", value=False)
            table = av if not only_anomaly else av[av["anomaly_status"] == "Anomali"]
            show_table(
                table[
                    ["platform", "shop_name", "product_id", "product_name", "period"]
                    + IF_FEATURES
                    + ["anomaly_score", "anomaly_pred", "anomaly_status"]
                ].sort_values("anomaly_score", ascending=False)
            )

            st.markdown("### Anomaly Frequency dan Anomaly Severity")
            sv = apply_filter(anomaly_summary)
            if sv is not None and not sv.empty:
                show_table(
                    sv[
                        [
                            "platform",
                            "shop_name",
                            "product_id",
                            "product_name",
                            "observation_periods",
                            "anomaly_periods",
                            "anomaly_frequency",
                            "anomaly_severity",
                        ]
                    ].sort_values("anomaly_frequency", ascending=False)
                )

    # Halaman Prioritas Evaluasi
    with pages[3]:
        st.subheader("🎯 Prioritas Evaluasi")

        if ranking is None or ranking.empty:
            st.warning("Peringkat TOPSIS belum tersedia.")
        else:
            st.markdown("### Bobot Kriteria (Entropy Weight)")
            weights_view = entropy.assign(kriteria=entropy["criterion"].map(CRITERIA_LABEL))[
                ["kriteria", "entropy", "divergence", "weight"]
            ]
            show_table(weights_view)
            st.caption(
                f"Jumlah bobot = {fmt_dec(entropy['weight'].sum())}. "
                "Kelima kriteria diperlakukan sebagai benefit terhadap prioritas evaluasi."
            )

            st.markdown("### Peringkat Prioritas Evaluasi")
            rv = apply_filter(ranking)
            pf = st.selectbox(
                "Kategori prioritas",
                ["Semua", "Sangat Tinggi", "Tinggi", "Sedang", "Rendah"],
                key="priority_filter",
            )
            if pf != "Semua":
                rv = rv[rv["priority_category"] == pf]

            if rv.empty:
                st.info("Tidak ada produk pada filter tersebut.")
            else:
                show_table(
                    rv[
                        ["rank", "platform", "shop_name", "product_id", "product_name"]
                        + MODEL_C
                        + [
                            "distance_positive",
                            "distance_negative",
                            "topsis_score",
                            "priority_category",
                        ]
                    ]
                )
                st.caption(
                    "Semakin besar nilai TOPSIS, semakin tinggi prioritas evaluasi "
                    "produk pada dataset yang sedang dianalisis. Kategori ditentukan "
                    "dari kuartil nilai TOPSIS: ≥ Q3 Sangat Tinggi, ≥ Q2 Tinggi, "
                    "≥ Q1 Sedang, < Q1 Rendah."
                )

                detail_map = {
                    product_label(r.product_id, r.product_name): r.product_id
                    for r in rv.itertuples()
                }
                chosen_label = st.selectbox(
                    "Lihat detail produk", list(detail_map.keys()), key="priority_detail_product"
                )
                detail = rv[rv["product_id"] == detail_map[chosen_label]].iloc[0]

                a, b, c = st.columns(3)
                a.metric("Peringkat", f"#{int(detail['rank'])}")
                b.metric("Nilai TOPSIS", fmt_dec(detail["topsis_score"]))
                c.metric("Prioritas", detail["priority_category"])

                show_table(
                    pd.DataFrame(
                        [
                            {"Kriteria": CRITERIA_LABEL[cname], "Nilai": float(detail[cname])}
                            for cname in MODEL_C
                        ]
                    )
                )

        st.caption(DISCLAIMER)

    # Halaman Detail Pengolahan
    with pages[4]:
        st.subheader("⚙️ Detail Pengolahan")

        detail_tabs = st.tabs(
            [
                "Pra-pemrosesan",
                "Pencocokan Shopee",
                "Integrasi",
                "Product-Month",
                "Isolation Forest",
                "Model C",
                "Entropy Weight",
                "TOPSIS",
            ]
        )

        with detail_tabs[0]:
            st.markdown("### Ringkasan Hasil Pra-pemrosesan per Toko")
            show_table(preprocessing_audit)

            dup_audit = preprocessing_info.get("shopee_dup_audit", pd.DataFrame())
            st.markdown("### Audit comment_id Berulang (Shopee)")
            if dup_audit is None or dup_audit.empty:
                st.info("Tidak ada comment_id Shopee yang berulang.")
            else:
                cats = [
                    "DUPLIKAT_KUAT",
                    "TIDAK_ADA_VARIASI_SALES",
                    "PERLU_PEMERIKSAAN",
                    "VARIASI_SALES_BERBEDA",
                ]
                summary = (
                    dup_audit.groupby("kategori")
                    .agg(
                        jumlah_comment_id=("review_id", "size"),
                        jumlah_baris=("jumlah_baris", "sum"),
                    )
                    .reindex(cats, fill_value=0)
                    .reset_index()
                )
                show_table(summary)
                st.caption(
                    "Hanya kategori DUPLIKAT_KUAT yang disisakan satu baris "
                    "(baris pertama). Kategori lain tidak dihapus pada tahap ini."
                )

            for warning in preprocessing_info.get("dedup_warnings", []):
                st.warning(warning)

        with detail_tabs[1]:
            if not matching or matching.get("shopee_reviews", 0) == 0:
                st.info("Tidak ada data Shopee.")
            else:
                c1, c2, c3 = st.columns(3)
                c1.metric("Ulasan Shopee", fmt_int(matching["shopee_reviews"]))
                c2.metric("Memperoleh variasi", fmt_int(matching["matched"]))
                c3.metric("Persentase", f"{fmt_dec(matching['match_percentage'], 2)}%")

                order = [
                    "MATCHED_SINGLE_VARIANT",
                    "MATCHED_MULTIPLE_VARIANT",
                    "PRODUCT_NOT_FOUND",
                    "PRODUCT_MATCH_VARIANT_EMPTY",
                    "ORDER_NOT_FOUND",
                    "NO_ORDER_SN",
                ]
                counts = pd.Series(matching.get("status_counts", {}))
                status_table = (
                    counts.reindex(
                        order + [s for s in counts.index if s not in order], fill_value=0
                    )
                    .rename_axis("Status pencocokan")
                    .reset_index(name="Jumlah ulasan")
                )
                total = status_table["Jumlah ulasan"].sum()
                status_table["Persentase"] = (
                    (status_table["Jumlah ulasan"] / total * 100).round(2) if total else 0.0
                )
                show_table(status_table, decimals=2)
                st.caption(
                    "Tahap 1: order_sn dicocokkan persis dengan No. Pesanan. "
                    "Tahap 2: item dalam pesanan dipilih berdasarkan skor kemiripan "
                    "nama produk (100 sama persis, 80 bagian teks, 70/60/40 untuk "
                    "Jaccard ≥ 0,80/0,60/0,40). Ulasan PRODUCT_NOT_FOUND dan "
                    "PRODUCT_MATCH_VARIANT_EMPTY dikeluarkan."
                )

        with detail_tabs[2]:
            st.markdown("### Validasi Pascaintegrasi")
            show_table(preprocessing_info.get("validation", pd.DataFrame()))

            st.markdown("### Dataset Hasil Integrasi")
            show_table(dataset_final_view(reviews).head(1000))
            st.caption(f"Menampilkan 1.000 baris pertama dari {fmt_int(len(reviews))} ulasan.")

            d1, d2 = st.columns(2)
            d1.download_button(
                "⬇️ Unduh Dataset_Final (XLSX)",
                data=dataset_final_xlsx(reviews),
                file_name="Dataset_Final.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
            d2.download_button(
                "⬇️ Unduh Dataset_Final (CSV)",
                data=csv_bytes(dataset_final_view(reviews)),
                file_name="Dataset_Final.csv",
                mime="text/csv",
            )

        with detail_tabs[3]:
            st.markdown("### Ringkasan Alur Dataset")
            show_table(dataset_flow)
            st.markdown("### Fitur Product-Month")
            st.caption(
                f"Unit analisis: product_id + periode (YYYY-MM). Produk dengan kurang "
                f"dari {MIN_PERIODS} Product-Month tidak digunakan."
            )
            show_table(
                product_month[
                    ["platform", "shop_name", "product_id", "product_name", "period"] + IF_FEATURES
                ]
            )

        with detail_tabs[4]:
            if if_info:
                config = pd.DataFrame(
                    [
                        {"Parameter": "n_estimators (B)", "Nilai": str(IF_N_ESTIMATORS)},
                        {
                            "Parameter": "max_samples (ψ)",
                            "Nilai": f"auto = min(256; {fmt_int(if_info['n_rows'])}) = {if_info['psi']}",
                        },
                        {"Parameter": "Batas kedalaman (l)", "Nilai": str(if_info["max_depth"])},
                        {"Parameter": "contamination", "Nilai": fmt_dec(IF_CONTAMINATION, 2)},
                        {"Parameter": "random_state", "Nilai": str(RANDOM_STATE)},
                        {"Parameter": "Batas skor τ", "Nilai": fmt_dec(if_info["tau"])},
                    ]
                )
                show_table(config)

                if if_info.get("predict_mismatch", 0):
                    st.warning(
                        f"{if_info['predict_mismatch']} status berbeda dengan predict() "
                        "scikit-learn (skor tepat pada batas τ)."
                    )
                st.markdown("### Uji Sensitivitas Contamination")
                show_table(if_info["sensitivity"])
                st.caption("Perubahan contamination tidak mengubah skor, hanya menggeser batas τ.")
            show_table(anomaly)

        with detail_tabs[5]:
            st.caption(
                "C1 = rata-rata low_rating_ratio; C2 = rata-rata max(0, −rating_change); "
                "C3 = rata-rata rating_std; C4 = periode anomali / seluruh periode; "
                "C5 = rata-rata anomaly_score pada periode anomali (0 jika tidak ada)."
            )
            show_table(model_c)

        with detail_tabs[6]:
            show_table(entropy)
            if not entropy.empty:
                st.plotly_chart(
                    px.bar(entropy, x="criterion", y="weight", title="Bobot Kriteria"),
                    width="stretch",
                )

        with detail_tabs[7]:
            st.markdown("### Pemeriksaan Peringkat")
            show_table(ranking_checks)
            st.markdown("### Hasil TOPSIS")
            show_table(ranking)

        st.divider()
        st.caption(DISCLAIMER)

elif result is not None:
    # Semua ulasan terbuang saat pra-pemrosesan.
    st.error("Tidak ada ulasan yang tersisa setelah pra-pemrosesan. Periksa kembali dataset.")

else:
    # Tampilan awal sebelum analisis dijalankan.
    st.markdown("""
        ## 👋 Selamat datang

        Aplikasi ini membantu pengelola toko memahami perubahan rating
        produk dari waktu ke waktu, menemukan periode yang menyimpang dari
        pola umum, dan menentukan produk yang perlu dievaluasi terlebih dahulu.

        ### Cara menggunakan

        **Shopee**
        1. Pilih Shopee dan isi nama toko.
        2. Pilih file ulasan beserta file data penjualan sekaligus.
        3. Klik **Tambahkan Dataset**.

        **Tokopedia**
        1. Pilih Tokopedia dan isi nama toko.
        2. Isi tanggal pengambilan data ulasan.
        3. Pilih file ulasan.
        4. Klik **Tambahkan Dataset**.

        Ulangi untuk toko lain, lalu klik **Jalankan Analisis**.

        ### Alur analisis

        `Ulasan → Pra-pemrosesan → Integrasi → Product-Month → Isolation Forest →
        Anomaly Frequency & Severity → Model C → Entropy Weight → TOPSIS → Prioritas Evaluasi`
        """)
    st.caption(DISCLAIMER)
