# Klasifikasi Churn Pelanggan Ritel Daring dengan HDFS, Apache Spark, dan MongoDB

Pipeline big data untuk memprediksi churn pelanggan pada dataset **Online Retail II**: data mentah disimpan di HDFS, dibersihkan dan diolah dengan Apache Spark (DataFrame, Spark SQL, MLlib), lalu hasil prediksi churn disimpan ke MongoDB. Dua model dibandingkan: **Gradient-Boosted Trees (GBT)** dan **LinearSVC**.

## Arsitektur

Semua layanan berjalan di Docker Compose (`docker-compose.yml`):

| Service | Image | Port | Keterangan |
|---|---|---|---|
| `namenode` | `apache/hadoop:3.4.3` | 9870, 8020 | HDFS NameNode + Web UI (http://localhost:9870) |
| `datanode` | `apache/hadoop:3.4.3` | 9864 | HDFS DataNode (http://localhost:9864) |
| `spark-master` | `apache/spark:3.5.3` | 8080, 7077 | Spark Master + UI (http://localhost:8080) |
| `spark-worker` | `apache/spark:3.5.3` | — | 2 core, memori 2 GB |
| `mongodb` | `mongo:7` | 27017 | Penyimpanan hasil prediksi churn |

Direktori HDFS yang dipakai (`src/Config.scala`):

| Path HDFS | Isi |
|---|---|
| `/data/online_retail/raw` | CSV mentah |
| `/data/online_retail/clean` | Parquet bersih |
| `/data/online_retail/features` | Parquet fitur churn |
| `/data/online_retail/output` | Hasil analisis, prediksi, eksperimen |

## Struktur Repositori

```text
.
├── conf/
│   └── spark-defaults.conf      # Konfigurasi Spark (driver/executor, HDFS default FS)
├── docs/
│   ├── grafik/                  # Grafik hasil (PNG)
│   ├── screenshots/             # Tangkapan layar bukti implementasi
│   └── tabel/                   # Tabel hasil (CSV) + transkrip verifikasi MongoDB
├── scripts/
│   ├── gabung_xlsx.py           # Gabungkan sheet .xlsx menjadi satu CSV
│   ├── tabel_grafik.py          # Tarik output HDFS -> tabel & grafik
│   ├── threshold_sweep.py       # Analisis ambang batas GBT dan LinearSVC
│   ├── seed_mongodb.py          # Simpan hasil prediksi ke MongoDB
│   ├── verify_mongodb.js        # Query verifikasi di mongosh
│   └── ...
├── src/
│   ├── Config.scala             # Path HDFS dan parameter global (seed, cutoff, rasio)
│   ├── 01_baca_hdfs.scala       # Baca data mentah dengan skema eksplisit
│   ├── 02_cleaning.scala        # Pembersihan data -> Parquet
│   ├── 03_analisis.scala        # Analisis penjualan (Spark SQL/DataFrame)
│   ├── 04_fitur_churn.scala     # Rekayasa fitur churn berbasis RFM
│   ├── 05_ml_churn.scala        # Latih & evaluasi GBTClassifier
│   ├── 06_eksperimen.scala      # Eksperimen skala data 25%, 50%, 100%
│   ├── 07_svm.scala             # Latih & evaluasi LinearSVC
│   └── 08_diagnostik.scala      # Feature importance, prediksi SVM, hasil per seed
├── docker-compose.yml
├── hadoop.env.example           # Contoh konfigurasi Hadoop (salin ke hadoop.env)
├── README.md
├── requirements.txt
└── LICENSE
```

> `data/` dan `docs/dokumen/` tidak disertakan di repositori (ukuran besar dan hanya untuk keperluan tugas).

## Prasyarat

- [Docker Desktop](https://www.docker.com/products/docker-desktop/) (dengan Docker Compose)
- Python 3.14 (dipakai saat pengembangan); paket Python tercantum di `requirements.txt`
- Git

## Persiapan

### 1. Kloning dan siapkan konfigurasi

```powershell
git clone <url-repositori> bigdataAkhir
Set-Location bigdataAkhir

# docker-compose.yml membaca ./hadoop.env
Copy-Item hadoop.env.example hadoop.env
```

### 2. Siapkan virtual environment Python

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Jika PowerShell menolak `Activate.ps1`:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
.\.venv\Scripts\Activate.ps1
```

### 3. Unduh dataset dan gabungkan sheet-nya

Unduh **Online Retail II** dari UCI Machine Learning Repository (<https://doi.org/10.24432/C5CG6D>), simpan berkas `.xlsx` sebagai:

```text
data/online_retail_II.xlsx
```

Lalu gabungkan kedua sheet menjadi satu CSV (~90 MB):

```powershell
python scripts\gabung_xlsx.py
# menghasilkan data\online_retail_II.csv
```

## Menjalankan Pipeline

Semua perintah dijalankan dari akar proyek.

### 1. Nyalakan layanan

```powershell
docker compose up -d
Start-Sleep -Seconds 20
docker compose ps
```

Pastikan `namenode`, `datanode`, `spark-master`, `spark-worker`, dan `mongodb` berstatus `Up`.

### 2. Unggah dataset ke HDFS

```powershell
docker compose exec namenode hdfs dfs -mkdir -p /data/online_retail/raw
docker compose exec namenode hdfs dfs -put -f `
  /opt/data/online_retail_II.csv `
  /data/online_retail/raw/online_retail_II.csv
docker compose exec namenode hdfs dfs -ls -h /data/online_retail/raw
```

Folder lokal `data/` sudah di-mount ke `/opt/data` di dalam container `namenode`.

### 3. Jalankan tahap Spark

Buka `spark-shell`:

```powershell
docker compose exec spark-master /opt/spark/bin/spark-shell --master spark://spark-master:7077
```

Di prompt `scala>`, jalankan `:load` satu per satu dan tunggu hingga selesai:

```text
:load /opt/project/src/Config.scala
:load /opt/project/src/01_baca_hdfs.scala
:load /opt/project/src/02_cleaning.scala
:load /opt/project/src/03_analisis.scala
:load /opt/project/src/04_fitur_churn.scala
:load /opt/project/src/05_ml_churn.scala
:load /opt/project/src/07_svm.scala
:load /opt/project/src/06_eksperimen.scala
:load /opt/project/src/08_diagnostik.scala
```

Catatan:
- `Config.scala` harus dimuat lebih dulu karena mendefinisikan path HDFS dan parameter global.
- `07_svm.scala` memerlukan fungsi `evaluasi` dari `05_ml_churn.scala`, jadi harus dijalankan di sesi Spark yang sama.
- `05_ml_churn.scala` dan `07_svm.scala` menulis `output/prediksi` dan `output/prediksi_svm` yang dipakai `threshold_sweep.py` dan `seed_mongodb.py`.

Keluar dari shell dengan `:quit`.

### 4. Tarik hasil dan buat tabel/grafik

Pastikan container `namenode` masih hidup.

```powershell
python scripts\tabel_grafik.py
python scripts\threshold_sweep.py
```

Keluaran:
- `docs/tabel/*.csv` (pendapatan per negara, tren bulanan, produk terlaris, distribusi frekuensi, eksperimen skala, prediksi, feature importance, perbandingan model, threshold sweep)
- `docs/grafik/*.png`

### 5. Simpan hasil prediksi ke MongoDB

```powershell
python scripts\seed_mongodb.py
```

Script ini membuat dokumen dari `docs/tabel/prediksi.csv`, menyalinnya ke container `mongodb`, menjalankan `mongosh`, lalu menulis transkrip ke `docs/tabel/mongodb_mongosh.txt`. Hasil yang diharapkan: 1.020 dokumen prediksi.

Verifikasi manual (jalankan di dalam container agar tidak tertukar dengan MongoDB lain di host):

```powershell
docker compose exec -T mongodb mongosh --quiet bigdata --eval "db.prediksi_churn.countDocuments()"
docker compose exec -T mongodb mongosh --quiet bigdata --eval "db.prediksi_churn.findOne({ customer_id: 12348 }, { _id: 0 })"
```

### 6. Matikan lingkungan

```powershell
docker compose stop     # hentikan container, data tetap tersimpan
docker compose down     # hapus container, volume data tetap tersimpan
```

> Jangan memakai `docker compose down -v` kecuali ingin menghapus volume HDFS dan MongoDB.

## Hasil Utama

| Tahap | Hasil |
|---|---|
| Data mentah | 1.067.371 baris, 8 kolom |
| Data bersih | 797.015 baris, 5.939 pelanggan |
| Data pemodelan | 5.278 pelanggan (2.997 churn / 2.281 tetap) |
| Split | 4.258 latih / 1.020 uji (80:20) |

| Model | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|
| GBTClassifier | 73,43% | 77,56% | 77,69% | 77,62% | 0,8089 |
| LinearSVC | 73,14% | 73,74% | 84,96% | 78,96% | 0,7959 |

Dengan ambang keputusan 0,40, GBT mencapai accuracy 74,31%, precision 74,89%, recall 85,29%, dan F1 79,75%. Fitur paling penting bagi GBT adalah `recency_days`, diikuti `frequency` dan `distinct_products`.

## Troubleshooting

| Gejala | Solusi |
|---|---|
| `container name "/namenode" is already in use` | Ada container lama bernama sama; hentikan/rename container lama, lalu `docker compose up -d` |
| `Safe mode is ON` saat menulis HDFS | Tunggu 30 detik atau `docker compose exec namenode hdfs dfsadmin -safemode leave` |
| `hadoop.env` tidak ditemukan | `Copy-Item hadoop.env.example hadoop.env` |
| `:load` gagal karena variabel tidak dikenal | Muat `Config.scala` lebih dulu; `07_svm.scala` butuh `05_ml_churn.scala` di sesi yang sama |
| `tabel_grafik.py` gagal mengambil data | Output HDFS belum ada; cek `docker compose exec namenode hdfs dfs -ls -R /data/online_retail/output` |
| `seed_mongodb.py` gagal | Container MongoDB belum siap; tunggu lalu ulangi, atau cek `docker compose logs mongodb` |

## Dataset dan Lisensi

- **Dataset:** Online Retail II, UCI Machine Learning Repository, DOI [10.24432/C5CG6D](https://doi.org/10.24432/C5CG6D), lisensi CC BY 4.0. Dataset tidak disertakan dalam repositori ini; unduh dari sumber aslinya.
- **Kode:** lisensi MIT, lihat [LICENSE](LICENSE).
