Prediksi kelayakan penyeberangan & wisata Karimunjawa berbasis data cuaca maritim (Open-Meteo API), dibangun dengan pipeline MLOps end-to-end.

## Tujuan Proyek

Memprediksi status **Layak** / **Tidak Layak** untuk aktivitas penyeberangan laut ke Karimunjawa berdasarkan parameter cuaca maritim (angin, curah hujan, tekanan udara, suhu, kelembapan) yang diambil secara real-time dan berkala dari Open-Meteo Forecast API. Proyek ini bertujuan membantu wisatawan dan operator kapal mengambil keputusan lebih awal (H-1/H-2) untuk menghindari kerugian akibat pembatalan mendadak.

## Struktur Direktori

MLOps-Karimunjawa/
├── .devcontainer/       # Konfigurasi GitHub Codespaces (devcontainer.json)
├── .github/workflows/   # CI/CD pipeline (GitHub Actions)
├── data/
│   ├── raw/              # Data mentah hasil fetch dari Open-Meteo API
│   └── processed/        # Data hasil preprocessing/feature engineering
├── models/               # Model hasil training (artifact, tidak di-commit ke git)
├── notebooks/            # Notebook eksplorasi & eksperimen (EDA, dsb.)
├── src/                  # Source code utama (data pipeline, training, API)
├── config/               # File konfigurasi (parameter, threshold, dsb.)
├── tests/                # Unit test
├── requirements.txt      # Daftar dependency Python
├── .gitignore
├── LICENSE
└── README.md
```

## Cara Menjalankan Codespaces

1. Buka repository ini di GitHub.
2. Klik tombol **Code** → tab **Codespaces** → **Create codespace on main**.
3. Tunggu environment selesai di-build sesuai konfigurasi pada `.devcontainer/devcontainer.json` (Python 3.11 + dependency otomatis ter-install lewat `requirements.txt`).
4. Setelah Codespace aktif, environment sudah siap dipakai.
5. Bisa tuliskan perintah python src/ingest_data.py untuk mencoba mengambil data dari openmateo

## Menjalankan Pipeline Data
 1. Fetch Data Cuaca
 Data cuaca diambil dari Open-Meteo Forecast API menggunakan:

python src/ingest_data.py

Script mengambil data cuaca dalam interval per jam untuk wilayah Jepara yang digunakan sebagai representasi kondisi cuaca menuju Karimunjawa.

Parameter cuaca yang diambil meliputi:

- temperature
- humidity
- pressure
- wind_speed
- rain

Secara default, script mengambil data 7 hari ke belakang dan data forecast 1 hari dari Open-Meteo. Data forecast yang waktunya belum terjadi akan dibuang.

Data hasil ingestion disimpan di:
data/raw/

Setiap kali proses ingestion dijalankan, data disimpan sebagai file snapshot baru dengan timestamp, contohnya:

data/raw/
├── weather_20260928_200001.csv
├── weather_20260928_210001.csv
└── weather_20260928_220001.csv

Dengan mekanisme tersebut, data hasil ingestion sebelumnya tidak tertimpa.
Untuk mengambil data historis dengan jumlah hari tertentu, dapat menggunakan:

python src/ingest_data.py --days 30

Perintah tersebut mengambil data 30 hari ke belakang.


2. Preprocessing & Feature Engineering

Setelah data berhasil diambil, jalankan:

python src/preprocess.py

Script akan membaca seluruh file snapshot weather_*.csv yang terdapat di data/raw/, kemudian menggabungkan data tersebut sebelum dilakukan preprocessing.

Tahapan preprocessing meliputi:

- Menggabungkan seluruh snapshot data cuaca
- Menghapus data duplikat berdasarkan timestamp
- Mengurutkan data berdasarkan waktu
- Menangani missing value
- Melakukan interpolasi data numerik
- Membuat fitur berbasis kondisi cuaca 3 jam
- Membuat label kelayakan

Feature engineering yang digunakan:

- pressure_drop_3h
- wind_speed_roll_max_3h
- rain_roll_sum_3h
- hour

Data hasil preprocessing disimpan di:

data/processed/jepara_weather_clean.csv
Aturan Label Kelayakan

Label kelayakan dibuat berdasarkan kondisi cuaca.
Status Tidak Layak (0) diberikan apabila memenuhi salah satu kondisi berikut:

wind_speed >= 30 km/h
ATAU
rain >= 20 mm
ATAU
pressure_drop_3h >= 5 hPa

Jika tidak memenuhi kondisi tersebut, maka diberikan status:

Layak (1)

Kolom hasil labeling:

kelayakan_label → 1 = Layak, 0 = Tidak Layak
kelayakan → "Layak" atau "Tidak Layak"


## Simulasi Ingestion Berkala

Script ingestion juga dapat digunakan untuk melakukan simulasi pengambilan data secara berkala.

Contoh:
python src/ingest_data.py --runs 3 --every 60

Perintah tersebut akan melakukan pengambilan data sebanyak 3 kali dengan jeda 60 detik antar pengambilan.
Setiap pengambilan menghasilkan file snapshot baru sehingga data sebelumnya tetap tersimpan.


## Versioning Data dengan DVC

Dataset mentah (`data/raw/`) dilacak oleh DVC, bukan Git. Git hanya menyimpan file penunjuk `data/raw.dvc` (berisi hash, jumlah file, dan ukuran), sedangkan data aslinya disimpan di DVC remote (`../dvc-storage`). Dengan begitu repositori Git tetap ringan, tapi setiap versi dataset tetap bisa ditelusuri.

### Alur menambah versi data baru

1. Ambil data terbaru (menghasilkan file snapshot baru di `data/raw/`):
```bash
   python src/ingest_data.py
```
2. Cek perubahan dataset:
```bash
   dvc status
```
   `data/raw` akan berstatus *modified*.
3. Catat versi baru di DVC (hash di `data/raw.dvc` berubah):
```bash
   dvc add data/raw
```
4. Commit file penunjuk dan beri tag versi:
```bash
   git add data/raw.dvc
   git commit -m "data: add new ingestion snapshot"
   git tag data-v2
```
5. Kirim data ke remote:
```bash
   dvc push
```

### Membandingkan dua versi

```bash
dvc diff data-v1 data-v2
```

Perintah ini menampilkan file yang ditambah atau berubah di antara dua versi dataset.

### Kembali ke versi lama

```bash
git checkout data-v1
dvc checkout
```

### Catatan

Remote DVC yang dipakai adalah folder lokal, jadi `dvc pull` hanya bisa dijalankan di komputer yang punya folder tersebut. Untuk kolaborasi, remote bisa diganti ke penyimpanan cloud (S3, GCP, atau MinIO).

odel API memakai rf_200_depth10 (Version 1, F1 tertinggi 31,87%).




## Model Registry (LK-08)

Model terdaftar: `karimunjawa-kelayakan`. Versi aktif untuk inferensi: **v1** (stage/alias `production`).

| Versi | Run | n_estimators | max_depth | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| 1 | rf_200_depth10 | 200 | 10 | 90,38% | 40,40% | 26,32% | 31,87% |
| 2 | rf_200_depth7 | 200 | 7 | 88,58% | 31,11% | 27,63% | 29,27% |

Alasan memilih v1: F1 lebih tinggi (31,87% dibanding 29,27%). Versi 2 dengan `max_depth=7` memiliki recall sedikit lebih tinggi (27,63% dibanding 26,32%), tetapi precision turun dari 40,40% menjadi 31,11% dan accuracy turun dari 90,38% menjadi 88,58%. Versi 2 tetap di Staging sebagai pembanding.
Riwayat transisi: `models/registry_log.md`. Lineage data: `models/model_registry.yaml`.

Memuat model: `mlflow.pyfunc.load_model("models:/karimunjawa-kelayakan@production")`

## CI/CD (LK-09)

Workflow `.github/workflows/mlops-automation.yaml` berjalan otomatis pada push dan pull request ke `main`: test (pytest), train (dvc pull, preprocess, train), evaluate, lalu register ke MLflow Model Registry (Staging, hanya di `main`).

Threshold validasi (`config/thresholds.json`): accuracy >= 0,80, recall >= 0,20, F1 >= 0,25. LK-01 menetapkan metrik keberhasilan (accuracy, recall kelas Tidak Layak yang diprioritaskan, F1-score, dan latency) tanpa angka ambang, sehingga ambang ditetapkan di LK-09 sekitar 80% dari hasil terbaik LK-06. Recall disertakan sebagai gerbang karena LK-01 memprioritaskannya untuk menghindari false negative. Latency tidak diperiksa di CI karena diukur pada layanan API (LK-07) dan skrip verifikasi registry (LK-08)

Batasan: DVC remote untuk CI berupa folder `dvc-ci-storage/` di repo (data kecil). Untuk produksi sebaiknya memakai S3 atau GCS. Registry MLflow di CI memakai SQLite sementara, sehingga versi selalu mulai dari 1 dan hasilnya diunggah sebagai artifact `mlflow-registry`.


## LK10
# Menjalankan Seluruh Sistem dengan Docker Compose

Satu perintah menjalankan tiga layanan dalam satu jaringan:

| Layanan | Peran | Port host |
|---|---|---|
| `mlflow-server` | MLflow tracking server dan Model Registry | 5000 |
| `seed-registry` | Tugas sekali jalan: mendaftarkan `models/model.pkl` ke registry (alias `production`) | - |
| `api-service` | API inferensi FastAPI; menarik model dari `mlflow-server` lewat nama layanan | 8000 |

Ketiganya terhubung lewat custom bridge network `mlops-net` (service discovery dengan nama layanan).
Data MLflow (metadata dan artefak model) disimpan di volume `mlflow-data`, sehingga tidak hilang saat kontainer dimatikan.
`depends_on` dengan healthcheck memastikan urutan: `mlflow-server` sehat, lalu `seed-registry` selesai, baru `api-service` mulai.

### Prasyarat
Docker dengan Compose v2 (sudah tersedia di GitHub Codespaces). File `models/model.pkl`, `requirements-api.txt`, dan `requirements-mlflow.txt` ada di repositori.

### Menjalankan
```bash
docker compose up -d --build
docker compose ps -a
```

### Menguji
```bash
curl http://localhost:8000/health
curl http://localhost:8000/model-info      # bukti model ditarik dari mlflow-server
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"temperature": 29.5, "humidity": 70, "pressure": 1009.3, "wind_speed": 21.5, "rain": 0.0, "pressure_drop_3h": 1.2, "wind_speed_roll_max_3h": 22.0, "rain_roll_sum_3h": 0.0, "hour": 14}'
```
MLflow UI: http://localhost:5000 (di Codespaces, buka lewat tab Ports).

### Replika API
```bash
docker compose up -d --scale api-service=3
docker compose ps
```
Replika memakai port host 8000-8010 secara berurutan.

### Menghentikan
```bash
docker compose down        # kontainer dihapus, data di volume tetap ada
docker compose down -v     # sekaligus menghapus volume (data registry hilang)
```


## Model Serving dan Scaling (LK-10)

Model `karimunjawa-kelayakan` (alias `production`) dilayani oleh image `karimunjawa-mlflow-model:1.0` yang dibangun dengan `mlflow models build-docker`. Layanan `model-serving` berjalan dalam 3 replika di belakang nginx (`load-balancer`).

Persiapan (sekali): jalankan sistem LK-09, isi registry, lalu bangun image:

    docker compose up -d mlflow-server
    docker compose exec -T mlflow-server python /seed/seed_registry.py
    export MLFLOW_TRACKING_URI=http://localhost:5000
    mlflow models build-docker -m "models:/karimunjawa-kelayakan@production" -n karimunjawa-mlflow-model:1.0

Jalankan seluruh sistem:

    docker compose up -d
    docker compose ps

Akses endpoint prediksi (melalui nginx, port 8080):

    curl -X POST http://localhost:8080/invocations -H "Content-Type: application/json" -d '{"dataframe_split": {"columns": ["temperature","humidity","pressure","wind_speed","rain","pressure_drop_3h","wind_speed_roll_max_3h","rain_roll_sum_3h","hour"], "data": [[29.5, 70, 1009.3, 21.5, 0.0, 1.2, 22.0, 0.0, 14]]}}'

Keluaran `{"predictions": [0]}` berarti Tidak Layak dan `[1]` berarti Layak.

Menambah jumlah replika secara dinamis, tanpa mematikan layanan lain:

    docker compose up -d --scale model-serving=5

Jumlah bawaan ada di `docker-compose.yaml` (`deploy.replicas: 3`). Hentikan sistem dengan `docker compose down`.



## Monitoring dengan Prometheus dan Grafana(LK 11)

Sistem ditambah empat layanan: `inference-gateway` (meneruskan permintaan ke 3 replika model secara bergantian dan mengekspos `/metrics`), `prometheus` (scrape tiap 5 detik, konfigurasi di `prometheus.yml`), `grafana`, dan `cadvisor` (CPU dan RAM kontainer). Gateway menggantikan `load-balancer` (nginx) dari LK-10.

Jalankan:

    docker compose up -d --build

Alamat layanan:

| Layanan | Alamat |
|---|---|
| Endpoint prediksi | `http://localhost:8080/invocations` |
| Metrik gateway | `http://localhost:8080/metrics` |
| Prometheus | `http://localhost:9090` |
| Grafana | `http://localhost:3000` (admin / admin) |

Sumber data Prometheus sudah terhubung otomatis lewat provisioning. Dashboard `Monitoring Model Karimunjawa` dibuat manual di Grafana dan memuat throughput, distribusi trafik per replika, proporsi prediksi Tidak Layak, serta rata-rata fitur input (`wind_speed`, `pressure_drop_3h`).

### Metrik utama

| Panel | PromQL |
|---|---|
| Throughput (req/s) | `sum(rate(model_requests_total[1m]))` |
| Distribusi trafik per replika | `sum by (replica) (rate(model_requests_total[1m]))` |
| Proporsi prediksi Tidak Layak | `sum(rate(model_predictions_total{label="Tidak Layak"}[1m])) / sum(rate(model_predictions_total[1m]))` |
| Rata-rata wind_speed input | `sum(rate(input_wind_speed_sum[1m])) / sum(rate(input_wind_speed_count[1m]))` |
| Rata-rata pressure_drop_3h input | `sum(rate(input_pressure_drop_3h_shifted_sum[1m])) / sum(rate(input_pressure_drop_3h_shifted_count[1m])) - 2` |

Catatan: nilai `pressure_drop_3h` dicatat gateway dengan offset +2 (metrik `input_pressure_drop_3h_shifted`) karena `prometheus_client` tidak