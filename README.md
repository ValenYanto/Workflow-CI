# Workflow CI Telco Churn

Repository ini menjalankan training sebagai MLflow Project pada setiap push ke `main` dan saat `workflow_dispatch` dipilih. Workflow menyalakan tracking server lokal di runner, menyimpan folder `mlruns/` sebagai Actions artifact, lalu meng-commit artefak tersebut ke repository yang sama.

## Uji lokal

Dengan Python 3.12.7 dan dependency pada `MLProject/conda.yaml` sudah terpasang, aktifkan environment terlebih dahulu:

```bash
source .venv/bin/activate  # sesuaikan path environment lokal Anda
mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns --host 127.0.0.1 --port 5000
mlflow run MLProject/ --env-manager=local
```

Jalankan kedua perintah pada terminal berbeda. Sebelum push pertama, buat repository GitHub public bernama `Workflow-CI`, gunakan branch `main`, lalu push seluruh isi folder ini. Di GitHub, buka tab **Actions** dan jalankan workflow secara manual bila diperlukan.
