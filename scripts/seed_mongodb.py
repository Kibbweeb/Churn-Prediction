from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABEL = ROOT / "docs" / "tabel"
SEED_JS = TABEL / "mongodb_seed.js"
VERIFIKASI = ROOT / "scripts" / "verify_mongodb.js"
TRANSKRIP = TABEL / "mongodb_mongosh.txt"


def segmen(prob: float) -> str:
    if prob >= 0.70:
        return "tinggi"
    if prob >= 0.50:
        return "sedang"
    return "rendah"


def jalankan(perintah: list[str], stdin: str | None = None) -> str:
    hasil = subprocess.run(perintah, input=stdin, text=True,
                           capture_output=True, cwd=ROOT)
    if hasil.returncode != 0:
        raise RuntimeError(
            f"Gagal: {' '.join(perintah)}\n{hasil.stdout}\n{hasil.stderr}")
    return hasil.stdout


def main() -> None:
    df = pd.read_csv(TABEL / "prediksi.csv")
    dibuat = datetime.now(timezone.utc).replace(microsecond=0).isoformat()

    dokumen = []
    for row in df.itertuples(index=False):
        prob = float(row.prob_churn)
        dokumen.append({
            "customer_id": int(row.CustomerID),
            "label_aktual": int(row.label),
            "prediksi_churn": int(row.prediction),
            "probabilitas_churn": prob,
            "segmen_risiko": segmen(prob),
            "model": "GBTClassifier",
            "cutoff_date": "2011-09-09",
            "dibuat_pada": {"$date": dibuat},
        })

    isi = json.dumps(dokumen, ensure_ascii=False)
    js = (
        'db = db.getSiblingDB("bigdata");\n'
        'db.prediksi_churn.drop();\n'
        f'db.prediksi_churn.insertMany({isi}, {{ ordered: false }});\n'
        'db.prediksi_churn.createIndex({ customer_id: 1 }, '
        '{ unique: true, name: "idx_customer" });\n'
        'db.prediksi_churn.createIndex({ segmen_risiko: 1, probabilitas_churn: -1 }, '
        '{ name: "idx_segmen_prob" });\n'
        'print("inserted=" + db.prediksi_churn.countDocuments());\n'
    )
    SEED_JS.write_text(js, encoding="utf-8")

    jalankan(["docker", "cp", str(SEED_JS), "mongodb:/tmp/mongodb_seed.js"])
    keluaran_seed = jalankan(
        ["docker", "compose", "exec", "-T", "mongodb",
         "mongosh", "--quiet", "bigdata", "/tmp/mongodb_seed.js"])
    print(keluaran_seed.strip())

    jalankan(["docker", "cp", str(VERIFIKASI), "mongodb:/tmp/verify_mongodb.js"])
    keluaran = jalankan(
        ["docker", "compose", "exec", "-T", "mongodb",
         "mongosh", "--quiet", "bigdata", "/tmp/verify_mongodb.js"])
    TRANSKRIP.write_text(keluaran, encoding="utf-8")
    print(keluaran)
    print(f"ok  transkrip: {TRANSKRIP}")


if __name__ == "__main__":
    main()
