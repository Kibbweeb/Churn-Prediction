"""Threshold sweep untuk GBT dan LinearSVC.

Membaca skor prediksi data uji yang sudah disimpan:
    docs/tabel/prediksi.csv      (kolom: CustomerID, label, prediction, prob_churn)
    docs/tabel/prediksi_svm.csv  (kolom: CustomerID, label, prediction, skor)

Menghasilkan:
    docs/tabel/threshold_sweep_gbt.csv
    docs/tabel/threshold_sweep_svm.csv
    docs/grafik/10_threshold_sweep.png

Jalankan dari akar proyek:
    .venv\\Scripts\\python.exe scripts\\threshold_sweep.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
TABEL = ROOT / "docs" / "tabel"
GRAFIK = ROOT / "docs" / "grafik"

plt.rcParams.update({
    "figure.dpi": 110,
    "font.size": 9,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def idn(x, desimal=2) -> str:
    s = f"{x:,.{desimal}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def fmt_id(desimal=2):
    return FuncFormatter(lambda v, _: idn(v, desimal))


def metrik(df: pd.DataFrame, kolom_skor: str, ambang: float) -> dict:
    y = df["label"].astype(int).to_numpy()
    pred = (df[kolom_skor].astype(float).to_numpy() >= ambang).astype(int)
    tp = int(((y == 1) & (pred == 1)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    acc = (tp + tn) / len(y)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {
        "threshold": ambang,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "accuracy": acc, "precision": prec, "recall": rec, "f1": f1,
        "n_prediksi_churn": int(pred.sum()),
        "laju_prediksi": pred.mean(),
    }


def sweep(df: pd.DataFrame, kolom_skor: str, ambang: np.ndarray,
          nama: str) -> pd.DataFrame:
    baris = [metrik(df, kolom_skor, float(t)) for t in ambang]
    hasil = pd.DataFrame(baris)
    hasil.insert(0, "model", nama)
    kolom = ["model", "threshold", "tp", "fp", "fn", "tn", "accuracy",
             "precision", "recall", "f1", "n_prediksi_churn", "laju_prediksi"]
    hasil = hasil[kolom]
    return hasil


def main() -> None:
    gbt = pd.read_csv(TABEL / "prediksi.csv")
    svm = pd.read_csv(TABEL / "prediksi_svm.csv")

    # Rentang halus untuk grafik; baris terpilih untuk tabel artikel.
    ambang_gbt = np.round(np.arange(0.30, 0.701, 0.01), 2)
    ambang_svm = np.round(np.arange(-0.60, 0.601, 0.05), 2)

    sweep_gbt = sweep(gbt, "prob_churn", ambang_gbt, "GBT")
    sweep_svm = sweep(svm, "skor", ambang_svm, "LinearSVC")

    sweep_gbt.to_csv(TABEL / "threshold_sweep_gbt.csv", index=False,
                     float_format="%.4f")
    sweep_svm.to_csv(TABEL / "threshold_sweep_svm.csv", index=False,
                     float_format="%.4f")

    # ----- Grafik dua panel -----
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.4, 3.8), sharey=True)
    for ax, data, judul, bawaan in (
        (a1, sweep_gbt, "GBT — probabilitas churn", 0.50),
        (a2, sweep_svm, "LinearSVC — skor margin", 0.00),
    ):
        ax.plot(data["threshold"], data["precision"] * 100,
                color="#2f6f9f", lw=1.7, label="Precision")
        ax.plot(data["threshold"], data["recall"] * 100,
                color="#b04a42", lw=1.7, label="Recall")
        ax.plot(data["threshold"], data["f1"] * 100,
                color="#4a8a5c", lw=1.7, label="F1")
        ax.axvline(bawaan, color="black", ls="--", lw=1,
                   label=f"Ambang bawaan ({idn(bawaan, 2)})")
        ax.set_title(judul, fontsize=9.5)
        ax.set_xlabel("Ambang keputusan")
        ax.set_ylim(55, 100)
        ax.yaxis.set_major_formatter(fmt_id(0))
        ax.legend(fontsize=7, loc="lower left", ncol=2, frameon=False)

    a1.set_ylabel("Metrik (%)")
    fig.suptitle("Trade-off Precision–Recall pada Berbagai Ambang Keputusan",
                 fontsize=10.5)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(GRAFIK / "10_threshold_sweep.png", dpi=300,
                bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # ----- Ringkasan konsol -----
    print("=== GBT (ambang terpilih) ===")
    pilih_gbt = sweep_gbt[sweep_gbt["threshold"].isin([0.30, 0.40, 0.50, 0.60, 0.70])]
    print(pilih_gbt[["threshold", "tp", "fp", "fn", "tn", "accuracy",
                     "precision", "recall", "f1"]].to_string(index=False,
                     float_format=lambda v: f"{v:.4f}"))
    print("\n=== LinearSVC (ambang terpilih) ===")
    pilih_svm = sweep_svm[sweep_svm["threshold"].isin([-0.40, 0.00, 0.40])]
    print(pilih_svm[["threshold", "tp", "fp", "fn", "tn", "accuracy",
                     "precision", "recall", "f1"]].to_string(index=False,
                     float_format=lambda v: f"{v:.4f}"))
    print("\nok  threshold_sweep_gbt.csv / threshold_sweep_svm.csv / 10_threshold_sweep.png")


if __name__ == "__main__":
    main()
