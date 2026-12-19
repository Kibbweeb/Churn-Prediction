"""Tarik hasil Spark dari HDFS, rapikan tabel, dan buat semua grafik.

Jalankan dari akar proyek:
    .venv\\Scripts\\python.exe scripts\\tabel_grafik.py

Butuh container namenode hidup (untuk hdfs dfs -cat).
"""

import os
import subprocess
import textwrap

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

TABEL = "docs/tabel"
GRAFIK = "docs/grafik"
BASE = "/data/online_retail/output"

SUMBER = {
    "pendapatan_per_negara": "analisis/pendapatan_per_negara",
    "tren_bulanan":          "analisis/tren_bulanan",
    "produk_terlaris":       "analisis/produk_terlaris",
    "distribusi_frekuensi":  "analisis/distribusi_frekuensi",
    "eksperimen_skala":      "eksperimen_skala",
    "prediksi":              "prediksi",
    # Hasil tambahan dari src/08_diagnostik.scala (opsional).
    "feature_importance":    "feature_importance",
    "prediksi_svm":          "prediksi_svm",
    "eksperimen_seed":       "eksperimen_seed",
}

os.makedirs(TABEL, exist_ok=True)
os.makedirs(GRAFIK, exist_ok=True)


def ambil(nama, sub):
    """Ambil part-*.csv dari HDFS lewat docker exec, simpan sebagai satu CSV lokal."""
    cmd = ["docker", "compose", "exec", "-T", "namenode",
           "bash", "-c", f"hdfs dfs -cat {BASE}/{sub}/part-*.csv"]
    hasil = subprocess.run(cmd, capture_output=True)
    if hasil.returncode != 0:
        print(f"GAGAL {nama}: {hasil.stderr.decode()[:200]}")
        return False
    with open(f"{TABEL}/{nama}.csv", "wb") as f:
        f.write(hasil.stdout)
    print(f"ok  {nama:24s} {len(hasil.stdout):>7d} byte")
    return True


def simpan(fig, nama):
    fig.savefig(f"{GRAFIK}/{nama}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"grafik {nama}.png")


def tulis(df, nama, desimal=2):
    """Tulis CSV dengan angka yang rapi (bukan notasi ilmiah)."""
    df.to_csv(f"{TABEL}/{nama}.csv", index=False, float_format=f"%.{desimal}f")


def idn(x, desimal=0):
    """Format angka gaya Indonesia: 1.234,56"""
    s = f"{x:,.{desimal}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def fmt_id(desimal=0):
    return FuncFormatter(lambda v, _: idn(v, desimal))


def roc_curve(y, skor):
    y = np.asarray(y).astype(int)
    skor = np.asarray(skor, dtype=float)
    urut = np.argsort(-skor)
    y = y[urut]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    tpr = np.r_[0.0, tp / tp[-1]]
    fpr = np.r_[0.0, fp / fp[-1]]
    return fpr, tpr


def auc_roc(y, skor):
    """AUC berbasis peringkat (Mann-Whitney): tahan terhadap skor kembar."""
    y = np.asarray(y).astype(int)
    skor = np.asarray(skor, dtype=float)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return 0.5
    r = pd.Series(skor).rank(method="average").to_numpy()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def metrik(y, pred, skor):
    y = np.asarray(y).astype(int)
    pred = np.asarray(pred).astype(int)
    tp = int(((y == 1) & (pred == 1)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    acc = (tp + tn) / len(y)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, akurasi=acc,
                presisi=prec, recall=rec, f1=f1, auc=auc_roc(y, skor))


plt.rcParams.update({
    "figure.dpi": 110,
    "font.size": 9,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# ---------- 1. Tarik semua CSV ----------
berhasil = {n: ambil(n, s) for n, s in SUMBER.items()}

# ---------- 2. Grafik: pendapatan per negara ----------
if berhasil["pendapatan_per_negara"]:
    df = pd.read_csv(f"{TABEL}/pendapatan_per_negara.csv")
    df["pendapatan"] = df["pendapatan"].round(2)
    total = df["pendapatan"].sum()
    df["pangsa_persen"] = (df["pendapatan"] / total * 100).round(2)
    df["pendapatan_per_pelanggan"] = (df["pendapatan"] / df["jumlah_pelanggan"]).round(2)
    df = df.sort_values("pendapatan", ascending=False)
    tulis(df, "pendapatan_per_negara")

    uk = df[df["Country"] == "United Kingdom"].iloc[0]
    lain = df[df["Country"] != "United Kingdom"].head(9).sort_values("pendapatan")

    fig, (a1, a2) = plt.subplots(
        1, 2, figsize=(10.5, 4.2), gridspec_kw={"width_ratios": [0.75, 2.6]})

    a1.barh(["United Kingdom"], [uk["pendapatan"] / 1e6], color="#2f6f9f", height=0.45)
    a1.text(uk["pendapatan"] / 1e6, 0,
            f" {idn(uk['pendapatan'] / 1e6, 2)} jt\n ({idn(uk['pangsa_persen'], 1)}% dari total)",
            va="center", fontsize=8)
    a1.set_xlim(0, uk["pendapatan"] / 1e6 * 1.3)
    a1.set_ylim(-0.5, 0.5)
    a1.set_xlabel("juta GBP")
    a1.xaxis.set_major_formatter(fmt_id(0))
    a1.set_title("United Kingdom", fontsize=9)

    a2.barh(lain["Country"], lain["pendapatan"] / 1e6, color="#2f6f9f")
    for y, (v, n, pp) in enumerate(zip(lain["pendapatan"] / 1e6,
                                      lain["jumlah_pelanggan"],
                                      lain["pendapatan_per_pelanggan"])):
        a2.text(v, y, f" {idn(v, 2)} jt · {idn(n)} pel. · £{idn(pp)}/pel.",
                va="center", fontsize=7)
    a2.set_xlim(0, lain["pendapatan"].max() / 1e6 * 2.1)
    a2.set_xlabel("juta GBP")
    a2.xaxis.set_major_formatter(fmt_id(1))
    a2.set_title("9 negara berikutnya (skala diperbesar)", fontsize=9)

    fig.suptitle("Pendapatan per Negara tanpa Pembatalan "
                 f"(UK = {idn(uk['pangsa_persen'], 1)}% dari total)", fontsize=10)
    fig.tight_layout(rect=[0, 0.06, 1, 0.94])
    fig.text(0.01, 0.01,
             "EIRE: £0,62 jt dari hanya 5 pelanggan — pesanan grosir, bukan pasar ritel. "
             "Karena itu pendapatan per pelanggan ikut ditampilkan.",
             fontsize=7, style="italic")
    simpan(fig, "01_pendapatan_per_negara")

# ---------- 3. Grafik: tren bulanan ----------
if berhasil["tren_bulanan"]:
    df = pd.read_csv(f"{TABEL}/tren_bulanan.csv")
    partial = df["bulan"].isin(["2009-12", "2010-12", "2011-12"])
    df["lengkap"] = np.where(partial, "tidak", "ya")
    df["pendapatan"] = df["pendapatan"].round(2)
    tulis(df, "tren_bulanan")

    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.plot(df["bulan"], df["pendapatan"] / 1e6, marker="o", ms=3.5,
            color="#b04a42", lw=1.6)
    ax.scatter(df.loc[partial, "bulan"], df.loc[partial, "pendapatan"] / 1e6,
               color="white", edgecolor="#b04a42", s=55, zorder=3,
               label="Desember tidak lengkap (tutup 24 Des; 2011 berhenti 9 Des)")
    ax.set_ylim(0, df["pendapatan"].max() / 1e6 * 1.15)
    ax.yaxis.set_major_formatter(fmt_id(1))
    ax.set_ylabel("Pendapatan (juta GBP)")
    ax.set_title("Tren Pendapatan Bulanan, Des 2009 – Des 2011")
    ax.legend(fontsize=7.5, loc="upper left")
    ax.tick_params(axis="x", rotation=90)
    fig.text(0.01, -0.06,
             "Puncak penjualan selalu jatuh di November (musim gifting), dan penurunan "
             "Desember sebagian karena data hanya sampai 23 Des.",
             fontsize=7, style="italic")
    simpan(fig, "02_tren_bulanan")

# ---------- 4. Grafik: produk terlaris (unit vs pendapatan) ----------
if berhasil["produk_terlaris"]:
    df = pd.read_csv(f"{TABEL}/produk_terlaris.csv")
    df["peringkat_unit"] = df["total_terjual"].rank(ascending=False, method="min").astype(int)
    df["pangsa_pendapatan_persen"] = (df["pendapatan"] / df["pendapatan"].sum() * 100).round(2)
    tulis(df, "produk_terlaris")

    top = df.head(10).sort_values("total_terjual")
    label = [textwrap.fill(str(d), 30) for d in top["deskripsi"].fillna(top["StockCode"])]
    sorot = [("PAPER CRAFT" in str(d)) for d in top["deskripsi"]]
    warna_unit = ["#c9742f" if s else "#4a8a5c" for s in sorot]
    warna_uang = ["#c9742f" if s else "#8a6d3b" for s in sorot]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    a1.barh(label, top["total_terjual"] / 1000, color=warna_unit)
    a1.set_xlabel("Unit terjual (ribu)")
    a1.xaxis.set_major_formatter(fmt_id(0))
    a1.set_title("Peringkat berdasarkan unit", fontsize=9)

    a2.barh(label, top["pendapatan"] / 1000, color=warna_uang)
    a2.set_xlabel("Pendapatan (£ ribu)")
    a2.xaxis.set_major_formatter(fmt_id(0))
    a2.set_title("Pendapatan produk yang sama", fontsize=9)
    for y, v in enumerate(top["pendapatan"] / 1000):
        a2.text(v, y, f" {idn(v)}", va="center", fontsize=7)
    a2.set_xlim(0, top["pendapatan"].max() / 1000 * 1.25)
    a2.tick_params(axis="y", labelleft=False)

    fig.suptitle("10 Produk Terlaris: Unit Tinggi Belum Tentu Pendapatan Tinggi", fontsize=10)
    fig.legend(handles=[Patch(color="#c9742f", label="PAPER CRAFT, LITTLE BIRDIE — 80.995 unit dari satu pesanan borongan")],
               loc="lower left", fontsize=7, frameon=False)
    fig.tight_layout(rect=[0, 0.05, 1, 0.94])
    simpan(fig, "03_produk_terlaris")

# ---------- 5. Grafik: distribusi frekuensi ----------
if berhasil["distribusi_frekuensi"]:
    urutan = ["1 kali", "2-3 kali", "4-6 kali", "7-12 kali", "lebih dari 12 kali"]
    df = pd.read_csv(f"{TABEL}/distribusi_frekuensi.csv")
    df["kelompok"] = pd.Categorical(df["kelompok"], categories=urutan, ordered=True)
    df = df.sort_values("kelompok")
    total = df["jumlah_pelanggan"].sum()
    df["persen"] = (df["jumlah_pelanggan"] / total * 100).round(2)
    tulis(df, "distribusi_frekuensi")

    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    bars = ax.bar(df["kelompok"].astype(str), df["jumlah_pelanggan"], color="#7a5ea8")
    for b, v, p in zip(bars, df["jumlah_pelanggan"], df["persen"]):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{idn(v)}\n({idn(p, 1)}%)",
                ha="center", va="bottom", fontsize=7.5)
    ax.set_ylabel("Jumlah pelanggan")
    ax.yaxis.set_major_formatter(fmt_id(0))
    ax.set_ylim(0, df["jumlah_pelanggan"].max() * 1.2)
    ax.set_title("Distribusi Frekuensi Pembelian per Pelanggan\n"
                 f"seluruh periode 2009-12 – 2011-12 · {idn(total)} pelanggan dengan ≥1 pembelian",
                 fontsize=9.5)
    simpan(fig, "04_distribusi_frekuensi")

# ---------- 6. Grafik: eksperimen skala ----------
if berhasil["eksperimen_skala"]:
    ada_std = False
    if berhasil.get("eksperimen_seed"):
        per = pd.read_csv(f"{TABEL}/eksperimen_seed.csv")
        agg = per.groupby("fraksi").agg(
            n_seed=("seed", "size"),
            n_latih=("n_latih", "mean"), n_uji=("n_uji", "mean"),
            detik_latih=("detik_latih", "mean"), detik_std=("detik_latih", "std"),
            akurasi=("akurasi", "mean"), akurasi_std=("akurasi", "std"),
            presisi=("presisi", "mean"), presisi_std=("presisi", "std"),
            recall=("recall", "mean"), recall_std=("recall", "std"),
            f1=("f1", "mean"), f1_std=("f1", "std"),
            auc=("auc", "mean"), auc_std=("auc", "std"),
        ).reset_index()
        for k in ("n_seed", "n_latih", "n_uji"):
            agg[k] = np.floor(agg[k]).astype(int)
        lama = pd.read_csv(f"{TABEL}/eksperimen_skala.csv")
        print("\nselisih mean lama vs baru:")
        for k in ("akurasi", "f1", "auc"):
            d = (agg[k].values - lama[k].values)
            print(f"  {k:8s} maks |selisih| = {abs(d).max():.6f}")
        tulis(agg, "eksperimen_skala", desimal=4)
        df = agg
        ada_std = True
    else:
        df = pd.read_csv(f"{TABEL}/eksperimen_skala.csv")
    df = df.sort_values("fraksi")
    x = df["fraksi"] * 100

    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    for kol, warna, tanda, nama in (("auc", "#2f6f9f", "o", "AUC"),
                                    ("f1", "#4a8a5c", "s", "F1"),
                                    ("akurasi", "#b04a42", "^", "Akurasi")):
        yerr = df[f"{kol}_std"] if ada_std and f"{kol}_std" in df else None
        ax.errorbar(x, df[kol], yerr=yerr, marker=tanda, color=warna, lw=1.8,
                    ms=5, capsize=3, label=nama)
    for xi, v in zip(x, df["auc"]):
        ax.annotate(idn(v, 3), (xi, v), textcoords="offset points",
                    xytext=(0, 10), ha="center", fontsize=7.5)
    ax.set_xlabel("Persentase data pelanggan (%)")
    ax.set_ylabel("Nilai metrik")
    ax.yaxis.set_major_formatter(fmt_id(1))
    ax.set_xticks(x)
    ax.set_xticklabels([f"{v:.0f}%" for v in x])
    ax.set_xlim(x.min() - 8, x.max() + 8)
    ax.set_ylim(0, 0.9)
    ax.legend(fontsize=8, loc="lower right")
    judul = "Pengaruh Skala Data terhadap Performa (rata-rata 3 seed"
    judul += ", batang = simpangan baku)" if ada_std else ")"
    ax.set_title(judul, fontsize=9.5)
    fig.text(0.01, -0.02,
             "Catatan: split di sini memakai seed per-eksperimen, sehingga n latih/uji "
             "sedikit berbeda dari model utama (4.258/1.020).",
             fontsize=7, style="italic")
    simpan(fig, "05_eksperimen_skala")

# ---------- 7. Grafik: sebaran probabilitas churn ----------
if berhasil["prediksi"]:
    df = pd.read_csv(f"{TABEL}/prediksi.csv")
    df = df[df["label"].isin([0.0, 1.0])]
    n0 = int((df["label"] == 0).sum())
    n1 = int((df["label"] == 1).sum())
    fig, ax = plt.subplots(figsize=(7, 3.9))
    ax.hist([df.loc[df["label"] == 0, "prob_churn"],
             df.loc[df["label"] == 1, "prob_churn"]],
            bins=25, density=True, color=["#4a8a5c", "#b04a42"],
            label=[f"tetap (label 0, n={n0})", f"churn (label 1, n={n1})"])
    ax.axvline(0.5, color="black", ls="--", lw=1, label="ambang 0,5")
    ax.set_xlabel("Probabilitas churn hasil model")
    ax.set_ylabel("Kepadatan")
    ax.xaxis.set_major_formatter(fmt_id(1))
    ax.yaxis.set_major_formatter(fmt_id(1))
    ax.set_title(f"Sebaran Probabilitas Churn pada Data Uji ({idn(n0 + n1)} pelanggan)",
                 fontsize=9.5)
    ax.legend(fontsize=8)
    simpan(fig, "06_sebaran_probabilitas")

# ---------- 8. Grafik: feature importance ----------
if berhasil.get("feature_importance"):
    df = pd.read_csv(f"{TABEL}/feature_importance.csv")
    df = df.sort_values("importance")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(df["fitur"], df["importance"], color="#2f6f9f")
    for y, v in enumerate(df["importance"]):
        ax.text(v, y, f" {idn(v, 3)}", va="center", fontsize=7.5)
    ax.set_xlim(0, df["importance"].max() * 1.2)
    ax.xaxis.set_major_formatter(fmt_id(2))
    ax.set_xlabel("Kontribusi relatif (jumlah = 1,0)")
    ax.set_title("Feature Importance GBT — Fitur Mana yang Paling Dipakai Model", fontsize=9.5)
    simpan(fig, "07_feature_importance")

# ---------- 9. Grafik: kurva ROC ----------
if berhasil["prediksi"]:
    g = pd.read_csv(f"{TABEL}/prediksi.csv")
    kurva = [("GBT", g["label"], g["prob_churn"], "#2f6f9f")]
    if berhasil.get("prediksi_svm"):
        s = pd.read_csv(f"{TABEL}/prediksi_svm.csv")
        kurva.append(("LinearSVC", s["label"], s["skor"], "#b04a42"))
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    for nama, y, skor, warna in kurva:
        fpr, tpr = roc_curve(y, skor)
        ax.plot(fpr, tpr, color=warna, lw=1.8,
                label=f"{nama} (AUC = {idn(auc_roc(y, skor), 4)})")
    ax.plot([0, 1], [0, 1], ls=":", color="grey", lw=1, label="tebak acak (0,5)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.xaxis.set_major_formatter(fmt_id(1))
    ax.yaxis.set_major_formatter(fmt_id(1))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_title("Kurva ROC pada Data Uji", fontsize=9.5)
    ax.legend(fontsize=8, loc="lower right")
    simpan(fig, "08_roc")

# ---------- 10. Grafik + tabel: confusion matrix & perbandingan model ----------
if berhasil["prediksi"]:
    g = pd.read_csv(f"{TABEL}/prediksi.csv")
    daftar = [("GBT (ambang 0,50)", g["label"], g["prediction"], g["prob_churn"])]
    if berhasil.get("prediksi_svm"):
        s = pd.read_csv(f"{TABEL}/prediksi_svm.csv")
        daftar.append(("LinearSVC (ambang 0,00)", s["label"], s["prediction"], s["skor"]))
    daftar.append(("Baseline mayoritas (semua 0)", g["label"],
                   np.zeros(len(g)), np.zeros(len(g))))

    baris = []
    for nama, y, pred, skor in daftar:
        m = metrik(y, pred, skor)
        baris.append({"model": nama, **m})
    tabel = pd.DataFrame(baris)[["model", "tp", "fp", "fn", "tn",
                                 "akurasi", "presisi", "recall", "f1", "auc"]]
    tulis(tabel, "perbandingan_model", desimal=4)

    fig, axes = plt.subplots(1, len(daftar) - 1, figsize=(8.4, 3.6))
    for ax, (nama, y, pred, skor) in zip(np.atleast_1d(axes), daftar[:-1]):
        m = metrik(y, pred, skor)
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, idn(cm[i, j]),
                        ha="center", va="center", fontsize=11,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], ["prediksi 0", "prediksi 1"])
        ax.set_yticks([0, 1], ["label 0", "label 1"])
        ax.set_title(f"{nama}\nF1 = {idn(m['f1'] * 100, 2)}%", fontsize=9)
        ax.grid(False)
    simpan(fig, "09_confusion_matrix")

print("\nSelesai. Periksa docs/tabel dan docs/grafik.")
