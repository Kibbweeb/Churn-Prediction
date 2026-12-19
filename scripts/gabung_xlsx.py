import pandas as pd

SUMBER = "data/online_retail_II.xlsx"        # sesuaikan lokasi file .xlsx
TUJUAN = "data/online_retail_II.csv"

# sheet_name=None -> baca semua sheet sekaligus
sheets = pd.read_excel(SUMBER, sheet_name=None, engine="openpyxl")
for nama, df in sheets.items():
    print(nama, df.shape)

df = pd.concat(sheets.values(), ignore_index=True)

# Samakan tipe kolom yang campuran
df["Invoice"] = df["Invoice"].astype(str)
df["StockCode"] = df["StockCode"].astype(str)
df["Customer ID"] = df["Customer ID"].astype("Int64")   # hindari 13085.0

print("Total baris:", len(df))
print(df.dtypes)
print("Rentang tanggal:", df["InvoiceDate"].min(), "-", df["InvoiceDate"].max())
print("Customer ID kosong:", df["Customer ID"].isna().sum())

df.to_csv(TUJUAN, index=False, encoding="utf-8")