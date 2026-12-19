// Tahap 3 (Scala): analisis data dengan Spark SQL dan DataFrame API (minimal 3 analisis).
// Jalankan di spark-shell setelah Config.scala dimuat:
//   :load /opt/project/src/Config.scala
//   :load /opt/project/src/03_analisis.scala

import org.apache.spark.sql.DataFrame
import org.apache.spark.sql.functions._

// Baca data bersih dari HDFS (hasil tahap 2)
val clean = spark.read.parquet(cleanPath)
clean.createOrReplaceTempView("retail")

// Analisis penjualan memakai pembelian saja (invoice pembatalan dikecualikan)
val buy = clean.filter(!col("IsCancel"))

// Hasil ringkas disimpan ke HDFS sebagai CSV kecil (untuk grafik dan artikel)
val outputPath = s"$hdfsUri/data/online_retail/output/analisis"
def simpan(df: DataFrame, nama: String): Unit = {
  df.coalesce(1).write.mode("overwrite").option("header", "true").csv(s"$outputPath/$nama")
}

// ---------- Analisis 1 (DataFrame API): pendapatan per negara ----------
println("=== ANALISIS 1: PENDAPATAN PER NEGARA (10 TERATAS) ===")
val perNegara = (buy.groupBy("Country")
  .agg(round(sum("TotalAmount"), 2).alias("pendapatan"),
       countDistinct("Invoice").alias("jumlah_invoice"),
       countDistinct("CustomerID").alias("jumlah_pelanggan"))
  .orderBy(desc("pendapatan")))
perNegara.show(10, false)
simpan(perNegara, "pendapatan_per_negara")

// ---------- Analisis 2 (Spark SQL): tren penjualan per bulan ----------
println("=== ANALISIS 2: TREN PENJUALAN PER BULAN ===")
val perBulan = spark.sql("""
  SELECT date_format(InvoiceDate, 'yyyy-MM') AS bulan,
         ROUND(SUM(TotalAmount), 2)          AS pendapatan,
         COUNT(DISTINCT Invoice)             AS jumlah_invoice,
         COUNT(DISTINCT CustomerID)          AS pelanggan_aktif
  FROM retail
  WHERE IsCancel = false
  GROUP BY date_format(InvoiceDate, 'yyyy-MM')
  ORDER BY bulan
""")
perBulan.show(30, false)
simpan(perBulan, "tren_bulanan")

// ---------- Analisis 3 (DataFrame API): produk terlaris ----------
// Hanya kode produk berawalan 5 digit (menyaring POST, M, BANK CHARGES, dll.)
println("=== ANALISIS 3: 10 PRODUK TERLARIS (BERDASARKAN JUMLAH TERJUAL) ===")
val topProduk = (buy.filter(col("StockCode").rlike("^[0-9]{5}"))
  .groupBy("StockCode")
  .agg(first("Description").alias("deskripsi"),
       sum("Quantity").alias("total_terjual"),
       round(sum("TotalAmount"), 2).alias("pendapatan"))
  .orderBy(desc("total_terjual")))
topProduk.show(10, false)
simpan(topProduk.limit(50), "produk_terlaris")

// ---------- Analisis 4 (DataFrame API): distribusi frekuensi pembelian pelanggan ----------
println("=== ANALISIS 4: DISTRIBUSI FREKUENSI PEMBELIAN PELANGGAN ===")
val frekuensi = (buy.groupBy("CustomerID")
  .agg(countDistinct("Invoice").alias("jumlah_invoice"))
  .withColumn("kelompok",
    when(col("jumlah_invoice") === 1, "1 kali")
      .when(col("jumlah_invoice") <= 3, "2-3 kali")
      .when(col("jumlah_invoice") <= 6, "4-6 kali")
      .when(col("jumlah_invoice") <= 12, "7-12 kali")
      .otherwise("lebih dari 12 kali"))
  .groupBy("kelompok")
  .agg(count("*").alias("jumlah_pelanggan"))
  .orderBy(desc("jumlah_pelanggan")))
frekuensi.show(false)
simpan(frekuensi, "distribusi_frekuensi")