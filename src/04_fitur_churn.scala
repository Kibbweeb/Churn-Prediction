// Tahap 4 (Scala): bangun fitur churn per pelanggan dari Parquet bersih di HDFS.
//   :load /opt/project/src/Config.scala
//   :load /opt/project/src/04_fitur_churn.scala
// PENTING: rantai .method multi-baris WAJIB dibungkus (...) agar spark-shell
// tidak memotong ekspresi di akhir baris.

import org.apache.spark.sql.functions._

val clean = spark.read.parquet(cleanPath)

val cutoff    = to_date(lit(cutoffDate))
val targetEnd = date_add(cutoff, targetDays)   // eksklusif

val obs = clean.filter(col("InvoiceDate") < cutoff)
val tgt = clean.filter(col("InvoiceDate") >= cutoff && col("InvoiceDate") < targetEnd)

val obsBuy    = obs.filter(!col("IsCancel"))
val obsCancel = obs.filter(col("IsCancel"))

val buyAgg = obsBuy.groupBy("CustomerID").agg(
  max("InvoiceDate").alias("last_purchase"),
  min("InvoiceDate").alias("first_purchase"),
  countDistinct("Invoice").alias("frequency"),
  round(sum("TotalAmount"), 2).alias("monetary"),
  sum("Quantity").alias("total_items"),
  countDistinct("StockCode").alias("distinct_products")
)

val cancelAgg = obsCancel.groupBy("CustomerID").agg(countDistinct("Invoice").alias("cancel_invoices"))

val base = (buyAgg
  .join(cancelAgg, Seq("CustomerID"), "left")
  .withColumn("cancel_invoices", coalesce(col("cancel_invoices"), lit(0)))
  .withColumn("recency_days", datediff(cutoff, col("last_purchase")))
  .withColumn("tenure_days", datediff(col("last_purchase"), col("first_purchase")))
  .withColumn("avg_invoice_value", round(col("monetary") / col("frequency"), 2))
  .withColumn("avg_items_per_invoice", round(col("total_items") / col("frequency"), 2))
  .withColumn("cancel_ratio",
    round(col("cancel_invoices") / (col("frequency") + col("cancel_invoices")), 3))
  .withColumn("avg_gap_days",
    when(col("frequency") > 1, round(col("tenure_days") / (col("frequency") - 1), 1))
      .otherwise(col("tenure_days").cast("double"))))

val active = tgt.filter(!col("IsCancel")).select("CustomerID").distinct().withColumn("_aktif", lit(1))

val features = (base
  .join(active, Seq("CustomerID"), "left")
  .withColumn("label", when(col("_aktif").isNull, 1.0).otherwise(0.0))
  .drop("_aktif", "last_purchase", "first_purchase"))

val nCust = features.count()

println("=== DISTRIBUSI LABEL ===")
(features.groupBy("label").count()
  .withColumn("persen", round(col("count") * 100.0 / nCust, 2))
  .orderBy("label")
  .show(false))

println("=== RINGKASAN FITUR ===")
features.select("recency_days", "frequency", "monetary", "avg_invoice_value",
  "avg_items_per_invoice", "distinct_products", "cancel_ratio",
  "tenure_days", "avg_gap_days").describe().show(false)

features.write.mode("overwrite").parquet(featuresPath)
println(s"Fitur tersimpan: $featuresPath | pelanggan: $nCust")