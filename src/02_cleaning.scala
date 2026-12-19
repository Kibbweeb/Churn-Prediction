// Tahap 2 (Scala): pembersihan data dari HDFS -> Parquet di HDFS.
// Jalankan di spark-shell SETELAH Config.scala dimuat:
//   :load /opt/project/src/Config.scala
//   :load /opt/project/src/02_cleaning.scala

import org.apache.spark.sql.functions._
import org.apache.spark.sql.types._

val schema = StructType(Seq(
  StructField("Invoice", StringType, true),
  StructField("StockCode", StringType, true),
  StructField("Description", StringType, true),
  StructField("Quantity", IntegerType, true),
  StructField("InvoiceDate", TimestampType, true),
  StructField("Price", DoubleType, true),
  StructField("Customer ID", IntegerType, true),
  StructField("Country", StringType, true)
))

// Baca data mentah dan samakan nama kolom (hilangkan spasi)
val raw = (spark.read
  .option("header", "true")
  .option("escape", "\"")
  .schema(schema)
  .csv(rawFile)
  .withColumnRenamed("Customer ID", "CustomerID")
  .withColumnRenamed("Price", "UnitPrice"))

val n0 = raw.count()

// 1. Buang baris duplikat persis (termasuk tumpang tindih antar-sheet Des 2010)
val s1 = raw.dropDuplicates()
val n1 = s1.count()

// 2. Buang baris tanpa CustomerID (churn dihitung per pelanggan)
val s2 = s1.filter(col("CustomerID").isNotNull)
val n2 = s2.count()

// 3. Tandai invoice pembatalan (diawali "C"), lalu buang baris tidak valid:
//    harga harus > 0; pembelian harus Quantity > 0; pembatalan harus Quantity < 0
val s3 = s2.withColumn("IsCancel", col("Invoice").startsWith("C"))
val s4 = s3.filter(col("UnitPrice") > 0 && ((col("IsCancel") && col("Quantity") < 0) || (!col("IsCancel") && col("Quantity") > 0)))
val n3 = s4.count()

// 4. Kolom turunan: nilai transaksi per baris
val cleaned = s4.withColumn("TotalAmount", round(col("Quantity") * col("UnitPrice"), 2))

println("=== RINGKASAN PEMBERSIHAN ===")
println(s"Baris mentah                     : $n0")
println(s"Setelah buang duplikat           : $n1  (dibuang ${n0 - n1})")
println(s"Setelah buang CustomerID kosong  : $n2  (dibuang ${n1 - n2})")
println(s"Setelah buang data tidak valid   : $n3  (dibuang ${n2 - n3})")
println(s"Baris pembatalan yang dipertahankan: ${cleaned.filter(col("IsCancel")).count()}")

cleaned.printSchema()
cleaned.show(5, false)

// Simpan ke HDFS sebagai Parquet
cleaned.write.mode("overwrite").parquet(cleanPath)

// Verifikasi: baca ulang dari HDFS
val cek = spark.read.parquet(cleanPath)
println(s"Jumlah baris Parquet di HDFS: ${cek.count()} | pelanggan unik: ${cek.select("CustomerID").distinct().count()}")