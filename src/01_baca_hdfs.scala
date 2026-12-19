// Jalankan di dalam spark-shell:  :load /opt/project/src/01_baca_hdfs.scala
// (objek `spark` sudah tersedia otomatis di spark-shell)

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

val df = spark.read.option("header", "true").option("escape", "\"").schema(schema).csv(rawFile)

println("=== SKEMA ===")
df.printSchema()

println("=== CONTOH DATA ===")
df.show(5, false)

val total = df.count()
println(s"=== JUMLAH BARIS: $total | JUMLAH KOLOM: ${df.columns.length} ===")

println("=== NILAI KOSONG PER KOLOM ===")
df.select(df.columns.map(c => count(when(col(s"`$c`").isNull, c)).alias(c)): _*).show(false)

val dup = total - df.dropDuplicates().count()
println(s"=== BARIS DUPLIKAT (persis sama): $dup ===")

println("=== RINGKASAN ===")
df.agg(min("InvoiceDate").alias("tanggal_awal"), max("InvoiceDate").alias("tanggal_akhir"), countDistinct("Customer ID").alias("pelanggan_unik"), countDistinct("Invoice").alias("invoice_unik")).show(false)