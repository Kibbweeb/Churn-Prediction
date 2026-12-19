val df = spark.read.parquet("hdfs:///data/online_retail/clean")

df.show(10, false)   // 10 baris pertama, tanpa dipotong
df.printSchema()     // struktur kolom
println(df.count())  // jumlah baris