// Tahap 5b (Scala, opsional): LinearSVC sebagai pembanding GBT.
// Butuh fungsi evaluasi dari 05_ml_churn.scala di sesi yang sama.
//   :load /opt/project/src/07_svm.scala

import org.apache.spark.ml.feature.{VectorAssembler, StandardScaler}
import org.apache.spark.ml.classification.LinearSVC

val featureCols = Array(
  "recency_days", "frequency", "monetary", "avg_invoice_value",
  "avg_items_per_invoice", "distinct_products", "cancel_ratio",
  "tenure_days", "avg_gap_days")

val data = (new VectorAssembler()
  .setInputCols(featureCols)
  .setOutputCol("features")
  .transform(spark.read.parquet(featuresPath))
  .select("CustomerID", "features", "label"))

val Array(trainSvm, testSvm) = data.randomSplit(Array(trainRatio, 1 - trainRatio), seed)
println(s"SVM latih: ${trainSvm.count()} | uji: ${testSvm.count()}")

// StandardScaler WAJIB untuk SVM: fitur berskala sangat berbeda
// (monetary ribuan vs cancel_ratio 0-0,8). Fit hanya pada data latih.
val scaler = (new StandardScaler()
  .setInputCol("features")
  .setOutputCol("scaled")
  .setWithMean(true)
  .setWithStd(true)
  .fit(trainSvm))

val svm = (new LinearSVC()
  .setLabelCol("label")
  .setFeaturesCol("scaled")
  .setMaxIter(100)
  .setRegParam(0.1)
  .setThreshold(0.0))

val t0 = System.nanoTime()
val svmModel = svm.fit(scaler.transform(trainSvm))
println(f"Waktu latih SVM: ${(System.nanoTime() - t0) / 1e9}%.2f detik")

val predsSvm = svmModel.transform(scaler.transform(testSvm))
evaluasi(predsSvm, "LinearSVC (data uji)")