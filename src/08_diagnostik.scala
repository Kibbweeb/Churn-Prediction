// Tahap 8 (Scala): diagnostik model.
//   - feature importance GBT  -> output/feature_importance
//   - prediksi LinearSVC      -> output/prediksi_svm
//   - hasil per seed 06       -> output/eksperimen_seed (untuk mean & std)
//   :load /opt/project/src/Config.scala
//   :load /opt/project/src/08_diagnostik.scala
// Bisa juga dijalankan batch (tanpa REPL):
//   spark-shell --master local[2] -i /opt/project/src/Config.scala \
//     -i /opt/project/src/08_diagnostik.scala
// PENTING: rantai .method multi-baris WAJIB dibungkus (...) agar spark-shell
// tidak memotong ekspresi di akhir baris.

import org.apache.spark.sql.{DataFrame, functions => F}
import org.apache.spark.ml.feature.{VectorAssembler, StandardScaler}
import org.apache.spark.ml.classification.{GBTClassifier, LinearSVC}
import org.apache.spark.ml.evaluation.BinaryClassificationEvaluator
import org.apache.spark.ml.linalg.Vector
import spark.implicits._

val outPath = s"$hdfsUri/data/online_retail/output"

val featureCols = Array(
  "recency_days", "frequency", "monetary", "avg_invoice_value",
  "avg_items_per_invoice", "distinct_products", "cancel_ratio",
  "tenure_days", "avg_gap_days")

val data = (new VectorAssembler()
  .setInputCols(featureCols)
  .setOutputCol("features")
  .transform(spark.read.parquet(featuresPath))
  .select("CustomerID", "features", "label")
  .cache())

println(s"Total pelanggan: ${data.count()}")

// Split identik dengan 05: seed dan rasio sama -> 4.258 / 1.020.
val Array(train, test) = data.randomSplit(Array(trainRatio, 1 - trainRatio), seed)
println(s"Latih: ${train.count()} | Uji: ${test.count()}")

// ---------- 1. GBT + feature importance ----------
val gbt = (new GBTClassifier()
  .setLabelCol("label")
  .setFeaturesCol("features")
  .setMaxIter(50)
  .setMaxDepth(5)
  .setStepSize(0.1)
  .setSeed(seed))

val model = gbt.fit(train)

val importance = (featureCols.zip(model.featureImportances.toArray)
  .map { case (nama, nilai) => (nama, nilai) }
  .toSeq
  .toDF("fitur", "importance")
  .orderBy(F.desc("importance")))

println("=== FEATURE IMPORTANCE (GBT) ===")
importance.show(false)

(importance.coalesce(1).write.mode("overwrite").option("header", true)
  .csv(s"$outPath/feature_importance"))

// ---------- 2. Prediksi LinearSVC (untuk kurva ROC pembanding) ----------
val scaler = (new StandardScaler()
  .setInputCol("features")
  .setOutputCol("scaled")
  .setWithMean(true)
  .setWithStd(true)
  .fit(train))

val svm = (new LinearSVC()
  .setLabelCol("label")
  .setFeaturesCol("scaled")
  .setMaxIter(100)
  .setRegParam(0.1)
  .setThreshold(0.0))

val svmModel = svm.fit(scaler.transform(train))
val skorKelas1 = F.udf((v: Vector) => v(1))

val predSvm = (svmModel.transform(scaler.transform(test))
  .withColumn("skor", skorKelas1(F.col("rawPrediction")))
  .select("CustomerID", "label", "prediction", "skor"))

println("=== LINEAR SVC (data uji) ===")
predSvm.show(5, false)

(predSvm.coalesce(1).write.mode("overwrite").option("header", true)
  .csv(s"$outPath/prediksi_svm"))

// ---------- 3. Eksperimen skala per seed ----------
// Logika sama dengan 06, tetapi hasil tiap seed disimpan agar mean DAN std
// bisa dihitung. Subset bersarang: satu angka acak tetap per pelanggan.
def metrik(pred: DataFrame): (Double, Double, Double, Double, Double) = {
  var tp = 0L; var tn = 0L; var fp = 0L; var fn = 0L
  pred.groupBy("label", "prediction").count().collect().foreach { r =>
    val l = r.getDouble(0).toInt
    val p = r.getDouble(1).toInt
    val n = r.getLong(2)
    if (l == 1 && p == 1) tp = n
    else if (l == 1) fn = n
    else if (p == 1) fp = n
    else tn = n
  }
  val acc  = (tp + tn).toDouble / (tp + tn + fp + fn)
  val prec = if (tp + fp == 0) 0.0 else tp.toDouble / (tp + fp)
  val rec  = if (tp + fn == 0) 0.0 else tp.toDouble / (tp + fn)
  val f1   = if (prec + rec == 0) 0.0 else 2 * prec * rec / (prec + rec)
  val auc  = new BinaryClassificationEvaluator()
    .setLabelCol("label").setRawPredictionCol("rawPrediction").evaluate(pred)
  (acc, prec, rec, f1, auc)
}

val nTotal = data.count()
val berurut = data.withColumn("_r", F.rand(seed))

val warmData = berurut.orderBy("_r").limit(math.round(nTotal * 0.25).toInt).drop("_r")
(new GBTClassifier().setLabelCol("label").setFeaturesCol("features")
  .setMaxIter(50).setMaxDepth(5).setStepSize(0.1).setSeed(seed)).fit(warmData)
println("warm-up selesai")

val seeds = Seq(42L, 7L, 2024L)
val baris = scala.collection.mutable.ArrayBuffer[
  (Double, Long, Long, Long, Double, Double, Double, Double, Double, Double)]()

for (frac <- scaleFractions) {
  val sub = berurut.orderBy("_r").limit(math.round(nTotal * frac).toInt).drop("_r")
  for (s <- seeds) {
    val Array(tr, te) = sub.randomSplit(Array(trainRatio, 1 - trainRatio), s)
    val g = (new GBTClassifier().setLabelCol("label").setFeaturesCol("features")
      .setMaxIter(50).setMaxDepth(5).setStepSize(0.1).setSeed(s))
    val t0 = System.nanoTime()
    val mdl = g.fit(tr)
    val detik = (System.nanoTime() - t0) / 1e9
    val (acc, prec, rec, f1, auc) = metrik(mdl.transform(te))
    baris += ((frac, s, tr.count(), te.count(), detik, acc, prec, rec, f1, auc))
    println(f"frac=$frac%.2f seed=$s%4d  acc=${acc * 100}%.2f%%  F1=${f1 * 100}%.2f%%  AUC=$auc%.4f")
  }
}

val perSeed = (baris.toDF("fraksi", "seed", "n_latih", "n_uji",
  "detik_latih", "akurasi", "presisi", "recall", "f1", "auc"))

(perSeed.coalesce(1).write.mode("overwrite").option("header", true)
  .csv(s"$outPath/eksperimen_seed"))

println("Selesai: feature_importance, prediksi_svm, eksperimen_seed")
