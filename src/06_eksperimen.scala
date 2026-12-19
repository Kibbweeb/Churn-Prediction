// :load /opt/project/src/06_eksperimen.scala

import org.apache.spark.sql.{DataFrame, functions => F}
import org.apache.spark.ml.feature.VectorAssembler
import org.apache.spark.ml.classification.GBTClassifier
import org.apache.spark.ml.evaluation.BinaryClassificationEvaluator
import spark.implicits._

val featureCols = Array(
  "recency_days", "frequency", "monetary", "avg_invoice_value",
  "avg_items_per_invoice", "distinct_products", "cancel_ratio",
  "tenure_days", "avg_gap_days")

val semua = (new VectorAssembler()
  .setInputCols(featureCols)
  .setOutputCol("features")
  .transform(spark.read.parquet(featuresPath))
  .select("CustomerID", "features", "label")
  .cache())

val nTotal = semua.count()
val berurut = semua.withColumn("_r", F.rand(seed))
println(s"Total pelanggan: $nTotal")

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

val warmModel = (new GBTClassifier().setLabelCol("label").setFeaturesCol("features")
  .setMaxIter(50).setMaxDepth(5).setStepSize(0.1).setSeed(seed))
val warmData = berurut.orderBy("_r").limit(math.round(nTotal * 0.25).toInt).drop("_r")
warmModel.fit(warmData)
println("warm-up selesai, mulai pengukuran")

val hasil = scala.collection.mutable.ArrayBuffer[
  (Double, Long, Long, Double, Double, Double, Double, Double, Double)]()

val seeds = Seq(42L, 7L, 2024L)

for (frac <- scaleFractions) {
  val sub = berurut.orderBy("_r").limit(math.round(nTotal * frac).toInt).drop("_r")

  val hasilSeed = seeds.map { s =>
    val Array(tr, te) = sub.randomSplit(Array(trainRatio, 1 - trainRatio), s)
    val gbt = (new GBTClassifier().setLabelCol("label").setFeaturesCol("features")
      .setMaxIter(50).setMaxDepth(5).setStepSize(0.1).setSeed(s))
    val t0 = System.nanoTime()
    val mdl = gbt.fit(tr)
    val detik = (System.nanoTime() - t0) / 1e9
    val (acc, prec, rec, f1, auc) = metrik(mdl.transform(te))
    Seq(tr.count().toDouble, te.count().toDouble, detik, acc, prec, rec, f1, auc)
  }

  val rerata = hasilSeed.transpose.map(v => v.sum / v.size)

  println(f"$frac%.2f  latih=${rerata(0)}%.0f  uji=${rerata(1)}%.0f  waktu=${rerata(2)}%.2f s  " +
    f"acc=${rerata(3) * 100}%.2f%%  prec=${rerata(4) * 100}%.2f%%  " +
    f"recall=${rerata(5) * 100}%.2f%%  F1=${rerata(6) * 100}%.2f%%  AUC=${rerata(7)}%.4f")

  hasil += ((frac, rerata(0).toLong, rerata(1).toLong, rerata(2),
    rerata(3), rerata(4), rerata(5), rerata(6), rerata(7)))
}

val tabel = (hasil.toDF("fraksi", "n_latih", "n_uji", "detik_latih",
  "akurasi", "presisi", "recall", "f1", "auc").cache())

tabel.show(false)
(tabel.coalesce(1).write.mode("overwrite").option("header", true)
  .csv(s"$hdfsUri/data/online_retail/output/eksperimen_skala"))