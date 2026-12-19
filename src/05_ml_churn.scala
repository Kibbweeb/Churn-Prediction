// :load /opt/project/src/05_ml_churn.scala

import org.apache.spark.sql.functions._
import org.apache.spark.ml.feature.VectorAssembler
import org.apache.spark.ml.classification.GBTClassifier
import org.apache.spark.ml.evaluation.BinaryClassificationEvaluator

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

println(s"Total pelanggan: ${data.count()} | churn: ${data.filter($"label" === 1.0).count()}")

val Array(train, test) = data.randomSplit(Array(trainRatio, 1 - trainRatio), seed)
println(s"Latih: ${train.count()} | Uji: ${test.count()}")

val gbt = (new GBTClassifier()
  .setLabelCol("label")
  .setFeaturesCol("features")
  .setMaxIter(50)
  .setMaxDepth(5)
  .setStepSize(0.1)
  .setSeed(seed))

val t0 = System.nanoTime()
val model = gbt.fit(train)
val detikLatih = (System.nanoTime() - t0) / 1e9
val preds = model.transform(test)

def evaluasi(pred: org.apache.spark.sql.DataFrame, nama: String): Unit = {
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
  println(
    f"""=== $nama ===
       |                      prediksi=0  prediksi=1
       |  aktual=0 (tetap)    $tn%11d $fp%11d
       |  aktual=1 (churn)    $fn%11d $tp%11d
       |  Accuracy=${acc * 100}%.2f%%  Precision=${prec * 100}%.2f%%  Recall=${rec * 100}%.2f%%  F1=${f1 * 100}%.2f%%  AUC=$auc%.4f""".stripMargin)
}

evaluasi(preds, "GBTClassifier (data uji)")
println(f"Waktu latih: $detikLatih%.2f detik")

println("=== FEATURE IMPORTANCE ===")
(model.featureImportances.toArray.zip(featureCols)
  .sortBy(-_._1).foreach { case (v, nm) => println(f"$nm%-22s $v%.4f") })

import org.apache.spark.ml.linalg.Vector

val probChurn = udf((v: Vector) => v(1))
val keluaran = (preds
  .withColumn("prob_churn", round(probChurn(col("probability")), 4))
  .select("CustomerID", "label", "prediction", "prob_churn"))

keluaran.write.mode("overwrite").option("header", true).csv(s"$hdfsUri/data/online_retail/output/prediksi")
keluaran.show(10, false)