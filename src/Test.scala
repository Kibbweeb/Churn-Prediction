import org.apache.spark.sql.functions._
import org.apache.spark.ml.linalg.Vector

// Kelas positif = 1 (churn). Di Spark, rawPrediction/probability selalu
// berurutan [skor kelas 0, skor kelas 1], jadi ambil indeks 1.
val prob1 = udf((v: Vector) => v(1))

val skorGbt = (preds.withColumn("skor", prob1(col("probability")))
  .select("label", "skor").collect())

val skorSvm = (predsSvm.withColumn("skor", prob1(col("rawPrediction")))
  .select("label", "skor").collect())

def sapu(nama: String, data: Array[org.apache.spark.sql.Row], ambang: Seq[Double]): Unit = {
  println(s"=== $nama ===")
  ambang.foreach { th =>
    var tp = 0; var fp = 0; var fn = 0; var tn = 0
    data.foreach { r =>
      val l = r.getDouble(0).toInt
      val p = if (r.getDouble(1) >= th) 1 else 0
      if (l == 1 && p == 1) tp += 1
      else if (l == 0 && p == 1) fp += 1
      else if (l == 1 && p == 0) fn += 1
      else tn += 1
    }
    val prec = if (tp + fp == 0) 0.0 else tp.toDouble / (tp + fp)
    val rec  = if (tp + fn == 0) 0.0 else tp.toDouble / (tp + fn)
    val f1   = if (prec + rec == 0) 0.0 else 2 * prec * rec / (prec + rec)
    println(f"th=$th%5.2f  prec=${prec * 100}%6.2f%%  recall=${rec * 100}%6.2f%%  F1=${f1 * 100}%6.2f%%  (tp=$tp fp=$fp fn=$fn tn=$tn)")
  }
}

sapu("GBT (probabilitas kelas churn)", skorGbt, Seq(0.3, 0.4, 0.5, 0.6, 0.7))
sapu("LinearSVC (margin kelas churn)", skorSvm, Seq(-1.0, -0.5, 0.0, 0.5, 1.0))