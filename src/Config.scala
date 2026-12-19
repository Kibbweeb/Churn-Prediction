val hdfsUri = "hdfs://namenode:8020"
val rawFile = s"$hdfsUri/data/online_retail/raw/online_retail_II.csv"
val cleanPath = s"$hdfsUri/data/online_retail/clean"
val featuresPath = s"$hdfsUri/data/online_retail/features"

val seed = 42L
val cutoffDate = "2011-09-09"
val targetDays = 90
val trainRatio = 0.8
val scaleFractions = Seq(0.25, 0.5, 1.0)