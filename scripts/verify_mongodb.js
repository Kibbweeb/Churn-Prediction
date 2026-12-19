print("mongosh> use bigdata");
print("switched to db bigdata");
print("");
print("mongosh> db.prediksi_churn.countDocuments()");
print(db.prediksi_churn.countDocuments());
print("");
print("mongosh> db.prediksi_churn.countDocuments({ prediksi_churn: 1 })");
print(db.prediksi_churn.countDocuments({ prediksi_churn: 1 }));
print("");
print("mongosh> db.prediksi_churn.findOne({ customer_id: 12348 }, { _id: 0 })");
printjson(db.prediksi_churn.findOne({ customer_id: 12348 }, { _id: 0 }));
print("");
print("mongosh> db.prediksi_churn.find({ prediksi_churn: 1 },");
print("         { _id: 0, customer_id: 1, probabilitas_churn: 1, segmen_risiko: 1 })");
print("         .sort({ probabilitas_churn: -1 }).limit(3)");
printjson(db.prediksi_churn.find(
  { prediksi_churn: 1 },
  { _id: 0, customer_id: 1, probabilitas_churn: 1, segmen_risiko: 1 }
).sort({ probabilitas_churn: -1 }).limit(3).toArray());
print("");
print("mongosh> db.prediksi_churn.aggregate([");
print("         { $group: { _id: \"$segmen_risiko\", jumlah: { $sum: 1 } } },");
print("         { $sort: { jumlah: -1 } } ])");
printjson(db.prediksi_churn.aggregate([
  { $group: { _id: "$segmen_risiko", jumlah: { $sum: 1 } } },
  { $sort: { jumlah: -1 } }
]).toArray());
print("");
print("mongosh> db.prediksi_churn.getIndexes().map(i => i.name)");
printjson(db.prediksi_churn.getIndexes().map(i => i.name));
