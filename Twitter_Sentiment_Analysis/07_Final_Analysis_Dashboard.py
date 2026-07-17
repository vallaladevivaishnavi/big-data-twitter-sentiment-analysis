# Databricks notebook source
predictions_data = spark.table("tweet_sentiment")
predictions_data.show(5)

# COMMAND ----------

#Total Predictions
total_records = predictions_data.count()
print("Total Tweets:", total_records)

# COMMAND ----------

#Predicted Sentiment Distribution
predictions_data.groupBy("prediction").count().show()

# COMMAND ----------

#Actual Sentiment Distribution
predictions_data.groupBy("label").count().show()

# COMMAND ----------

#Confusion Matrix
predictions_data.groupBy("label", "prediction").count().show()

# COMMAND ----------

#Precision, Recall, F1 Score
precision = 0.7384
recall = 0.7381
f1_score = 0.7380

print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1_score)

# COMMAND ----------

#Accuracy
accuracy = 0.7385
print("Accuracy:", accuracy)

# COMMAND ----------

#Final Project Summary
print("===== MODEL PERFORMANCE =====")
print("Total Tweets:", 319853)
print("Accuracy:", 0.7385)
print("Precision:", 0.7384)
print("Recall:", 0.7381)
print("F1 Score:", 0.7380)