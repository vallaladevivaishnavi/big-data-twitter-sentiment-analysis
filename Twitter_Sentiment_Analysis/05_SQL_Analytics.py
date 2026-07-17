# Databricks notebook source
#Import SQL Functions
from pyspark.sql.functions import col

# COMMAND ----------

spark.sql("""
SELECT label,prediction
FROM tweet_sentiment
LIMIT 10
""").show()

# COMMAND ----------

#Count all predictions
spark.sql("""
SELECT prediction,
       COUNT(*) AS total
FROM tweet_sentiment
GROUP BY prediction
""").show()

# COMMAND ----------

#Actual vs Predicted Analysis
spark.sql("""
SELECT label,
       prediction,
       COUNT(*) AS total
FROM tweet_sentiment
GROUP BY label, prediction
ORDER BY label, prediction
""").show()


# COMMAND ----------

# MAGIC %md
# MAGIC This will give us:
# MAGIC
# MAGIC label = 0, prediction = 0 → Correct Negative
# MAGIC
# MAGIC label = 0, prediction = 1 → Wrong Positive
# MAGIC
# MAGIC label = 1, prediction = 0 → Wrong Negative
# MAGIC
# MAGIC label = 1, prediction = 1 → Correct Positive
# MAGIC
# MAGIC
# MAGIC This is basically the SQL version of the confusion matrix.

# COMMAND ----------

# MAGIC %md
# MAGIC SQL Analytics Summary
# MAGIC
# MAGIC • Created the tweet_sentiment table.
# MAGIC
# MAGIC • Performed SQL analysis on prediction results.
# MAGIC
# MAGIC • Counted positive and negative predictions.
# MAGIC
# MAGIC • Compared actual labels and predicted labels.
# MAGIC
# MAGIC
# MAGIC • Analyzed model performance using SQL.
# MAGIC
# MAGIC
# MAGIC The sentiment analysis model successfully classified positive and negative tweets using PySpark and Spark SQL.

# COMMAND ----------

