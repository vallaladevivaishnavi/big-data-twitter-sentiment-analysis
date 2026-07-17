# Databricks notebook source
#Spark Structured Streaming.
#Spark Structured Streaming is used to process data that is coming continuously

# COMMAND ----------

#Load the existing sentiment table
stream_data = spark.table("sentiment_features")
stream_data.show(5)

# COMMAND ----------

from pyspark.sql.functions import rand

# COMMAND ----------

sample_data = stream_data.orderBy(rand()).limit(100)
sample_data.show(10)

# COMMAND ----------

sample_data.createOrReplaceTempView("stream_tweets")

# COMMAND ----------

#Check the stream data
spark.sql("""
SELECT sentiment, tweet
FROM stream_tweets
LIMIT 10
""").show(truncate=False)

# COMMAND ----------

sample_data.select("sentiment").distinct().show()

# COMMAND ----------

spark.sql("""
SELECT sentiment,
       COUNT(*) AS total_tweets
FROM stream_tweets
GROUP BY sentiment
ORDER BY sentiment
""").show()

# COMMAND ----------

#converting 4 to 1
spark.sql("""
SELECT
    CASE
        WHEN sentiment = 4 THEN 1
        ELSE 0
    END AS sentiment,
    COUNT(*) AS total_tweets
FROM stream_tweets
GROUP BY sentiment
ORDER BY sentiment
""").show()

# COMMAND ----------

# MAGIC %md
# MAGIC Conclusion
# MAGIC
# MAGIC Loaded processed tweet data.
# MAGIC
# MAGIC Simulated streaming using random samples.
# MAGIC
# MAGIC
# MAGIC Created a temporary streaming table.
# MAGIC
# MAGIC
# MAGIC Verified sentiment values.
# MAGIC
# MAGIC
# MAGIC Converted labels from 4 to 1.
# MAGIC
# MAGIC
# MAGIC Calculated positive and negative tweet counts.