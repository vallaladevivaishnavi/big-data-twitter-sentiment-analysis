# Databricks notebook source
columns = [
    "sentiment",
    "tweet_id",
    "date",
    "query",
    "username",
    "tweet"
]

# COMMAND ----------

df = spark.read.csv(
    "/Volumes/workspace/default/dataset/training.1600000.processed.noemoticon.csv"
)

df = df.toDF(*columns)


# COMMAND ----------

#Check for Null Values
from pyspark.sql.functions import col, sum

df.select(
    [sum(col(c).isNull().cast("int")).alias(c)
     for c in df.columns]
).show()

# COMMAND ----------

No. During the preprocessing phase, null value analysis was performed, and all columns contained zero missing values.

# COMMAND ----------

duplicate_count = df.count() - df.dropDuplicates().count()

print("Duplicate Records:", duplicate_count)

# COMMAND ----------

df.count()

# COMMAND ----------

df.dropDuplicates()

# COMMAND ----------

duplicate_count = df.count() - df.dropDuplicates().count()

print("Duplicate Records :", duplicate_count)

# COMMAND ----------

#Convert Sentiment Column
from pyspark.sql.functions import col

df = df.withColumn(
    "sentiment",
    col("sentiment").cast("integer")
)

# COMMAND ----------

df.printSchema()

# COMMAND ----------

#Understand the Tweet Text
df.select("tweet").show(10, truncate=False)

# COMMAND ----------

#Convert Tweets to Lowercase
from pyspark.sql.functions import lower

df = df.withColumn(
    "tweet",
    lower(col("tweet"))
)

# COMMAND ----------

df.select("tweet").show(10, truncate=False)

# COMMAND ----------

#Remove URLs
from pyspark.sql.functions import regexp_replace

df = df.withColumn(
    "tweet",
    regexp_replace("tweet", r"http\S+", "")
)

# COMMAND ----------

df.select("tweet").show(10, truncate=False)

# COMMAND ----------

#Remove @Mentions
from pyspark.sql.functions import regexp_replace

df = df.withColumn(
    "tweet",
    regexp_replace("tweet", "@[A-Za-z0-9_]+", "")
)

# COMMAND ----------

df.select("tweet").show(10, truncate=False)

# COMMAND ----------

#remove URLs
from pyspark.sql.functions import regexp_replace

df = df.withColumn(
    "tweet",
    regexp_replace("tweet", "http\\S+", "")
)


# COMMAND ----------

#Verify
df.select("tweet").show(10, truncate=False)

# COMMAND ----------

#Remove Punctuation
from pyspark.sql.functions import regexp_replace

df = df.withColumn(
    "tweet",
    regexp_replace("tweet", "[^a-zA-Z0-9 ]", "")
)

# COMMAND ----------

#verify
df.select("tweet").show(10, truncate=False)

# COMMAND ----------

#Remove Extra Spaces
from pyspark.sql.functions import trim

df = df.withColumn(
    "tweet",
    trim(col("tweet"))
)

# COMMAND ----------

#verify
df.select("tweet").show(10, truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC In the preprocessing phase, tweet text was cleaned by removing URLs, mentions, punctuation, and extra spaces. All text was converted to lowercase and the sentiment column was converted into integer format to prepare the data for feature engineering and machine learning.

# COMMAND ----------

df.write.mode("overwrite").parquet(
    "/Volumes/workspace/default/dataset/cleaned_tweets"
)