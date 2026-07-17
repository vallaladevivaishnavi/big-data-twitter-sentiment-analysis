# Databricks notebook source
df = spark.read.csv(
    "/Volumes/workspace/default/dataset/training.1600000.processed.noemoticon.csv")

# COMMAND ----------

#View the Data
display(df)

# COMMAND ----------

columns = [
    "sentiment",
    "tweet_id",
    "date",
    "query",
    "username",
    "tweet"
]

# COMMAND ----------

#Rename the Columns
df = df.toDF(*columns)

# COMMAND ----------

display(df)

# COMMAND ----------

df.select("sentiment").distinct().show()

# COMMAND ----------

df.count()

# COMMAND ----------

df.printSchema()

# COMMAND ----------

print("Number of Rows :", df.count())
print("Number of Columns :", len(df.columns))

# COMMAND ----------

# MAGIC %md
# MAGIC In the data ingestion phase, the Sentiment140 dataset containing 1.6 million tweets was uploaded into Databricks Volume and loaded into a PySpark DataFrame. The columns were renamed, the schema was analyzed, and the target variable was identified for further preprocessing.