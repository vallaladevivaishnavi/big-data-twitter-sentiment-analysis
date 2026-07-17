# Databricks notebook source
# Load Required Libraries
from pyspark.ml.feature import Tokenizer
from pyspark.ml.feature import StopWordsRemover
from pyspark.ml.feature import HashingTF
from pyspark.ml.feature import IDF

# COMMAND ----------

#load cleaned data
df = spark.read.parquet(
    "/Volumes/workspace/default/dataset/cleaned_tweets"
)

# COMMAND ----------

#Tokenizer
# Split Tweet into Words
tokenizer = Tokenizer(
    inputCol="tweet",
    outputCol="words"
)

words_data = tokenizer.transform(df)

words_data.select(
    "tweet",
    "words"
).show(5, truncate=False)

# COMMAND ----------

#Remove Stop Words
# Remove Stop Words

remover = StopWordsRemover(
    inputCol="words",
    outputCol="filtered_words"
)

filtered_data = remover.transform(words_data)

# COMMAND ----------

#Verify
filtered_data.select(
    "words",
    "filtered_words"
).show(5, truncate=False)

# COMMAND ----------

#HashingTF(Now we convert words into numbers because machine learning models cannot understand text.)
hashingTF = HashingTF(
    inputCol="filtered_words",
    outputCol="raw_features",
    numFeatures=10000
)

featurized_data = hashingTF.transform(filtered_data)

# COMMAND ----------

#Verify
featurized_data.select(
    "filtered_words",
    "raw_features"
).show(5, truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC IDF?
# MAGIC
# MAGIC  Suppose you have these words: good movie awesome
# MAGIC
# MAGIC If the word good appears in almost every tweet, it is less important.
# MAGIC
# MAGIC  If the word awesome appears only in a few tweets, it is more important. IDF gives:
# MAGIC
# MAGIC Common words → lower importance
# MAGIC
# MAGIC  Rare important words → higher importance

# COMMAND ----------

#Create IDF Model
idf = IDF(
    inputCol="raw_features",
    outputCol="features"
)

idf_model = idf.fit(featurized_data)

final_data = idf_model.transform(featurized_data)

# COMMAND ----------

#Verify
final_data.select(
    "filtered_words",
    "features"
).show(5, truncate=False)

# COMMAND ----------

#saving the file
final_data.write.mode("overwrite").saveAsTable(
    "sentiment_features"
)