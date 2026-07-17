# Databricks notebook source
sample_tweets = [
    "I love this movie",
    "This product is very bad",
    "Amazing experience",
    "I hate this service"
]

sample_df = spark.createDataFrame(
    [(t,) for t in sample_tweets],
    ["text"]
)

# COMMAND ----------

sample_df = spark.createDataFrame(
    [(t,) for t in sample_tweets],
    ["text"]
)

sample_df.display()

# COMMAND ----------

final_data = spark.table("sentiment_features")

final_data.select(
    "tweet",
    "features"
).display()

# COMMAND ----------

from pyspark.ml.classification import LogisticRegression

lr = LogisticRegression(
    featuresCol="features",
    labelCol="label"
)

# COMMAND ----------

from pyspark.sql.functions import when

model_data = final_data.withColumn(
    "label",
    when(final_data.sentiment == 4, 1).otherwise(0)
).select(
    "features",
    "label"
)

model_data.show(5)

# COMMAND ----------

from pyspark.ml.feature import Tokenizer
from pyspark.ml.feature import StopWordsRemover
from pyspark.ml.feature import HashingTF
from pyspark.ml.feature import IDF

# COMMAND ----------

tokenizer = Tokenizer(
    inputCol="text",
    outputCol="words"
)

words_data = tokenizer.transform(sample_df)

words_data.select(
    "text",
    "words"
).display()

# COMMAND ----------

remover = StopWordsRemover(
    inputCol="words",
    outputCol="filtered_words"
)

filtered_data = remover.transform(words_data)

filtered_data.select(
    "text",
    "filtered_words"
).display()

# COMMAND ----------

hashingTF = HashingTF(
    inputCol="filtered_words",
    outputCol="raw_features",
    numFeatures=10000
)

featurized_data = hashingTF.transform(filtered_data)

featurized_data.select(
    "text",
    "raw_features"
).display()

# COMMAND ----------

idf = IDF(
    inputCol="raw_features",
    outputCol="features"
)

idf_model = idf.fit(featurized_data)

final_test_data = idf_model.transform(featurized_data)

final_test_data.select(
    "text",
    "features"
).display()

# COMMAND ----------

from pyspark.ml.classification import LogisticRegression

final_data = spark.table("sentiment_features")

from pyspark.sql.functions import when

model_data = final_data.withColumn(
    "label",
    when(final_data.sentiment == 4, 1).otherwise(0)
).select(
    "features",
    "label"
)

train_data, test_data = model_data.randomSplit(
    [0.8, 0.2],
    seed=42
)

lr = LogisticRegression(
    featuresCol="features",
    labelCol="label",
    maxIter=30,
    regParam=0.01
)

model = lr.fit(train_data)

# COMMAND ----------

predictions = model.transform(final_test_data)

# COMMAND ----------

predictions.select(
    "text",
    "prediction"
).display()

# COMMAND ----------

from pyspark.sql.functions import when

final_output = predictions.withColumn(
    "Sentiment",
    when(predictions.prediction == 1, "Positive")
    .otherwise("Negative")
)

final_output.select(
    "text",
    "Sentiment"
).display()

# COMMAND ----------

# MAGIC %md
# MAGIC First, the tweets are cleaned and preprocessed. Then Tokenizer converts the text into words. StopWordsRemover removes unnecessary words. HashingTF and IDF convert text into numerical features. Logistic Regression is trained using these features. Finally, the model predicts whether a tweet is Positive or Negative.