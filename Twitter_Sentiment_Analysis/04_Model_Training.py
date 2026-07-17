# Databricks notebook source
#Import Libraries
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

# COMMAND ----------

final_data = spark.table("sentiment_features")

# COMMAND ----------

final_data.show(5)

# COMMAND ----------

#Select Features and Labels
from pyspark.sql.functions import when

model_data = final_data.withColumn(
    "label",
    when(final_data.sentiment == 4, 1).otherwise(0)
).select(
    "features",
    "label"
)

# COMMAND ----------

#Split Data into Train and Test
train_data, test_data = model_data.randomSplit(
    [0.8, 0.2],
    seed=42
)

print("Training Data:", train_data.count())
print("Testing Data:", test_data.count())

# COMMAND ----------

#Create Logistic Regression Model
lr = LogisticRegression(
    featuresCol="features",
    labelCol="label",
    maxIter=30,#The model trained for more iterations.
    regParam=0.01#Reduced overfitting.
)

# COMMAND ----------

# MAGIC %md
# MAGIC simple Simple explanation for the above code
# MAGIC
# MAGIC Tweets → Features → Logistic Regression → Prediction
# MAGIC
# MAGIC The model learns:
# MAGIC
# MAGIC Features → 0 (Negative)
# MAGIC
# MAGIC Features → 1 (Positive)

# COMMAND ----------

#"Train the machine using the training data."
model = lr.fit(train_data)

# COMMAND ----------

# Predict on test data
predictions = model.transform(test_data)

# COMMAND ----------

#Verify the predictions
predictions.select(
    "label",
    "prediction"
).show(50)

# COMMAND ----------

# MAGIC %md
# MAGIC Actual = 0
# MAGIC Predicted = 1

# COMMAND ----------

#Calculate Accuracy
evaluator = MulticlassClassificationEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="accuracy"
)

accuracy = evaluator.evaluate(predictions)

print("Accuracy:", accuracy)

# COMMAND ----------

predictions.groupBy(
    "label",
    "prediction"
).count().show()

# COMMAND ----------

#Precision, Recall, and F1-Score
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
precision = MulticlassClassificationEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="weightedPrecision"
).evaluate(predictions)

recall = MulticlassClassificationEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="weightedRecall"
).evaluate(predictions)

f1 = MulticlassClassificationEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="f1"
).evaluate(predictions)

print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)

# COMMAND ----------

predictions.write.mode("overwrite").saveAsTable("tweet_sentiment")

# COMMAND ----------

# MAGIC %md
# MAGIC . Created the Logistic Regression model.
# MAGIC
# MAGIC . Split the dataset into:
# MAGIC
# MAGIC Training Data (80%)
# MAGIC Testing Data (20%)
# MAGIC
# MAGIC .  Trained the model using training data.
# MAGIC
# MAGIC . Predicted sentiments on test data.
# MAGIC
# MAGIC . Calculated model accuracy.
# MAGIC
# MAGIC . Improved the model by tuning parameters.
# MAGIC
# MAGIC . Evaluated the model using: