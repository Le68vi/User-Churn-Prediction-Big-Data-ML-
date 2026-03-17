#Use VectorAssembler
from pyspark.ml.feature import VectorAssembler

# Columns available in mobile.csv
feature_cols = [
     "call_duration",
     "data_usage",
     "complaints",
     "billing_amount"
 ]

# Create the assembler
assembler = VectorAssembler(
     inputCols=feature_cols,
     outputCol="features"
 )

# Transform the DataFrame
data = assembler.transform(df)

#Now dataset contains:
data = data.select("features", "churn_label")
data = data.withColumnRenamed("churn_label", "label") 

#Train/Test Split
train_df, test_df = data.randomSplit([0.8, 0.2], seed=42)

from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator
import time

# Logistic Regression model
lr = LogisticRegression(
     featuresCol="features",
     labelCol="label",
     maxIter=10
 )

# Measure training time
start = time.time()

end = time.time()
print("Logistic Regression Training Time:", end - start, "seconds")

#
lr_model = lr.fit(train_df)

#Predictions
lr_predictions = lr_model.transform(test_df)

#show predictions
lr_predictions.select("label", "prediction", "probability").show()

# AUC Evaluator,Evaluate MOdel performance
evaluator = BinaryClassificationEvaluator(
     labelCol="label",
     rawPredictionCol="rawPrediction",
     metricName="areaUnderROC"
 )

# Calculate AUC(AREA UNDR CURVE)
lr_auc = evaluator.evaluate(lr_predictions)

print("Logistic Regression AUC:", lr_auc)

#RANDOM FOREST CLASSIFIER
from pyspark.ml.classification import RandomForestClassifier
import time
Random Forest model
rf = RandomForestClassifier(
     featuresCol="features",
     labelCol="label",
     numTrees=50
 )

# Measure training time
start = time.time()
end = time.time()
print("Random Forest Training Time:", end - start, "seconds")


rf_model = rf.fit(train_df)

# Predictions
rf_predictions = rf_model.transform(test_df)
rf_predictions.select("label", "prediction", "probability").show()

# Calculate AUC
rf_auc = evaluator.evaluate(rf_predictions)

print("Random Forest AUC:", rf_auc)

#AUC (Area Under ROC Curve)
print("------ Model Comparison ------")
print("Logistic Regression AUC:", lr_auc)
print("Random Forest AUC:", rf_auc)

#Compare their AUC / training scalability / performance
evaluator = BinaryClassificationEvaluator(  #Evaluate Model Performance
     labelCol="label",
     rawPredictionCol="rawPrediction",
     metricName="areaUnderROC"
 )
lr_auc = evaluator.evaluate(lr_predictions)
rf_auc = evaluator.evaluate(rf_predictions)
print("Logistic Regression AUC:", lr_auc)
print("Random Forest AUC:", rf_auc)
