#PIpeline=workflow that chains data
from pyspark.ml import Pipeline   #simplify by bundling preprocessing and modelling steps into one object
from pyspark.ml.classification import LogisticRegression   #for binary classificatins tasks
from pyspark.ml.feature import VectorAssembler  #combines input coulmns into one single feature vector

#Loaddata____________header=true(uses 1st row as column names)_____inferSchema(automatically dtetcts column datatypes)
df = spark.read.option("header", True).option("inferSchema", True).csv("mobile.csv")  

#Split into train/test
train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)

#Define feature columns
feature_cols = ["call_duration", "data_usage", "complaints", "billing_amount"]

#VectorAssembler stage
assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")   #merge

#Logistic Regression stage,_____________________target_variable________max iteration for optimizations
lr = LogisticRegression(featuresCol="features", labelCol="churn_label", maxIter=10)

#Build pipeline,with 2 stages 
lr_pipeline = Pipeline(stages=[assembler, lr])

#Fit the pipeline on the train_df
lr_model_pipeline = lr_pipeline.fit(train_df)  #fits the pipeline on Train_data,execute all stages(assembling features+training logistic regression)

#Save pipeline
lr_model_pipeline.write().overwrite().save("/models/churn")

import os  #for operating system funtions
os.listdir("/models")
['churn_lr_pipeline']