#PIpeline=workflow that chains data(build workflow)
from pyspark.ml import Pipeline   #simplify by bundling preprocessing and modelling steps into one object
from pyspark.ml.classification import RandomForestClassifier #used for classification(predicting categories like churn/no churn)
from pyspark.ml.feature import VectorAssembler  #combines input coulmns into one single feature vector
 
#Loaddata____________header=true(uses 1st row as column names)_____inferSchema(automatically dtetcts column datatypes)
df = spark.read.option("header", True).option("inferSchema", True).csv("mobile.csv")
 
#Split into train/test
train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)
 
#Define feature columns
feature_cols = ["call_duration", "data_usage", "complaints", "billing_amount"]
 
#VectorAssembler stage
assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")#combine multiple colm into one colm 
 
#Random Forest stage
rf = RandomForestClassifier(
     featuresCol="features",  #input
     labelCol="churn_label",  #target_column
     numTrees=50,  #no of trees,more trees=more accuracy
     maxDepth=5  #prevent overfitting
 )
 
#Build pipeline,1st=assemble features,2nd=train model
rf_pipeline = Pipeline(stages=[assembler, rf]) #ensures steps happen in order automatically
 
#Fit the pipeline on the raw train_df,applies assembler
rf_model_pipeline = rf_pipeline.fit(train_df)
 
#Save the pipeline
rf_model_pipeline.write().overwrite().save("/models/churn_rf_pipeline")