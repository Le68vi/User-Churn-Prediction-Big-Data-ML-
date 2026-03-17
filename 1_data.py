# Generate synthetic telecom data
df = spark.range(0, 1000) \
     .withColumnRenamed("id", "user_id") \
     .withColumn("call_duration", (rand()*500).cast("int")) \
     .withColumn("data_usage", (rand()*5).cast("double")) \
     .withColumn("complaints", (rand()*3).cast("int")) \
     .withColumn("billing_amount", (rand()*100).cast("double")) \
     .withColumn("churn_label", (rand()*2).cast("int"))

# Save to CSV
df.coalesce(1).write \
     .mode("overwrite") \
     .option("header", True) \
     .csv("mobile.csv")

#Load CSV With Manual Schema
df = spark.read.csv("mobile.csv", header=True, inferSchema=True)
df.printSchema()
df.show(5)
df.count()
df.filter(df.call_duration.isNull()).count()

#Validate Row Counts
row_count = df.count()

#Check nulls:
from pyspark.sql.functions import col, sum
df.select([
    sum(col(c).isNull().cast("int")).alias(c)
    for c in df.columns
]).show()

#Validate Data Types
df.dtypes

#Explain Execution Plan (Distributed Validation)
df.explain()