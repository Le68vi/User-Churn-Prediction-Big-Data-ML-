#Look inside Spark and understand how your job actually runs
"""Run your feature engineering query and inspect Spark’s execution plan (DAG)
 to detect performance bottlenecks like shuffles, skew, or expensive stages."""

"""DAG = Directed Acyclic Graph
It’s a flowchart of your Spark job.
Spark UI shows this visually."""

from pyspark.sql.functions import avg, sum

features_df = df.groupBy("user_id").agg(
     avg("data_usage").alias("avg_data_usage_90d"),
     sum("call_duration").alias("total_call_duration"),
     sum("complaints").alias("total_complaints"),
     avg("billing_amount").alias("avg_billing")
 )

features_df.show()

#This prints how Spark plans to execute your query.
df.explain(True)

df.createOrReplaceTempView("mobile")
spark.sql("""
SELECT
     user_id,
     AVG(data_usage) AS avg_data_usage,
     SUM(call_duration) AS total_call_duration,
     SUM(complaints) AS total_complaints,
     AVG(billing_amount) AS avg_billing_amount,
     FIRST(churn_label) AS churn_label
 FROM logs
 GROUP BY user_id
 """).explain(True)


#Shuffle Bottleneck
spark.conf.set("spark.sql.shuffle.partitions", 400)#Increase shuffle partitions (default = 200, too small for TB-scale data):

#Data Skew (High-Value Users)
df = df.repartition(500, "user_id")
#now its 500


df.rdd.getNumPartitions()
#IT is 1


spark.conf.set("spark.sql.adaptive.enabled", "true")

#NOW iTS MORE BAlanced
features_df.show()


Analyze VectorAssembler Stage
>>> from pyspark.ml.feature import VectorAssembler
>>>
>>> # List the columns that exist in your aggregated features_df
>>> assembler = VectorAssembler(
...     inputCols=[
...         "avg_data_usage_90d",
...         "total_call_duration",
...         "total_complaints",
...         "avg_billing"
...     ],
...     outputCol="features"
... )
>>>
>>> # Transform the DataFrame
>>> final_df = assembler.transform(features_df)
>>>
>>> # Check result
>>> final_df.select("user_id", "features", "churn_label").show(5)

final_df.explain(True)