FROM apache/spark:latest

USER root

RUN apt-get update && \
    apt-get install -y python3 python3-pip && \
    pip3 install pandas numpy pyspark matplotlib

WORKDIR /opt/spark/work-dir