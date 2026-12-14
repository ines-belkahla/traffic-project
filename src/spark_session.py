import os, sys, glob

def get_spark(app_name="traffic", shuffle_partitions=8):
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

    if os.name == "nt":
        os.environ["HADOOP_HOME"] = r"C:\hadoop"
        os.environ["PATH"] = r"C:\hadoop\bin;" + os.environ["PATH"]
        jdks = glob.glob(r"C:\Program Files\Eclipse Adoptium\jdk-17*")
        if jdks and not os.environ.get("JAVA_HOME"):
            os.environ["JAVA_HOME"] = jdks[0]

    from pyspark.sql import SparkSession
    return (SparkSession.builder
            .master("local[*]")
            .appName(app_name)
            .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
            .config("spark.driver.memory", "2g")
            .getOrCreate())