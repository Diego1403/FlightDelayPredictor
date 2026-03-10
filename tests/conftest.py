import pytest


@pytest.fixture(scope="session")
def spark():
    from pyspark.sql import SparkSession
    session = SparkSession.builder.master("local[1]").appName("test").getOrCreate()
    session.sparkContext.setLogLevel("ERROR")
    yield session
    session.stop()
