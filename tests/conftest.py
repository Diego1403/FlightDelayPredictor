import os
import sys

import pytest


@pytest.fixture(scope="session")
def spark():
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    from pyspark.sql import SparkSession
    session = SparkSession.builder.master("local[1]").appName("test").getOrCreate()
    session.sparkContext.setLogLevel("ERROR")
    yield session
    session.stop()
