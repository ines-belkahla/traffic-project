import os
import time
from src.spark_session import get_spark
from src.train_regression import DATA, TEST_END

IN_DIR = "data/stream_in"
ROWS_PER_FILE = 24
DELAY_S = 3


def main():
    spark = get_spark("traffic-simulator")
    pdf = (spark.read.parquet(DATA)
                .filter(f"date_time >= '{TEST_END}'")
                .orderBy("date_time")
                .toPandas())
    spark.stop()

    os.makedirs(IN_DIR, exist_ok=True)
    print(f"Sending {len(pdf)} hours, {ROWS_PER_FILE} rows every {DELAY_S}s")

    for i, start in enumerate(range(0, len(pdf), ROWS_PER_FILE)):
        chunk = pdf.iloc[start:start + ROWS_PER_FILE]
        tmp = os.path.join(IN_DIR, f".batch_{i:04d}.tmp")
        chunk.to_csv(tmp, index=False, date_format="%Y-%m-%d %H:%M:%S")
        os.replace(tmp, os.path.join(IN_DIR, f"batch_{i:04d}.csv"))
        print(f"  batch {i:04d}: {chunk['date_time'].min()} -> {chunk['date_time'].max()}")
        time.sleep(DELAY_S)

    print("Simulation finished.")


if __name__ == "__main__":
    main()