# Real-Time Urban Traffic Prediction and Congestion Detection

A traffic analytics application built with **PySpark**, **Spark MLlib** and **Spark Structured Streaming**.
It predicts hourly traffic volume, classifies congestion levels, and processes a simulated real-time feed of new observations with monitoring.

> Big Data project, academic year 2026–2027
> Team: **A**, **B**, **C**, supervised by **T**

---

## Table of contents

1. [Quick start (first time)](#quick-start-first-time)
2. [Project overview](#project-overview)
3. [Dataset](#dataset)
4. [Key results](#key-results)
5. [Project structure](#project-structure)
6. [Requirements](#requirements)
7. [Installation](#installation)
8. [How to run](#how-to-run)
9. [Pipeline details](#pipeline-details)
10. [Outputs](#outputs)
11. [Monitoring](#monitoring)
12. [Troubleshooting](#troubleshooting)
13. [Limitations and future work](#limitations-and-future-work)
14. [License and credits](#license-and-credits)

---

## Quick start (first time)

Run the whole project from scratch in this order. Each step is explained in detail further down.

```bash
# 1. Get the code
git clone https://github.com/ines-belkahla/traffic-project.git
cd traffic-project

# 2. Create and activate the virtual environment (Python 3.11)
py -3.11 -m venv vtest            # Linux: python3.11 -m venv vtest
source vtest/Scripts/activate     # Linux: source vtest/bin/activate

# 3. Install the dependencies
pip install -r requirements.txt

# 4. Check that Spark works (expected last line: ALL GOOD)
python test_setup.py

# 5. Run the pipeline
python -m src.prepare             # clean data      -> data/processed/
python -m src.train_regression    # volume models   -> models/regression_best
python -m src.congestion          # congestion      -> models/congestion_best + thresholds

# 6. Streaming: open a SECOND terminal (venv activated in both)
python -m src.streaming_app       # terminal 1: start first, wait for "Streaming started"
python -m src.stream_simulator    # terminal 2: sends the data
```

Before step 1, install **Java 17**, and on Windows also **winutils** (see [Installation](#installation)).

**What each step produces:**

| Step | Command | Output | Approx. time |
|---|---|---|---|
| Check | `python test_setup.py` | `ALL GOOD` | < 1 min |
| EDA (optional) | `notebooks/01_eda.ipynb` | `reports/figures/*.png` | 2 min |
| Preparation | `python -m src.prepare` | `data/processed/traffic_clean.parquet` | < 1 min |
| Regression | `python -m src.train_regression` | `models/regression_best/`, `reports/regression_results.csv` | 1–3 min |
| Congestion | `python -m src.congestion` | `models/congestion_best/`, `models/congestion_thresholds.json`, `reports/congestion_results.csv` | < 1 min |
| Streaming | `streaming_app` + `stream_simulator` | `data/stream_out/`, `reports/stream_progress.csv`, final evaluation | ~5 min |

The order matters: each step reads the outputs of the previous one.

---

## Project overview

**Problem statement:** how can traffic data be used to predict changes in traffic volume and detect congestion, while taking into account the continuous arrival of new observations?

The project covers the full pipeline:

| Step | What it does | Main Spark features |
|---|---|---|
| 1. Exploratory analysis | Data quality checks and traffic patterns | Spark SQL, aggregations, `cache()`, `explain()` |
| 2. Data preparation | Cleaning and feature engineering | `dropDuplicates`, broadcast join, Parquet |
| 3. Volume prediction | Regression: Linear Regression vs Random Forest vs GBT | MLlib `Pipeline`, `RegressionEvaluator` |
| 4. Congestion detection | 3 levels (Low / Moderate / High), two approaches compared | MLlib classifiers, `approxQuantile` |
| 5. Stream processing | Real-time scoring, alerts, daily windows | Structured Streaming, watermark, checkpoints |
| 6. Monitoring | Batch metrics and Spark UI | `recentProgress`, Structured Streaming tab |

---

## Dataset

**Metro Interstate Traffic Volume**, from the [UCI Machine Learning Repository (ID 492)](https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume).

- 48,204 hourly observations, from **2012-10-02 to 2018-09-30**
- Westbound **Interstate 94**, between Minneapolis and Saint Paul (Minnesota, USA)
- Licence: CC BY 4.0

| Column | Description |
|---|---|
| `holiday` | US holiday name, or `"None"` |
| `temp` | Temperature (Kelvin) |
| `rain_1h` / `snow_1h` | Rain / snow in the hour (mm) |
| `clouds_all` | Cloud cover (%) |
| `weather_main` / `weather_description` | Weather category / detailed description |
| `date_time` | Hour of the observation |
| `traffic_volume` | **Target**: vehicles per hour |

The raw CSV is included in `data/raw/`.

---

## Key results

### Traffic volume prediction (test set: 2017-07 → 2018-06)

| Model | RMSE | MAE | R² |
|---|---|---|---|
| Linear Regression | 1771.6 | 1554.4 | 0.209 |
| Random Forest | 561.1 | 392.6 | 0.921 |
| **Gradient-Boosted Trees** | **420.1** | **253.4** | **0.956** |

The hour of the day alone accounts for **76%** of the GBT feature importance.

### Congestion levels (test set)

| Approach | Model | Accuracy | F1 |
|---|---|---|---|
| **B. Regression + thresholds** | **GBT** | **0.908** | **0.908** |
| A. Direct classification | Random Forest Classifier | 0.881 | 0.881 |
| A. Direct classification | Logistic Regression | 0.659 | 0.657 |

Levels are defined from the training-set quantiles of traffic volume:

| Level | Vehicles / hour |
|---|---|
| Low | < 2,233 |
| Moderate | 2,233 – 4,577 |
| High | ≥ 4,577 |

### Streaming (held-out period: 2018-07 → 2018-09)

| Metric | Value |
|---|---|
| Volume RMSE / R² | 287.6 / 0.978 |
| Level accuracy / F1 | 0.917 / 0.916 |
| Alerts raised | 18 abnormal hours (0.8%) |

---

## Project structure

```
traffic-project/
├── data/
│   ├── raw/Metro_Interstate_Traffic_Volume.csv   # original dataset
│   ├── processed/                                # clean Parquet dataset (generated)
│   ├── stream_in/                                # files sent by the simulator (generated)
│   └── stream_out/                               # streaming predictions (generated)
├── notebooks/
│   └── 01_eda.ipynb                              # exploratory data analysis
├── src/
│   ├── spark_session.py                          # shared SparkSession configuration
│   ├── prepare.py                                # step 2: cleaning + feature engineering
│   ├── train_regression.py                       # step 3: traffic volume prediction
│   ├── congestion.py                             # step 4: congestion levels
│   ├── stream_simulator.py                       # step 5: simulated real-time feed
│   └── streaming_app.py                          # step 5: Structured Streaming application
├── reports/
│   ├── figures/                                  # EDA plots and Spark UI screenshots
│   ├── regression_results.csv
│   ├── congestion_results.csv
│   └── stream_progress.csv                       # streaming monitoring metrics
├── models/                                       # saved Spark ML models (generated)
├── checkpoints/                                  # streaming checkpoints (generated)
├── test_setup.py                                 # environment check
├── requirements.txt
└── README.md
```

Folders marked *generated* are created by the scripts and are not versioned.

---

## Requirements

| Component | Version | Notes |
|---|---|---|
| Python | **3.11** | PySpark 3.5 is not compatible with very recent Python versions |
| Java | **17** (e.g. Eclipse Temurin) | Required by Spark |
| PySpark | 3.5.3 | Includes Spark, MLlib and Structured Streaming |
| Other packages | see `requirements.txt` | `numpy<2`, `pandas<2.3`, `pyarrow<18`, `matplotlib<3.10`, seaborn, jupyter |
| **Windows only** | Hadoop `winutils.exe` + `hadoop.dll` | Needed for Spark to write files (Parquet, models, checkpoints) |

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/ines-belkahla/traffic-project.git
cd traffic-project
```

### 2. Install Java 17

**Linux**
```bash
sudo apt update && sudo apt install -y openjdk-17-jdk
java -version
```

**Windows**
```bash
winget install EclipseAdoptium.Temurin.17.JDK
```
Restart your terminal (or VS Code), then check with `java -version`.

### 3. Windows only: install winutils

1. Create the folder `C:\hadoop\bin`.
2. Download `winutils.exe` and `hadoop.dll` from [cdarlint/winutils](https://github.com/cdarlint/winutils) (folder `hadoop-3.3.5/bin`) into `C:\hadoop\bin`.

There's no need to set environment variables: `src/spark_session.py` sets `HADOOP_HOME`, `PATH` and `JAVA_HOME` automatically when it runs on Windows.

### 4. Create the virtual environment and install the dependencies

**Linux / macOS**
```bash
python3.11 -m venv vtest
source vtest/bin/activate
pip install -r requirements.txt
```

**Windows (Git Bash)**
```bash
py -3.11 -m venv vtest
source vtest/Scripts/activate
pip install -r requirements.txt
```

### 5. Check the installation

```bash
python test_setup.py
```

This tests reading the data, training an MLlib model, writing to disk and running a small streaming query. The expected last line is:

```
ALL GOOD
```

---

## How to run

All commands are run **from the project root**, with the virtual environment activated.
Use `python -m src.<script>` (not `python src/<script>.py`) so that the `src` imports work.

### Step 1: Exploratory analysis

Open `notebooks/01_eda.ipynb` in VS Code or Jupyter, select the `vtest` kernel, and run all cells.
The figures are saved to `reports/figures/`.

### Step 2: Data preparation

```bash
python -m src.prepare
```

This creates `data/processed/traffic_clean.parquet` (40,562 rows).

### Step 3: Traffic volume prediction

```bash
python -m src.train_regression
```

This trains the 3 models, writes `reports/regression_results.csv` and saves the best model to `models/regression_best`.

### Step 4: Congestion detection

```bash
python -m src.congestion
```

This computes the thresholds (`models/congestion_thresholds.json`), compares the two approaches, writes `reports/congestion_results.csv` and saves the best classifier.

> Steps 3 and 4 must be run before step 5: the streaming application loads the saved GBT model and the thresholds.

### Step 5: Streaming (two terminals)

**Terminal 1: start the streaming application first**
```bash
python -m src.streaming_app
```
Wait until it prints:
```
Streaming started - waiting for files in data/stream_in
```

**Terminal 2: then start the simulator**
```bash
python -m src.stream_simulator
```

The simulator sends the held-out period (July–September 2018) as 24-row CSV files (about one day each), one file every 3 seconds. The full run takes about **5 minutes**. The application stops automatically 20 seconds after the last file, then prints the final evaluation.

---

## Pipeline details

### Data preparation (`src/prepare.py`)

| Problem found in the EDA | Action |
|---|---|
| 7,629 duplicate timestamps (one row per weather condition) | Keep one row per hour |
| 10 rows with `temp = 0 K`, 1 row with `rain_1h = 9831 mm`, 2 rows with `traffic_volume = 0` | Remove them |
| Holidays labelled only at midnight | `is_holiday = 1` for all 24 hours of the day |
| `Smoke` (20 rows) and `Squall` (4 rows) too rare | Grouped into `Other` |
| `weather_description` redundant | Dropped |
| `snow_1h` almost always 0 | Replaced by the flag `is_snow` |

Features created: `hour`, `dow`, `month`, `year`, `is_weekend`, `is_holiday`, `temp_c`, `is_snow`.

### Modelling (`src/train_regression.py`, `src/congestion.py`)

- **Chronological split**: train < 2017-07-01 ≤ test < 2018-07-01 ≤ streaming period. This avoids leakage between neighbouring hours.
- **MLlib Pipeline**: `StringIndexer` → `OneHotEncoder` → `VectorAssembler` → model. The whole pipeline is saved and reused in streaming.
- `handleInvalid="keep"` so that unseen weather labels don't crash the model.
- `year` is excluded: tree models cannot extrapolate to future years, and yearly coverage is uneven.

### Streaming (`src/streaming_app.py`)

| Element | Implementation |
|---|---|
| Source | File source on `data/stream_in/`, `maxFilesPerTrigger=1` |
| Processing | The saved GBT `PipelineModel` applied to the stream; congestion levels; alerts when \|actual − predicted\| > 1000 |
| Sink 1: `predictions` | Parquet files, append mode, trigger every 2 s |
| Sink 2: `alerts` | Console, append mode (abnormal hours only) |
| Sink 3: `daily` | Console, update mode, 1-day tumbling window on event time |
| Watermark | 1 day, which bounds the state kept in memory |
| Fault tolerance | One checkpoint folder per query in `checkpoints/` |

---

## Outputs

| File | Content |
|---|---|
| `reports/figures/*.png` | EDA plots and Spark UI screenshots |
| `reports/regression_results.csv` | RMSE, MAE, R² and training time per model |
| `reports/congestion_results.csv` | Accuracy, F1, precision and recall per approach |
| `reports/stream_progress.csv` | Rows, input/processing rate and duration of each streaming batch |
| `models/regression_best/` | Saved GBT pipeline |
| `models/congestion_best/` | Saved best classifier |
| `models/congestion_thresholds.json` | Congestion thresholds |
| `data/stream_out/predictions/` | All streaming predictions (Parquet) |

---

## Monitoring

- **Spark UI**: [http://localhost:4040](http://localhost:4040) while a script is running. It shows Jobs, Stages, Storage (cached DataFrames), SQL plans and the **Structured Streaming** tab, which has live charts of input rate, processing rate, batch duration, state size and the watermark.
- The UI closes when `spark.stop()` runs. To inspect a batch script, add a pause before the end:
  ```python
  input("Spark UI: http://localhost:4040 - press Enter to stop...")
  spark.stop()
  ```
- **Streaming metrics** are printed as `[monitor]` lines and saved to `reports/stream_progress.csv`.
- **Optimization choices**: `spark.sql.shuffle.partitions` is set to 8 for batch jobs and 4 for streaming (instead of the default 200), `cache()` is used on reused DataFrames, the holiday table is joined with a broadcast join, and data is stored in Parquet.

---

## Troubleshooting

| Problem | Solution |
|---|---|
| `Python was not found` (Windows) | Install Python 3.11 and create the venv with `py -3.11 -m venv vtest` |
| `java: command not found` | Install Java 17, then fully restart the terminal or VS Code |
| `ModuleNotFoundError: No module named 'src'` | Run from the project root with `python -m src.<script>` |
| Errors when writing Parquet or models on Windows | Check that `C:\hadoop\bin` contains `winutils.exe` and `hadoop.dll` |
| Windows Firewall popup for OpenJDK | Allow on **private** networks only. Spark only needs localhost. |
| `localhost:4040` doesn't open | The Spark application has finished; the UI only exists while Spark is running |
| Streaming processes fewer rows than expected | Start `streaming_app` first and wait for `Streaming started` before launching the simulator |
| `toPandas()` errors | Make sure the pinned versions are installed: `pip install -r requirements.txt` |
| Harmless warnings | `BLAS`, `Broadcasting large task binary`, `spark.sql.adaptive.enabled is not supported in streaming` and the `SUCCESS: The process ... terminated` lines on Windows are all normal |

---

## Limitations and future work

**Limitations**
- Congestion is derived from **volume only** (no speed or travel time), so levels are relative.
- Large **gaps** in 2014–2015 (41–51% of hours available).
- All holidays are treated the same, but the **State Fair** increases traffic while Labor Day reduces it.
- The model doesn't use the **recent traffic history** (previous hours).
- The stream is a **replay** on one machine, with very small micro-batches.

**Possible improvements**
- Lag features (traffic 1 h / 24 h / 1 week before).
- Separate "day off" holidays from event days.
- Hyperparameter tuning with time-ordered validation.
- Apache Kafka as the streaming source, and a dashboard (Kibana, Grafana) for alerts.
- Experiment tracking (MLflow) and periodic retraining.

---

## License and credits

- Dataset: *Metro Interstate Traffic Volume*, UCI Machine Learning Repository (ID 492), CC BY 4.0.
- Developed for the **Big Data** course by **A**, **B** and **C**, supervised by **T**.
