# Weather Intelligence Pipeline

An end-to-end time-series machine-learning project for hourly weather
data across two locations. The pipeline covers anomaly detection,
24-hour forecasting, and extreme-weather event prediction.

## Project overview

This project addresses three tasks:

1.  **Anomaly detection:** identify unusual hourly weather observations
    using a rolling statistical method and an Isolation Forest model.
2.  **Weather forecasting:** forecast temperature and relative humidity
    for horizons from 1 to 24 hours, then compare the machine-learning
    model against simple forecasting baselines.
3.  **Extreme-event prediction:** estimate the probability of at least
    one defined extreme event occurring during the next 24 hours.

The project was developed and executed in Google Colab using Python and
scikit-learn.

## Dataset

The project uses the Kaggle **TimeSeries Weather Dataset**:

-   Dataset:
    https://www.kaggle.com/datasets/parthdande/timeseries-weather-dataset
-   Main file: `Weather_Data_1980_2024(hourly).csv`
-   Second file used: `Weather_dataset.csv`

The two source files cover different date ranges. The actual city names
were not confirmed during the analysis, so the combined dataset uses
neutral identifiers: `Location_1` and `Location_2`.

The combined dataset contains **603,648 hourly records**.

### Chronological data split

  Partition    Date range                      Rows
  ------------ -------------------------- ---------
  Training     1980-01-01 to 2016-12-31     473,400
  Validation   2017-01-01 to 2020-12-31      70,128
  Test         2021-01-01 to 2024-06-06      60,120

The time series are sorted by location and timestamp. The data is not
randomly shuffled. Training-period data is used to fit the models and
calculate training-based thresholds. The test period is reserved for
final evaluation.

**Data access:** The raw dataset is not included in this repository.
Download it from Kaggle and place the two CSV files in the location
expected by the notebook. Do not commit raw dataset files to GitHub.

## Methods

### Part A: Anomaly detection

Two methods are applied to temperature, relative humidity,
precipitation, and wind speed.

**Rolling Z-score**

-   Uses the previous 24 observations for each location.
-   The rolling window is shifted so the score at time `t` uses only
    earlier observations.
-   Flags an observation when the absolute Z-score of any selected
    variable exceeds 3.

**Isolation Forest**

-   A separate model is fitted for each location using training-period
    observations.
-   Uses 100 trees and a fixed random seed.
-   A median imputer is fitted on training data and applied to the
    remaining observations.

The final anomaly flag is the union of the two methods. The exported
anomaly score is the inverted Isolation Forest decision score.
Therefore, the score is based on Isolation Forest, while the final
Boolean flag can also be triggered by the rolling Z-score method.

Basic physical-range checks are also applied to selected variables. No
violations were found in the inspected data. Model-detected observations
are labelled `weather`; records without a model flag are labelled
`none`.

### Part B: 24-hour weather forecasting

The forecasting targets are:

-   Temperature
-   Relative humidity

The machine-learning model is `HistGradientBoostingRegressor`, fitted
separately for each location and target variable.

Features include:

-   Recent lag values: 1, 2, 3, 6, 12, 24, 48, and 168 hours
-   Rolling means over 24 and 168 hours
-   Cyclical hour-of-day features
-   Cyclical day-of-year features

Forecasts are generated recursively for horizons 1 to 24 hours from
daily forecast origins.

Two baselines are evaluated:

-   **Persistence:** repeats the latest observed value.
-   **Seasonal naive:** uses the value from the same hour on the
    previous day.

Performance is evaluated on the test period using Mean Absolute Error
(MAE) and Root Mean Squared Error (RMSE), grouped by location, target
variable, forecasting method, and horizon.

The machine-learning model does not outperform the baselines at every
horizon. The results are reported by location and horizon rather than
assuming one method is best in all cases.

### Part C: Extreme-event prediction

The target is whether at least one defined extreme event occurs in the
following 24 hours.

Event definitions use training-period percentiles:

-   **Heat:** temperature above the 99th percentile for the relevant
    location and calendar month.
-   **Heavy rain:** hourly precipitation above the location's 99th
    percentile among wet hours, where precipitation is greater than
    zero.
-   **High wind:** wind speed above the location's 99th percentile.

A `RandomForestClassifier` is trained with 200 trees, maximum depth 12,
minimum leaf size 5, balanced subsampling, and a fixed random seed.

An ablation experiment compares:

1.  A model using weather and time features.
2.  A model using the same features plus anomaly-related features from
    Part A.

Test-set results:

  Model                        Precision   Recall       F1   PR-AUC
  -------------------------- ----------- -------- -------- --------
  Without anomaly features        0.6359   0.5662   0.5990   0.6680
  With anomaly features           0.6268   0.5632   0.5933   0.6603

In this experiment, adding anomaly features did not improve the reported
aggregate test metrics.

## Main results and observations

-   The combined anomaly rule flagged 116,945 records, or approximately
    19.37% of the combined dataset.
-   Forecasting performance varies by location, target variable, and
    horizon. Simple baselines remain competitive, especially for
    temperature.
-   The extreme-event classifier achieved an F1 score of 0.5990 without
    anomaly features.
-   Extreme-event prevalence was higher in the later test period than in
    the training period. This indicates temporal distribution shift and
    may affect model generalization.
-   The results are experimental and require further validation before
    operational use.

## Repository structure

``` text
weather-intelligence-pipeline/
├── weather_intelligence_pipeline.ipynb
├── requirements.txt
├── README.md
├── report/
│   └── weather_intelligence_pipeline_report.pdf
└── outputs/
    ├── anomalies.csv
    ├── forecasts.csv
    ├── extreme_predictions.csv
    ├── forecast_metrics.csv
    └── extreme_model_comparison.csv
```

The raw weather CSV files should remain outside the repository.

## Requirements

-   Python 3
-   pandas
-   NumPy
-   scikit-learn
-   Matplotlib
-   Seaborn
-   Jupyter and IPython kernel

Install the dependencies:

``` bash
pip install -r requirements.txt
```

## How to run

### Option 1: Google Colab

1.  Download the notebook from this repository.
2.  Open https://colab.research.google.com/.
3.  Upload and open `weather_intelligence_pipeline.ipynb`.
4.  Download the two source CSV files from Kaggle.
5.  Upload the CSV files to the Colab session or mount Google Drive.
6.  Update the notebook's input paths if the files are stored in a
    different location.
7.  Run the notebook cells in order, from data loading and preprocessing
    through Parts A, B, and C.
8.  Confirm that the output CSV files are generated.

### Option 2: Local Jupyter environment

1.  Clone or download this repository.
2.  Install the dependencies with `pip install -r requirements.txt`.
3.  Download the source CSV files from Kaggle.
4.  Place the files in the paths configured in the notebook, or update
    those paths.
5.  Start Jupyter Notebook:

``` bash
jupyter notebook
```

6.  Open `weather_intelligence_pipeline.ipynb` and run the cells in
    order.

The notebook writes its generated CSV files to the configured output
directory. Update the paths if you are not running in Google Colab.

## Output files

  -----------------------------------------------------------------------
  File                                Description
  ----------------------------------- -----------------------------------
  `anomalies.csv`                     Hourly anomaly score, flag,
                                      location, timestamp, and anomaly
                                      type for the combined period.

  `forecasts.csv`                     Test forecasts with forecast
                                      origin, target time, location,
                                      variable, horizon, actual value,
                                      method, and prediction.

  `extreme_predictions.csv`           Test-period probability of an
                                      extreme event within 24 hours and
                                      the observed label.

  `forecast_metrics.csv`              MAE and RMSE grouped by location,
                                      variable, forecasting method, and
                                      horizon.

  `extreme_model_comparison.csv`      Test metrics for the extreme-event
                                      models with and without anomaly
                                      features.
  -----------------------------------------------------------------------

## Limitations

-   The source dataset's location names were not confirmed; neutral
    location identifiers are used.
-   Anomaly flags are model-generated candidate observations, not
    expert-confirmed weather events.
-   The final anomaly flag combines two methods, while the exported
    anomaly score comes from Isolation Forest.
-   Forecast origins are sampled daily rather than at every possible
    hour.
-   Extreme-event frequency changes across the chronological partitions,
    indicating distribution shift.
-   The anomaly-feature ablation did not improve classifier performance
    in this experiment.
-   The models are not intended for operational weather warnings without
    additional validation, calibration, and monitoring.

## Reproducibility

Fixed random seeds are used for the machine-learning models. The
chronological split and training-based thresholds are documented in the
notebook. The generated output files and technical report are included
as project deliverables.

## Author

Developed as a data science and machine-learning project using Python,
time-series analysis, and supervised learning.
