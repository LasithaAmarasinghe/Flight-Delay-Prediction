# Flight Delay Prediction Project

## Project Summary
This project builds an end-to-end machine learning workflow to predict flight delay from historical airline operations data. The work is organized as a reproducible data science pipeline across three notebooks:

1. Data cleaning and preprocessing
2. Exploratory data analysis (EDA)
3. Flight delay modeling and inference

The goal is to demonstrate practical, production-aware data science skills: data quality handling, feature preparation, model comparison, artifact management, and fast iteration patterns.

## Business Context and Problem
Flight delays affect customer experience, crew scheduling, airport utilization, and cost. A delay prediction model can support:

- Operational planning and resource allocation
- Early warning systems for likely delays
- Route and carrier performance monitoring

This project treats delay prediction as a supervised regression problem.

## Dataset
Input data lives in the `data/` directory:

- `airlines.csv`
- `airports.csv`
- `flights.csv`

Generated artifacts live in `processed/`:

- `airlines_clean.csv`
- `airports_clean.csv`
- `flights_processed.csv`
- `preprocessing_pipeline.joblib`
- `post_eda_best_model.joblib`

## Workflow Overview

### 1) Data Cleaning and Preprocessing (`data_cleaning_preprocessing.ipynb`)
Main tasks:

- Load raw CSV files
- Inspect schema, missingness, duplicates, and numeric summaries
- Remove duplicates and impute missing values
- Normalize text fields (trim, lowercase, whitespace cleanup)
- Parse date-like columns and derive calendar features where available
- Cap numeric outliers using IQR clipping
- Optionally clip delay-like values to realistic operating bounds
- One-hot encode moderate-cardinality categorical columns
- Fit a reusable preprocessing pipeline and export artifacts

Reasoning behind design choices:

- Median imputation for numeric columns is robust to skew/outliers
- Mode imputation for categorical columns preserves dominant class behavior
- Text normalization reduces category fragmentation (for example, `LAX` vs ` lax `)
- IQR clipping limits extreme leverage points without deleting large portions of data
- One-hot encoding improves compatibility with linear and tree-based models
- Exporting both transformed data and a preprocessing pipeline supports reproducibility

### 2) Exploratory Data Analysis (`eda_processed_data.ipynb`)
Main tasks:

- Validate processed files exist
- Review shapes, nulls, duplicates, and quick table previews
- Profile numeric features via summary statistics, histograms, and boxplots
- Profile categorical features via frequency plots
- Analyze pairwise numeric relationships using correlation heatmaps
- Generate route/carrier delay insights when relevant columns exist

Reasoning behind design choices:

- EDA is used to validate assumptions before modeling
- Distribution and outlier checks guide robust preprocessing decisions
- Correlation analysis identifies potentially informative predictors and multicollinearity risk
- Group-level delay insights (carrier/origin) connect technical analysis to operational actions

### 3) Flight Delay Modeling (`flight_delay_modeling.ipynb`)
Main tasks:

- Load `flights_processed.csv`
- Detect target column from common naming variants (case-insensitive)
- Build train/validation split
- Build a `ColumnTransformer` pipeline:
  - Numeric: median imputation + standardization
  - Categorical: frequent-category imputation + one-hot encoding
- Train and compare baseline models:
  - Linear Regression
  - Random Forest Regressor
- Evaluate with RMSE, MAE, and R2
- Save best model artifact and run inference example

Reasoning behind design choices:

- Case-insensitive target detection improves robustness to schema naming differences
- Pipeline-based preprocessing avoids data leakage and keeps training/inference consistent
- Linear Regression provides an interpretable baseline
- Random Forest captures non-linear effects and interactions
- Multiple metrics provide a balanced view:
  - RMSE penalizes larger errors
  - MAE gives intuitive average absolute error
  - R2 gives variance-explained perspective

## Fast Iteration Strategy (Quick Mode)
The modeling notebook includes a quick smoke-test mode for fast validation of code and pipeline wiring on large datasets.

Quick mode behavior:

- Trains on a small sample (for example, 3000 train and 1000 validation rows)
- Uses a lighter Random Forest configuration
- Confirms end-to-end execution quickly before full-scale training

Why this matters:

- Reduces notebook feedback loop time
- Helps catch code issues early
- Improves productivity during experimentation and debugging

For final performance runs, quick mode can be disabled and full-data refit enabled.

## Current Validation Status
The full notebook flow has been validated end-to-end:

1. Imports and data loading
2. Target resolution
3. Preprocessing and split
4. Training/evaluation
5. Model artifact save
6. Inference on sample rows

A non-blocking warning about mixed dtypes appears during CSV load, but pipeline execution remains successful.

## Reproducibility and Engineering Practices
This project includes several reproducibility-oriented practices:

- Fixed random seed (`42`) where applicable
- Explicit train/validation split
- Serialized preprocessing/model artifacts via `joblib`
- Notebook sections structured by pipeline stages
- Defensive checks for missing files and missing target columns

## Limitations and Next Improvements
Planned improvements for stronger production readiness:

- Add cross-validation and hyperparameter tuning (for example, `RandomizedSearchCV`)
- Track experiments and metrics with MLflow or similar
- Add feature importance and model diagnostics (residual analysis)
- Add time-aware validation split to better mimic real deployment
- Align and centralize path configuration across all notebooks
- Add model monitoring checklist (data drift and prediction drift)

## How to Run
Run notebooks in this order:

1. `data_cleaning_preprocessing.ipynb`
2. `eda_processed_data.ipynb`
3. `flight_delay_modeling.ipynb`

Expected output is a trained pipeline artifact at:

- `processed/post_eda_best_model.joblib`

## Skills Demonstrated
This project highlights:

- Data cleaning at scale
- Feature engineering and preprocessing design
- Statistical EDA and insight communication
- Regression model development and comparison
- Reproducible artifact-based workflow
- Pragmatic iteration strategy for large data

## Author Note
This repository is structured to show practical data scientist workflow choices, not just model training. The emphasis is on reliable process design, explainability of decisions, and readiness to evolve from notebook prototype to production pipeline.
