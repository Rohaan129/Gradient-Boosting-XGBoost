# Rossmann Store Sales Prediction with Gradient Boosting and XGBoost

A notebook-based machine learning project that explores **Gradient Boosting** and **XGBoost** for forecasting daily sales across Rossmann stores using the Kaggle Rossmann Store Sales dataset.

## Project overview

Rossmann operates drug stores across several European countries. The goal of the Kaggle competition is to predict the `Sales` value for each store/date record in the test dataset.

This project covers:

- Loading and joining the sales and store-information datasets
- Exploratory data analysis (EDA)
- Date-based feature engineering
- Handling missing values and categorical features
- Training an `XGBRegressor`
- Evaluating models with RMSE
- K-Fold cross-validation and model ensembling
- Hyperparameter experiments, including `n_estimators`, `max_depth`, `learning_rate`, `subsample`, `colsample_bytree`, `gamma`, and `min_child_weight`
- Generating a Kaggle-style `submission.csv`
- Saving the trained model and preprocessing metadata with Joblib

## Repository contents

```text
Gradient_Boosting_XGBoost/
├── Gradient_Boosting_XGBoost.ipynb
├── README.md
├── requirements.txt
├── .gitignore
└── (Kaggle data files - download separately)
```

## Dataset

The notebook uses the **Rossmann Store Sales** dataset from Kaggle:

https://www.kaggle.com/competitions/rossmann-store-sales/data

Download and place these four files in the same directory as the notebook:

- `train.csv`
- `test.csv`
- `store.csv`
- `sample_submission.csv`

The dataset is not included in this repository. You may need to sign in to Kaggle and accept the competition rules before downloading it. Please follow Kaggle's terms and conditions when using or redistributing the data.

## Setup

The notebook was authored with Python 3.9. A virtual environment is recommended.

### Windows

```powershell
# Open a terminal in the project directory
py -3.9 -m venv .venv

# Activate the environment
.venv\Scripts\activate

# Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# Start Jupyter
jupyter notebook
```

### macOS / Linux

```bash
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
jupyter notebook
```

Open `Gradient_Boosting_XGBoost.ipynb` and run the cells in order.

## Workflow in the notebook

1. Load the Rossmann sales, store, test, and sample-submission CSV files.
2. Merge store-level attributes into the training and test data.
3. Explore sales patterns, missing values, promotions, store types, weekdays, and store-open status.
4. Engineer calendar, competition-duration, and promotion-related features.
5. Prepare numerical and categorical features.
6. Train and evaluate an XGBoost regression model using RMSE.
7. Explore K-Fold validation and hyperparameter settings.
8. Fit a final model, generate test predictions, and prepare the submission file.
9. Save the model and preprocessing metadata using Joblib.

## Important notebook check before generating a submission

In the final prediction section, the notebook trains `final_model` but the following prediction cell currently calls `model.predict(X_test)`. To use the final tuned model, change that line to:

```python
test_preds = final_model.predict(X_test)
```

Also review the notebook's validation design before treating cross-validation results as an unbiased estimate: preprocessing objects are prepared before the K-Fold loop. For a stricter evaluation, fit imputation, scaling, and encoding separately inside each fold (for example, with a scikit-learn `Pipeline`/`ColumnTransformer`).

These are reproducibility/evaluation notes, not claims that the notebook has been fully production-hardened.

## Outputs

Running the notebook may create files such as:

- `submission.csv`
- `rossmann_xgb_model.joblib`
- `encoder.joblib`
- `preprocessing.joblib`
- `rossmann_pipeline.joblib`

Generated model files and submissions are excluded from Git by the `.gitignore` file. Add them deliberately only if you have a reason to version them.

## Notes

- The notebook uses `XGBRegressor` for a regression task; the target is `Sales`.
- RMSE (Root Mean Squared Error) is used to compare prediction errors. Lower RMSE is better.
- Results depend on the dataset, environment, feature preparation, and validation split.
- This repository currently contains the notebook and setup documentation; it does not include a deployed web application or API.

## Acknowledgements

- Dataset: [Kaggle - Rossmann Store Sales](https://www.kaggle.com/competitions/rossmann-store-sales)
- Gradient boosting implementation: [XGBoost documentation](https://xgboost.readthedocs.io/)
