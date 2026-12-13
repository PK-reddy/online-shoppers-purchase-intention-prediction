# Online Shoppers Purchase Intention Prediction

## Project Overview

This project develops a machine learning model to predict whether an online shopping session will result in a purchase based on visitor behaviour, browsing patterns, engagement metrics, and session characteristics.

The project covers the complete machine learning lifecycle, including exploratory data analysis, data preprocessing, feature engineering, model comparison, hyperparameter tuning, performance evaluation, and model persistence.

The final Gradient Boosting classifier achieved an accuracy of **87.57%**, a ROC-AUC score of **0.9348**, and a recall of **77.62%** on the held-out test dataset.

## Project Objectives

- Analyse online shopping behaviour and purchasing patterns.
- Identify the most influential features associated with purchases.
- Address class imbalance through appropriate evaluation metrics.
- Compare multiple machine learning classification algorithms.
- Optimise model performance through hyperparameter and threshold tuning.
- Build a reusable prediction pipeline for unseen shopping sessions.

## Dataset

The project uses the Online Shoppers Purchasing Intention Dataset from the UCI Machine Learning Repository.

[View Original Dataset](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset)

| Attribute | Details |
|---|---|
| Total Records | 12,330 |
| Total Columns | 18 |
| Input Features | 17 |
| Target Variable | Revenue |
| Purchase Sessions | 1,908 |
| Non-Purchase Sessions | 10,422 |
| Purchase Rate | 15.47% |
| Missing Values | 0 |
| Exact Duplicate Records | 125 |
| Problem Type | Binary Classification |

### Target Variable

- **Revenue = 1** — The customer completed a purchase.
- **Revenue = 0** — The customer did not complete a purchase.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming and data analysis |
| Pandas | Data manipulation and preprocessing |
| NumPy | Numerical computations |
| Matplotlib | Data visualisation |
| Seaborn | Statistical visualisation |
| Scikit-learn | Machine learning and model evaluation |
| Joblib | Model persistence and reloading |
| Jupyter Notebook | Interactive development and documentation |

## Project Workflow

### 1. Exploratory Data Analysis (EDA)

- Dataset structure and statistical summaries
- Missing value and duplicate detection
- Target variable distribution
- Numerical and categorical feature analysis
- Correlation analysis
- Visitor behaviour analysis
- Monthly purchasing patterns
- Feature distributions and outlier analysis

### 2. Data Preprocessing

- Stratified train-validation-test splitting
- Numerical feature standardisation
- Categorical feature encoding using OneHotEncoder
- ColumnTransformer implementation
- Scikit-learn preprocessing pipelines
- Training-based feature calculations to minimise data leakage

### Dataset Split

| Dataset | Percentage | Records |
|---|---:|---:|
| Training | 70% | 8,631 |
| Validation | 15% | 1,849 |
| Testing | 15% | 1,850 |
| Total | 100% | 12,330 |

A random state of 42 is used for reproducibility.

### 3. Feature Engineering

Seven additional features were created to capture customer engagement and browsing behaviour.

| Feature | Description |
|---|---|
| TotalPages | Total number of pages visited |
| TotalDuration | Total time spent across page types |
| AvgDurationPerPage | Average time spent per page |
| ProductPageRatio | Proportion of product-related pages |
| AdminPageRatio | Proportion of administrative pages |
| InfoPageRatio | Proportion of informational pages |
| LowEngagementFlag | Identifies sessions with above-median bounce and exit rates |

### 4. Machine Learning Models

Six classification algorithms were trained and compared against a baseline model.

- Dummy Classifier (Baseline)
- Logistic Regression
- K-Nearest Neighbours (KNN)
- Decision Tree Classifier
- Random Forest Classifier
- Support Vector Machine (SVM)
- Gradient Boosting Classifier

Gradient Boosting was selected for further optimisation and final evaluation.

### 5. Model Optimisation

The selected model was optimised using:

- GridSearchCV
- Hyperparameter tuning
- Cross-validation
- Decision threshold optimisation
- Feature importance analysis
- Error analysis
- Feature ablation experiments
- Duplicate-record sensitivity analysis

### Best Hyperparameters

| Parameter | Value |
|---|---:|
| Learning Rate | 0.05 |
| Maximum Depth | 3 |
| Number of Estimators | 100 |
| Classification Threshold | 0.24 |

## Model Performance

### Final Test Results

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 87.57% |
| Precision | 57.22% |
| Recall | 77.62% |
| F1-Score | 0.6588 |
| ROC-AUC | 0.9348 |
| PR-AUC | 0.7408 |

### Threshold Optimisation Results

The following results were obtained on the validation dataset.

| Metric | Default Threshold (0.50) | Optimised Threshold (0.24) |
|---|---:|---:|
| Precision | 70.67% | 57.88% |
| Recall | 55.59% | 74.48% |
| F1-Score | 0.6223 | 0.6514 |

Lowering the classification threshold improved the model's ability to identify potential buyers while increasing false-positive predictions.

F1-score was selected as the primary evaluation metric because approximately 84.5% of shopping sessions resulted in no purchase.

### Cross-Validation Results

| Metric | Value |
|---|---:|
| Cross-Validation Folds | 5 |
| Mean F1-Score | 0.6753 |
| Standard Deviation | 0.0171 |

## Feature Importance

Permutation importance analysis identified the following influential predictors.

| Rank | Feature |
|---:|---|
| 1 | PageValues |
| 2 | Month |
| 3 | ExitRates |
| 4 | BounceRates |
| 5 | ProductRelated |

### Feature Ablation Analysis

An additional experiment evaluated the model's dependency on PageValues.

| Model Configuration | Validation F1 | ROC-AUC |
|---|---:|---:|
| With PageValues | 0.6514 | 0.9201 |
| Without PageValues | 0.3983 | 0.7498 |

Removing PageValues substantially reduced predictive performance, demonstrating the model's dependence on this feature.

Its availability at prediction time should be verified before deploying the model in a real-time environment.

## Key Insights

- Approximately 15.47% of online shopping sessions resulted in purchases.
- PageValues was the strongest predictor of purchasing behaviour.
- November and October recorded the highest purchase rates in the dataset.
- Bounce rates and exit rates were strongly correlated.
- Decision threshold optimisation substantially improved recall.
- Engineered features increased validation recall, although the original feature set achieved a slightly higher validation F1-score.
- The model identified approximately 78% of actual purchasing sessions in the test dataset.

## Business Applications

The model could support several e-commerce applications:

- Customer purchase propensity scoring
- Personalised marketing campaigns
- Targeted promotional offers
- Customer engagement analysis
- Conversion rate optimisation
- Website experience improvement
- Marketing resource allocation

## Project Files

| File | Description |
|---|---|
| `25209399_OnlineShoppersPurchaseIntention.ipynb` | Complete machine learning notebook |
| `25209399_OnlineShoppersPurchaseIntention.html` | Exported analysis and visualisations |
| `online_shoppers_intention.csv` | Original dataset |
| `cleaned_online_shoppers_intention.csv` | Prepared dataset |
| `train.csv` | Training dataset |
| `valid.csv` | Validation dataset |
| `test.csv` | Testing dataset |
| `final_model_gradient_boosting.joblib` | Trained model package with preprocessing and prediction configuration |
| `requirements(1).txt` | Python dependencies |

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/online-shoppers-purchase-intention-prediction.git
cd online-shoppers-purchase-intention-prediction
```

Replace `YOUR_USERNAME` with your GitHub username.

### 2. Create a Virtual Environment

```bash
python3 -m venv .venv
```

### 3. Activate the Virtual Environment

**macOS / Linux**

```bash
source .venv/bin/activate
```

**Windows**

```bash
.venv\Scripts\activate
```

### 4. Install Dependencies

```bash
python -m pip install -r "requirements(1).txt"
```

### 5. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open the following notebook and execute the cells sequentially.

```text
25209399_OnlineShoppersPurchaseIntention.ipynb
```

## Model Persistence and Prediction

The final model is saved using Joblib.

```python
import joblib

model_package = joblib.load(
    "final_model_gradient_boosting.joblib"
)

model = model_package["model"]
threshold = model_package["threshold"]

print("Classification Threshold:", threshold)
```

The saved model package contains:

- Trained Gradient Boosting pipeline
- Optimised classification threshold
- Numerical and categorical feature lists
- Original input schema
- Training-derived engagement thresholds
- Final evaluation metrics

The notebook includes a `predict_from_raw_data()` helper function that accepts the original 17 predictor columns and returns purchase probabilities and predicted classes.

## Limitations

- The dataset contains a significant class imbalance.
- The model depends heavily on PageValues.
- Exact duplicate records were retained in the primary workflow and investigated separately.
- The dataset does not contain unique session identifiers.
- Threshold optimisation involves a trade-off between precision and recall.
- Performance on future shopping sessions requires further validation.

## Future Improvements

- Experiment with XGBoost, LightGBM, and CatBoost.
- Evaluate alternative class imbalance handling techniques.
- Implement SHAP for model explainability.
- Develop an interactive Streamlit prediction dashboard.
- Deploy the trained model using FastAPI.
- Introduce model monitoring and data drift detection.
- Evaluate performance using time-based validation.

## Author

**Pavan Kalyan Reddy Vallabureddy**

MSc Information Systems  
University College Dublin, Ireland
