# MoveEasy Delivery Rating Prediction — AIAP Batch 24

**Full Name:** Gladwyn Tay Jin Hong  
**Email:** [YOUR EMAIL FROM APPLICATION FORM]  
**NRIC (last 4):** 214I

---

## Folder Structure

```
aiap24-Gladwyn-Tay-Jin-Hong-214I/
├── README.md                   # This file
├── eda.ipynb                   # Task 1: EDA notebook
├── config.json                 # Pipeline configuration (models, params, paths)
├── run.sh                      # Task 3: Pipeline runner
├── requirements.txt            # Python dependencies
├── decision_log.md             # Task 2: Decision log
├── prompt_chat_history.md      # Task 4: AI assistant chat history
├── data/                       # Place delivery.db here (NOT committed to repo)
│   └── delivery.db
└── src/
    ├── main.py                 # Pipeline entry point — run this
    ├── connect.py              # Database connection via SQLite
    ├── parameter.py            # Config loader and validator
    ├── preprocessing.py        # Cleaning, feature engineering, encoding, splitting
    ├── model.py                # Model training and evaluation
    └── log.py                  # Logging setup utilities
```

---

## Instructions

### 1. Set up the database

Download `delivery.db` from the assessment URL and place it in the `data/` folder:

```
data/delivery.db
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the pipeline

```bash
bash run.sh
```

To specify a custom config path:

```bash
bash run.sh --config config.json
```

### 4. Modify parameters

All model types, hyperparameters, and preprocessing settings are in `config.json`. No code changes needed.

**To change which models run**, edit `model.models_to_run`:

```json
"models_to_run": ["linear_regression", "decision_tree", "gradient_boosting", "random_forest"]
```

**Supported model keys:** `linear_regression`, `ridge`, `lasso`, `decision_tree`, `gradient_boosting`, `random_forest`

**To change hyperparameters**, edit the matching block, e.g.:

```json
"random_forest": {
    "n_estimators": 200,
    "max_depth": 12,
    "random_state": 42
}
```

**To change the train/test split:**

```json
"preprocessing": {
    "test_size": 0.3,
    "random_state": 42
}
```

---

## Pipeline Design and Logical Flow

```
delivery.db (SQLite)
       │
       ▼
 connect.py          — load_data(db_path)
                       Reads feedback and deliveries tables via sqlite3.
                       Returns two raw DataFrames.
       │
       ▼
 preprocessing.py    — Preprocessor.fit_transform()
   ├─ _merge()              Left-join deliveries ← feedback on delivery_id
   ├─ _standardise()        Fix typos in branch/parcel_category/vehicle_type; normalise casing
   ├─ _engineer_features()  Extract delay_minutes, pickup_to_delivery_hours, is_late from datetimes
   ├─ _drop_ids_and_irrelevant()  Remove ID cols, datetime cols, recipient_postal_code, comment
   ├─ _impute()             Mode for categoricals, mean for numericals; drop rows missing rating
   └─ _encode()             One-hot encode categorical columns; train/test split
       │
       ▼
  model.py           — ModelTrainer.run()
   ├─ _build_model()        Instantiate sklearn estimator from config registry
   ├─ model.fit()           Train on X_train, y_train
   ├─ _evaluate()           Compute MAE, RMSE, R² on train and test sets
   └─ feature_importance()  Top-N feature importances for tree-based models
       │
       ▼
   log.py            — log_experiment()
                       Write structured JSON record of params + metrics to ml_experiments.log
```

---

## EDA Key Findings

Full analysis with visualisations is in `eda.ipynb`. Summary of findings that shaped the pipeline:

| Finding | Impact on Pipeline |
|---|---|
| Rating distribution skews positive (5 most common) | Regression task; MAE as primary metric |
| Average rating declining month-over-month | Confirms business problem; no temporal target leakage |
| `num_stops_on_route` negatively correlated with rating | Retained as numeric feature |
| `driver_experience_months` slightly positively correlated | Retained as numeric feature |
| Branch differences in average rating (~0.3 star spread) | `branch` one-hot encoded |
| Evening deliveries attract lower ratings | Motivated `delay_minutes` and `is_late` features |
| Typos in `branch`, `parcel_category`, `vehicle_type` | Corrected via mapping dict before encoding |
| `comment` column: high null rate, free text | Dropped from main pipeline; handled in `nlp.py` |
| `recipient_postal_code` redundant with `branch` | Dropped |

**Engineered features (derived from datetime columns before they are dropped):**
- `delay_minutes` — difference between actual and promised delivery time (positive = late)
- `pickup_to_delivery_hours` — total handling time from pickup to delivery
- `is_late` — binary flag: 1 if delivery was late, else 0

---

## Feature Processing

| Feature | Type | Processing |
|---|---|---|
| `branch` | Categorical | Typo correction (`Noth`→`North`, `Cnetral`→`Central`) → uppercase → one-hot encode |
| `parcel_category` | Categorical | Typo correction → uppercase → one-hot encode |
| `vehicle_type` | Categorical | Strip whitespace → uppercase → one-hot encode; missing → mode |
| `delivery_priority` | Categorical | One-hot encode |
| `payment_method` | Categorical | One-hot encode; missing → mode |
| `parcel_weight_kg` | Numeric | Coerce to numeric; missing → mean |
| `parcel_value_sgd` | Numeric | Coerce to numeric; missing → mean |
| `num_stops_on_route` | Numeric | Coerce to numeric; missing → mean |
| `driver_experience_months` | Numeric | Coerce to numeric; missing → mean |
| `distance_km` | Numeric | Kept as-is |
| `delay_minutes` *(engineered)* | Numeric | `delivery_datetime − promised_delivery_datetime` in minutes; clipped ±1440 min |
| `pickup_to_delivery_hours` *(engineered)* | Numeric | `delivery_datetime − pickup_datetime` in hours; clipped 0–72 hrs |
| `is_late` *(engineered)* | Binary | 1 if `delay_minutes > 0`, else 0 |
| `recipient_postal_code` | Dropped | Geographically redundant with `branch` |
| `comment` | Dropped | Free text; handled in NLP module |
| All `*_id` columns | Dropped | Non-predictive identifiers |
| All `*datetime` columns | Dropped | After feature extraction |

---

## Model Choice and Explanation

The prediction task is **regression** — predicting a continuous rating on a 1–5 scale. Four models are compared in each run:

| Model | Rationale |
|---|---|
| **Linear Regression** | Interpretable baseline. Establishes whether linear relationships between features and rating are sufficient. Serves as a lower-bound reference. |
| **Decision Tree** | Captures non-linear feature interactions without feature scaling. Useful for identifying rule-based patterns (e.g., late + fragile → low rating). Prone to overfitting — monitored via train/test MAE gap. |
| **Gradient Boosting** | Sequentially corrects errors of prior trees. Typically strong on structured tabular data with heterogeneous feature types. Slower to train but often the best single-model performer. |
| **Random Forest** | Ensemble of decorrelated trees. Robust to noise and less prone to overfitting than a single decision tree. Provides reliable feature importances for interpretability. |
| lasso | reduces coefficency and removes unnecasary factors |

The best model is selected automatically by lowest test MAE and reported at the end of each run.

---

## Evaluation Metrics

| Metric | Formula | Why Used |
|---|---|---|
| **MAE** *(primary)* | Mean of \|actual − predicted\| | Measures average error in rating units (1–5 scale). Directly interpretable: "predictions are off by X stars on average." Robust to outliers. |
| **RMSE** | √(Mean of (actual − predicted)²) | Penalises large errors more heavily. Important for catching systematic failures — e.g., consistently predicting 3 when actual rating is 1. |
| **R²** | 1 − SS_res/SS_tot | Proportion of rating variance explained by the model. Useful for comparing overall fit quality across models. |

MAE is the primary metric because it is interpretable to a non-technical stakeholder ("the model predicts within 0.4 stars on average") and matches the business framing of rating on a 1–5 scale.

---

## Deployment Considerations

- **Feature latency:** `delay_minutes` requires `delivery_datetime`, which is only known post-delivery. For real-time dispatch prioritisation, a proxy model (predicting delay from pre-dispatch features like route stops, distance, vehicle type) would be required in production.
- **Data drift:** Customer behaviour and delivery patterns shift over time. A monitoring strategy — scheduled retraining, feature drift alerts — should be implemented.
- **Model serialisation:** The best model can be saved with `joblib` and served via a REST API integrated into MoveEasy's dispatch system.
- **Fairness:** `driver_id` is excluded from features to avoid penalising specific individuals without broader context. `driver_experience_months` is used instead as an interpretable proxy.
- **Class imbalance (future):** If the task is reformulated as a binary risk classifier (high/low rating), class weighting or oversampling (SMOTE) may be needed given the skew toward rating 5.
- **Temporal split:** The current pipeline uses random train/test split. In production, a time-based split (train on past, test on future) is more realistic and avoids temporal leakage.
