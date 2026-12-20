# Forest Cover Type Classification

Predicting the dominant tree cover type (7 classes) of 30 m x 30 m forest patches from cartographic
and environmental variables, using the UCI Covertype dataset (581,012 patches, 54 raw features).

## Results (held-out test set, 116,203 patches)

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Majority-class baseline | 0.488 | n/a |
| Random Forest | 0.953 | 0.916 |
| **XGBoost (tuned)** | **0.952** | **0.923** |

Balanced accuracy 0.934, MCC 0.923. Trained on 139,442 rows.

## Approach
1. Data audit and EDA (class imbalance, elevation bands, one-hot integrity)
2. Stratified train/test split; test set locked until the end
3. Feature engineering (hydrology distances, aspect as sin/cos, soil and wilderness ids)
4. Model comparison with stratified cross-validation (Logistic Regression, Random Forest, Extra Trees)
5. XGBoost with early stopping, class-weight test and randomised hyperparameter search
6. Evaluation with macro-F1, confusion matrix, permutation importance, error analysis
7. Deployment: single sklearn pipeline, `predict.py` CLI and a Streamlit demo (`app.py`)

## Project structure
- `Forest_Cover_Type_Advanced.ipynb`: full analysis
- `features.py`: feature engineering used by the model
- `predict.py`, `app.py`: command-line and web prediction
- `models/`: saved pipeline, metrics, feature ranges
- `figures/`: plots used in the analysis

## Run it
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python predict.py sample_input.csv
```

## Limitations
Neighbouring patches are spatially correlated, so a random split is optimistic compared with
predicting a new region. A spatial hold-out would give a more conservative estimate.
