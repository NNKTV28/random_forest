# Random Forest — Predicting Diabetes

## Overview
This project builds a **Random Forest Classifier** to predict diabetes, improving upon the [Decision Tree project](https://github.com/NNKTV28/decision_tree). Uses the same Pima Indians Diabetes Database with identical preprocessing.

## Dataset
- **Source:** National Institute of Diabetes and Digestive and Kidney Diseases
- **768 patients**, 8 features, 1 binary target (Outcome)
- Features: Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age
- Preprocessing: zeros in Glucose, BloodPressure, SkinThickness, Insulin, BMI replaced with column medians

## Methodology
1. Decision Tree baseline (from previous project) as reference
2. Random Forest baseline (100 trees, default params)
3. Hyperparameter analysis:
   - **n_estimators** (10–500): AUC plateaus around 100 trees
   - **max_depth** (2–None): CV AUC peaks at depth 5–7
   - Heatmap of n_estimators × max_depth combinations
4. **GridSearchCV** optimization (n_estimators, max_depth, min_samples_leaf, min_samples_split, class_weight)
5. Model saved with pickle

## Results
| Model | Train Acc | Test Acc | Test F1 | AUC-ROC |
|-------|-----------|----------|---------|---------|
| Decision Tree (optimized) | 0.7622 | 0.7143 | 0.6765 | 0.8049 |
| Random Forest (baseline) | 1.0000 | 0.7792 | 0.6531 | 0.8192 |
| **Random Forest (optimized)** | **0.8436** | **0.7403** | **0.5833** | **0.8067** |

**Best Parameters:** n_estimators=300, max_depth=5, min_samples_leaf=5, min_samples_split=2, class_weight=None

## Key Findings
- **Glucose** remains the dominant predictor (39% importance in RF vs 54% in DT)
- Random Forest distributes importance more evenly across features — all 8 features contribute
- RF baseline overfits (100% train accuracy) but still outperforms DT on test AUC
- GridSearchCV with max_depth=5 controls overfitting (84% train accuracy)
- The RF achieves a modest AUC improvement over the Decision Tree (+0.0018)

## Project Structure
```
random_forest/
├── data/
│   ├── raw/diabetes.csv
│   ├── interim/
│   └── processed/
├── models/random_forest_diabetes.pkl
├── src/
│   ├── explore.ipynb
│   └── app.py
├── requirements.txt
└── README.md
```

## Usage
```bash
pip install -r requirements.txt
python src/app.py
```
