# Crop Recommendation System

A machine learning classification project that recommends the most suitable crop based on soil nutrients (N,P,K,pH) and weather conditions (temperature, humidity, rainfall).

## Key Results
- **Dataset:** 2,200 samples across 22 crop varieties.
- **Best Model:** Random Forest Classifier ('max_depth=12')
- **Performance:** ~99.5% accuracy and macro F1-score on the held-out test set (440 samples), outperforming baseline models (Logistic Regression, KNN, SVM, Decision Tree).

## Project Structure
```text
├── data/
│   ├── raw/             # Original dataset
│   └── processed/       # Stratified train/test splits
├── notebooks/
│   ├── 01_data_quality_cleaning.ipynb
│   └── 02_modeling.ipynb
├── src/
│   ├── train.py         # Model training and artifact serialization
│   └── predict.py       # Inference logic
├── models/              # Saved model (.joblib)
├── tests/               # Unit tests
├── app.py               # Streamlit web app demo
└── DATA.md              # Data dictionary and preprocessing notes

## Data Quality & Preprocessing Notes
- **Metadata limitation:** The original Kaggle dataset description does not specify measurement units for `N`, `P`, and `K` (commonly reported as kg/ha or ppm in soil testing). Since tree-based models are scale-invariant and distance-based models apply `StandardScaler`, the missing unit metadata does not impact model training, though input validation in `app.py` relies on the observed dataset ranges.
- **Missing values & duplicates:** None found.
- **Zero values in `N`:** 27 samples contain `N = 0` (primarily legumes/nitrogen-fixing crops and fruits). Retained as valid domain edge cases rather than imputing.
- **Train/Test Split:** Stratified 80/20 split (`random_state=42`).