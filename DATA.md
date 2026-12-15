## 1. Overview
Dataset Name: Crop Recommendation Dataset
Author: Atharva Ingle (Kaggle)
Context: This dataset was build by augmenting datasets of rainfall, 
         climate and fertilizer data available for India.
Link: https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset
Download date: November 9th 2026
License: Apache 2.0
File name: Crop_recommendation.csv

## 2. Feature Description
| Column | Type | Description | Unit |
| :--- | :--- | :--- | :--- |
| `N` | int | Nitrogen content ratio in soil | Unspecified (likely kg/ha or ppm) |
| `P` | int | Phosphorous content ratio in soil | Unspecified (likely kg/ha or ppm) |
| `K` | int | Potassium content ratio in soil | Unspecified (likely kg/ha or ppm) |
| `temperature` | float | Ambient temperature | °C |
| `humidity` | float | Relative humidity | % |
| `ph` | float | Soil pH value | 0–14 |
| `rainfall` | float | Rainfall amount | mm |
| `label` | string | Target crop class (22 categories) | - |

## 3. Data Quality and Preprocessing Notes
- **Metadata limitation:** The original Kaggle dataset description does not specify measurement units for `N`, `P`, and `K` (commonly reported as kg/ha or ppm in soil testing). Since tree-based models are scale-invariant and distance-based models apply `StandardScaler`, the missing unit metadata does not impact model training, though input validation in `app.py` relies on the observed dataset ranges.
- **Missing values & duplicates:** None found.
- **Zero values in `N`:** 27 samples contain `N = 0` (primarily legumes/nitrogen-fixing crops and fruits). Retained as valid domain edge cases rather than imputing.
- **Train/Test Split:** Stratified 80/20 split (`random_state=42`), saved to `data/processed/train.csv` (1,760 rows) and `data/processed/test.csv` (440 rows).
