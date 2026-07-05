# Spaceship Titanic Classification

A clean, tested baseline pipeline for Kaggle's Spaceship Titanic competition. It
handles missing numeric and categorical values, one-hot encodes mixed features,
trains a standardized nearest-centroid classifier, and writes a valid submission.

## Data

Competition data is not redistributed. Place `train.csv` and `test.csv` in `data/`.

```powershell
python -m pip install -r requirements.txt
python src/spaceship_pipeline.py --data-dir data --output submission.csv
python -m unittest discover -s tests -v
```

The original notebooks are retained as advanced experiments requiring Kaggle's
full environment and optional packages such as CatBoost, LightGBM, and SHAP.
