# TMDB Movie Popularity Prediction

A concise project for predicting movie popularity using TMDB data, feature engineering, and regression models.

## Project Summary

- Predict movie popularity from TMDB data using cleaned metadata, text-based features, and emotional analysis.
- Fill missing values from IMDb and TMDB sources to improve data quality.
- Use feature engineering such as release date extraction, text counts, weighted ratings, and log transforms.
- Compare regression models like Linear Regression, Ridge, Lasso, ElasticNet, RandomForest, XGBoost, and LightGBM.
- Also explore a classification stage in Phase 2 with LightGBM and other classifiers.

## Key Highlights

- Data cleaning includes duplicate removal, null handling, and outlier cutoff at the 99th percentile for popularity.
- Major predictors: `vote_count`, `vote_average`, `runtime`, `revenue`, and emotional/text features.
- Best regression performance reached around **0.79 test R2** after strong data quality improvements.
- Classification performance reached around **85% accuracy** in Phase 2.

## Data Workflow

1. Load the main dataset from `Filled_dataset.csv`.
2. Fill missing genres and other fields using IMDb manual data and TMDB API calls.
3. Remove or impute missing values for critical features.
4. Engineer features from release date, overview text, genres, production metadata, and ratings.
5. Train and compare multiple models with cross-validation and hyperparameter tuning.

## Files in This Repository

- `CS_24_phase_1.ipynb` — Phase 1 analysis, regression modeling, and feature engineering.
- `CS_24_Phase_2.ipynb` — Phase 2 work with classification and model tuning.
- `fill_sentiment_features.ipynb` — Sentiment/emotion feature extraction from movie text.
- `server.py` — Project server script.
- `test_script_phase_1.py` — Phase 1 tests.
- `test_script_phase_2.py` — Phase 2 tests.
- `NRC-Emotion-Intensity-Lexicon-v1.txt` — Emotion lexicon used for feature creation.
- `NRC-VAD-Lexicon-v2.1.txt` — Valence-Arousal-Dominance lexicon used in analysis.

## How to Use

- Open the notebooks in order: `CS_24_phase_1.ipynb`, then `CS_24_Phase_2.ipynb`.
- Run the preprocessing, feature engineering, and model training cells.
- Review results and comparisons in each notebook.

## Conclusion

This project demonstrates how movie popularity can be predicted by combining data engineering, feature selection, NLP-derived emotion features, and multiple regression techniques.
