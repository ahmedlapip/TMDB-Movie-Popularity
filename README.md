# Movie Popularity Prediction

In this project, we worked on predicting movie popularity using TMDB data. We approached the problem in two phases: predicting the popularity score using regression, then predicting the popularity level using classification.

One of the main challenges was the quality of the data. Many movies had missing information, so part of the work was to improve the dataset before comparing the models.

## Data preparation and feature engineering

- Filled missing movie information using IMDb and the TMDB API.
- Cleaned duplicate records, missing values and outliers.
- Extracted features from release dates, genres, production information and movie descriptions.
- Used weighted ratings, log transformations and feature selection.
- Explored emotion and sentiment features from movie text using the NRC emotion intensity and VAD lexicons.

## Experiments and results

The notebooks compare linear models and tree-based models, including Ridge, Lasso, ElasticNet, Random Forest, XGBoost and LightGBM, across the two phases.

| Task | Best model in the saved comparison | Test result |
| --- | --- | --- |
| Regression | LightGBM | R² = 0.7958 |
| Classification | XGBoost | Accuracy = 85.27%, weighted F1 = 0.8376 |

The regression comparison uses 207,585 test samples; the classification comparison uses 209,408 test samples. Both notebooks use an 80/20 split, with stratification in the classification phase. These are the results recorded in the notebooks, not a separate external benchmark.

## Repository structure

| File | Description |
| --- | --- |
| [CS_24_phase_1.ipynb](CS_24_phase_1.ipynb) | Data preparation, feature engineering and regression experiments |
| [CS_24_Phase_2.ipynb](CS_24_Phase_2.ipynb) | Classification experiments and model comparison |
| [fill_sentiment_features.ipynb](fill_sentiment_features.ipynb) | Emotion and sentiment feature extraction |
| [test_script_phase_1.py](test_script_phase_1.py) | Regression evaluation |
| [test_script_phase_2.py](test_script_phase_2.py) | Classification evaluation |
| [server.py](server.py) | Project server |
| [Project report](Movie%20Popularity%20Prediction.pdf) | Further details about the project |

## Reproducing the experiments

Start with the notebooks for Phase 1 and Phase 2. The original training and test datasets and saved model artifacts are not included in this repository; the evaluation scripts expect these files locally. The notebooks include the saved experiment outputs.

## Limitations

The models use information such as vote counts and revenue, which may be available only after a movie is released. These results should therefore not be interpreted as pre-release popularity forecasts. A separate experiment using only information available before release would be needed to evaluate that problem.
