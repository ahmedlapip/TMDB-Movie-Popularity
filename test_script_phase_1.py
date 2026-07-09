import pandas as pd
import numpy as np
import pickle
import re
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

def multi_label_one_hot(df, col, top_n):

    lists = (
        df[col]
        .fillna("")
        .apply(lambda x: [i.strip() for i in str(x).split(",") if i.strip()])
    )

    df[f"{col}_count"] = lists.apply(len)

    for val in lists.explode().value_counts().head(top_n).index:

        clean = (
            val.replace(" ", "_")
               .replace("&", "and")
               .replace(".", "")
               .replace("-", "_")
        )

        df[f"{col}_{clean}"] = lists.apply(lambda x: int(val in x))

    return df.drop(columns=col)

def preprocess(df, artifacts):

    df = df.copy()

    df['genres'] = df['genres'].fillna('Unknown').astype(str)
    df['genres_list'] = df['genres'].apply(
        lambda x: [g.strip() for g in re.sub(r"[\[\]'\" ]", "", x).split(',') if g.strip()]
    )
    genres = artifacts['multi_label_binarizer'].transform(df['genres_list'])
    genres_df = pd.DataFrame(
        genres,
        columns=artifacts['multi_label_binarizer'].classes_,
        index=df.index
    )
    df = pd.concat([df, genres_df], axis=1)
    df.drop(columns=['genres', 'genres_list'], inplace=True)

    df['release_date'] = pd.to_datetime(df['release_date'], errors='coerce')
    df['year'] = df['release_date'].dt.year
    df['month'] = df['release_date'].dt.month
    df['day'] = df['release_date'].dt.day
    df['dayofweek'] = df['release_date'].dt.dayofweek
    df.drop(columns='release_date', inplace=True)

    df['budget'] = df['budget'].replace(0, np.nan)
    df['revenue'] = df['revenue'].replace(0, np.nan)
    df.loc[df['runtime'] <= 0, 'runtime'] = np.nan
    df['nulls_count'] = df.isnull().sum(axis=1)
    df['runtime'] = df['runtime'].fillna(artifacts['runtime_median'])
    df['log_runtime'] = np.log1p(df['runtime'])
    df.drop(columns='runtime', inplace=True)

    quality_order = {
        'real_confident': 4,
        'real_likely': 3,
        'stub_legitimate': 2,
        'stub_uncertain': 1,
        'spam_likely': 0,
        'spam_confident': -1
    }
    df['quality_encoded'] = df['quality'].map(quality_order)
    df.drop(['quality'], inplace=True, axis=1)

    for col in ['overview', 'tagline']:
        df[f"cnt_{col}"] = df[col].fillna('').str.split().str.len()

    obj_cols = df.select_dtypes(include='object').columns
    mutli_cat_cols = obj_cols[obj_cols.str.contains(
        'genres|production_companies|production_countries|spoken_languages'
    )]
    for col in mutli_cat_cols:
        df[f"cnt_{col}"] = df[col].fillna('').apply(lambda x: len(x.split(',')) if x else 0)

    for col in ['theatrical', 'adult']:
        df[col] = (df[col].astype(str).map({'True': 1, 'False': 0}).fillna(0).astype(int))

    num_original_languages = 5
    df["original_language"] = df["original_language"].fillna("Unknown").astype(str).str.strip()
    top_langs = df["original_language"].value_counts().head(num_original_languages).index
    df["original_language"] = df["original_language"].where(df["original_language"].isin(top_langs), "Other")
    lang_dummies = pd.get_dummies(df["original_language"], prefix="original_language")
    df = pd.concat([df, lang_dummies.set_index(df.index)], axis=1)
    df.drop(columns=["original_language"], inplace=True)

    dummies = pd.get_dummies(df['status'], drop_first=True)
    df = pd.concat([df, dummies.set_index(df.index)], axis=1)
    df.drop('status', axis=1, inplace=True)

    df.drop(columns=[
        'id',
        'title',
        'original_title',
        'poster_path',
        'backdrop_path',
        'overview',
        'tagline',
        'homepage',
        'imdb_id'
    ], inplace=True)

    df = multi_label_one_hot(df, 'production_companies', 25)
    df = multi_label_one_hot(df, 'production_countries', 5)
    df = multi_label_one_hot(df, 'spoken_languages', 5)

    v = df['vote_count']
    R = df['vote_average']
    m = 100
    df['weighted_rating'] = (
        (v / (v + m)) * R
        + (m / (v + m)) * artifacts['C_train']
    )
    df=df.drop(columns=[])
    scale_cols = ['nulls_count', 'cnt_overview', 'cnt_tagline']
    df[scale_cols] = artifacts['standard_scaler'].transform(df[scale_cols])

    return df


with open("movie_popularity_artifacts.pkl", "rb") as f:
    artifacts = pickle.load(f)

pipeline = artifacts['pipeline']

df = pd.read_csv("test_data.csv", low_memory=False)

X = preprocess(df, artifacts)

expected_cols = pipeline.named_steps['preprocessor'].feature_names_in_

for col in expected_cols:
    if col not in X.columns:
        X[col] = 0

X = X[expected_cols]

y_pred = pipeline.predict(X)
 
y_true = df['popularity']

mae = mean_absolute_error(y_true, y_pred)
mse = mean_squared_error(y_true, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_true, y_pred)

print("\n" + "="*30)
print("METRICS EVALUATION")
print("="*30)

print(f"Test  -> MAE: {mae:.4f} | MSE: {mse:.4f} | RMSE: {rmse:.4f} | R2: {r2:.4f}")

plt.figure(figsize=(12, 9))
sns.scatterplot(x=y_true, y=y_pred)
plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--')
plt.title('Actual vs Predicted')
plt.xlabel('Actual')
plt.ylabel('Predicted')
plt.show()