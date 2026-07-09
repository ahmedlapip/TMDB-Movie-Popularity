import streamlit as st
import pandas as pd
import numpy as np
import pickle
import re
import os
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, classification_report, confusion_matrix, f1_score
)

# ==========================================
# 1. DIRECTORY SETUP
# ==========================================
for folder in ['Files', 'Regression', 'Classification']:
    os.makedirs(folder, exist_ok=True)

# ==========================================
# 2. SHARED & TASK-SPECIFIC FUNCTIONS
# ==========================================
def multi_label_one_hot(df, col, top_n):
    lists = df[col].fillna("").apply(lambda x: [i.strip() for i in str(x).split(",") if i.strip()])
    df[f"{col}_count"] = lists.apply(len)
    for val in lists.explode().value_counts().head(top_n).index:
        clean = val.replace(" ", "_").replace("&", "and").replace(".", "").replace("-", "_")
        df[f"{col}_{clean}"] = lists.apply(lambda x: int(val in x))
    return df.drop(columns=col)

def preprocess_reg(df, artifacts):
    df = df.copy()
    df['genres'] = df['genres'].fillna('Unknown').astype(str)
    df['genres_list'] = df['genres'].apply(lambda x: [g.strip() for g in re.sub(r"[\[\]'\" ]", "", x).split(',') if g.strip()])
    genres = artifacts['multi_label_binarizer'].transform(df['genres_list'])
    genres_df = pd.DataFrame(genres, columns=artifacts['multi_label_binarizer'].classes_, index=df.index)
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

    quality_order = {'real_confident': 4, 'real_likely': 3, 'stub_legitimate': 2, 'stub_uncertain': 1, 'spam_likely': 0, 'spam_confident': -1}
    df['quality_encoded'] = df['quality'].map(quality_order)
    df.drop(['quality'], inplace=True, axis=1)

    for col in ['overview', 'tagline']:
        df[f"cnt_{col}"] = df[col].fillna('').str.split().str.len()

    obj_cols = df.select_dtypes(include='object').columns
    mutli_cat_cols = obj_cols[obj_cols.str.contains('genres|production_companies|production_countries|spoken_languages')]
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

    df.drop(columns=['id', 'title', 'original_title', 'poster_path', 'backdrop_path', 'overview', 'tagline', 'homepage', 'imdb_id'], inplace=True)

    df = multi_label_one_hot(df, 'production_companies', 25)
    df = multi_label_one_hot(df, 'production_countries', 5)
    df = multi_label_one_hot(df, 'spoken_languages', 5)

    v = df['vote_count']
    R = df['vote_average']
    m = 100
    df['weighted_rating'] = ((v / (v + m)) * R + (m / (v + m)) * artifacts['C_train'])
    
    scale_cols = ['nulls_count', 'cnt_overview', 'cnt_tagline']
    df[scale_cols] = artifacts['standard_scaler'].transform(df[scale_cols])

    return df

def preprocess_clf(df, artifacts):
    df = df.copy()
    df['genres'] = df['genres'].fillna('Unknown').astype(str)
    df['genres_list'] = df['genres'].apply(lambda x: [g.strip() for g in re.sub(r"[\[\]'\" ]", "", x).split(',') if g.strip()])
    genres = artifacts['multi_label_binarizer'].transform(df['genres_list'])
    genres_df = pd.DataFrame(genres, columns=artifacts['multi_label_binarizer'].classes_, index=df.index)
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
    df['log_vote_count'] = np.log1p(df['vote_count'])
    df.drop(columns='runtime', inplace=True)

    quality_order = {'real_confident': 4, 'real_likely': 3, 'stub_legitimate': 2, 'stub_uncertain': 1, 'spam_likely': 0, 'spam_confident': -1}
    df['quality_encoded'] = df['quality'].map(quality_order)
    df.drop(['quality'], inplace=True, axis=1)

    for col in ['overview', 'tagline']:
        df[f"cnt_{col}"] = df[col].fillna('').str.split().str.len()

    obj_cols = df.select_dtypes(include='object').columns
    mutli_cat_cols = obj_cols[obj_cols.str.contains('genres|production_companies|production_countries|spoken_languages')]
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

    df.drop(columns=['id', 'title', 'original_title', 'poster_path', 'backdrop_path', 'overview', 'tagline', 'homepage', 'imdb_id'], inplace=True)

    df = multi_label_one_hot(df, 'production_companies', 25)
    df = multi_label_one_hot(df, 'production_countries', 5)
    df = multi_label_one_hot(df, 'spoken_languages', 5)

    v = df['vote_count']
    R = df['vote_average']
    m = 100
    df['weighted_rating'] = ((v / (v + m)) * R + (m / (v + m)) * artifacts['C_train'])

    scale_cols = ['nulls_count', 'cnt_overview', 'cnt_tagline']
    df[scale_cols] = artifacts['standard_scaler'].transform(df[scale_cols])

    return df


# ==========================================
# 3. STREAMLIT UI
# ==========================================
st.set_page_config(page_title="Movie Prediction App", layout="wide")
st.title("Movie Prediction: Regression & Classification")

uploaded_file = st.file_uploader("1. Upload your CSV or Excel file", type=['csv', 'xlsx'])
df_main = None

if uploaded_file is not None:
    file_path = os.path.join("Files", uploaded_file.name)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    if uploaded_file.name.endswith('.csv'):
        df_main = pd.read_csv(file_path, low_memory=False)
    else:
        df_main = pd.read_excel(file_path)
    st.success(f"File `{uploaded_file.name}` uploaded and loaded successfully!")
    st.dataframe(df_main.head(3))

tab_reg, tab_clf = st.tabs(["Regression Task", "Classification Task"])

# ------------------------------------------
# REGRESSION TAB
# ------------------------------------------
with tab_reg:
    st.header("Regression: Predict Movie Popularity")
    reg_models = [f for f in os.listdir("Regression") if f.endswith('.pkl')]
    
    if not reg_models:
        st.warning("No `.pkl` models found in the 'Regression' folder. Please add them.")
    else:
        selected_reg_model = st.selectbox("Select Regression Model", reg_models)
        
        if st.button("Run Regression Pipeline"):
            if df_main is not None:
                with st.spinner("Processing..."):
                    df_reg = df_main.copy()
                    with open(os.path.join("Regression", selected_reg_model), "rb") as f:
                        artifacts = pickle.load(f)
                    pipeline = artifacts['pipeline']
                    X = preprocess_reg(df_reg, artifacts)
                    expected_cols = pipeline.named_steps['preprocessor'].feature_names_in_
                    for col in expected_cols:
                        if col not in X.columns:
                            X[col] = 0
                    X = X[expected_cols]
                    y_pred = pipeline.predict(X)
                    df_reg['Predicted_Popularity'] = y_pred
                    
                    st.write("### Predictions Preview")
                    st.dataframe(df_reg[['title', 'Predicted_Popularity']].head(10))
                    
                    if 'popularity' in df_reg.columns:
                        y_true = df_reg['popularity']
                        mae = mean_absolute_error(y_true, y_pred)
                        mse = mean_squared_error(y_true, y_pred)
                        rmse = np.sqrt(mse)
                        r2 = r2_score(y_true, y_pred)
                        
                        st.subheader("Metrics Evaluation")
                        col1, col2, col3, col4 = st.columns(4)
                        col1.metric("MAE", f"{mae:.4f}")
                        col2.metric("MSE", f"{mse:.4f}")
                        col3.metric("RMSE", f"{rmse:.4f}")
                        col4.metric("R2 Score", f"{r2:.4f}")
                        fig, ax = plt.subplots(figsize=(10, 6))
                        sns.scatterplot(
                            x=y_true, 
                            y=y_pred, 
                            ax=ax, 
                            alpha=0.6,          
                            edgecolor='black',  
                            marker='o',        
                            s=50                
                        )
                        ax.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', linewidth=2)
                        ax.set_title('Actual vs Predicted')
                        ax.set_xlabel('Actual')
                        ax.set_ylabel('Predicted')
                        st.pyplot(fig)
                    else:
                        st.info("Column 'popularity' not found in data. Evaluation metrics skipped.")
            else:
                st.error("Please upload a file first.")
# ------------------------------------------
# CLASSIFICATION TAB
# ------------------------------------------
with tab_clf:
    st.header("Classification: Predict Popularity Level")
    clf_models = [f for f in os.listdir("Classification") if f.endswith('.pkl')]
    
    if not clf_models:
        st.warning("No `.pkl` models found in the 'Classification' folder. Please add them.")
    else:
        selected_clf_model = st.selectbox("Select Classification Model", clf_models)
        
        if st.button("Run Classification Pipeline"):
            if df_main is not None:
                with st.spinner("Processing..."):
                    df_clf = df_main.copy()
                    with open(os.path.join("Classification", selected_clf_model), "rb") as f:
                        artifacts = pickle.load(f)
                    pipeline = artifacts['pipeline']
                    le = artifacts['label_encoder']
                    X = preprocess_clf(df_clf, artifacts)
                    expected_cols = pipeline.named_steps['preprocessor'].feature_names_in_
                    for col in expected_cols:
                        if col not in X.columns:
                            X[col] = 0
                    X = X[expected_cols]
                    y_pred_encoded = pipeline.predict(X)
                    y_pred = le.inverse_transform(y_pred_encoded)
                    df_clf['Predicted_PopularityLevel'] = y_pred
                    
                    st.write("### Predictions Preview")
                    st.dataframe(df_clf[['title', 'Predicted_PopularityLevel']].head(10))
                    if 'popularityLevel' in df_clf.columns:
                        y_true = df_clf['popularityLevel']
                        acc = accuracy_score(y_true, y_pred)
                        f1 = f1_score(y_true, y_pred, average='weighted')
                        
                        st.subheader("Metrics Evaluation")
                        col1, col2 = st.columns(2)
                        col1.metric("Accuracy", f"{acc:.4f}")
                        col2.metric("F1 Score (Weighted)", f"{f1:.4f}")
                        
                        report_dict = classification_report(y_true, y_pred, output_dict=True)
                        if 'accuracy' in report_dict:
                            del report_dict['accuracy']
                        report_df = pd.DataFrame(report_dict).transpose()
                        styled_report = report_df.style.format({
                            "precision": "{:.4f}",
                            "recall": "{:.4f}",
                            "f1-score": "{:.4f}",
                            "support": "{:.0f}" 
                        })

                        st.dataframe(styled_report)
                        classes = ['Very Low', 'Low', 'Medium', 'High']
                        
                        cm = confusion_matrix(y_true, y_pred, labels=classes)
                        cm_perc = np.flipud(cm / cm.sum(axis=1, keepdims=True))
                        
                        fig, ax = plt.subplots(figsize=(10, 6))
                        sns.heatmap(cm_perc, annot=True, fmt=".2%", cmap="Blues",
                                    xticklabels=classes, yticklabels=classes[::-1], ax=ax)
                        ax.set_title('Confusion Matrix')
                        ax.set_xlabel('Predicted')
                        ax.set_ylabel('Actual')
                        st.pyplot(fig)
                    else:
                        st.info("Column 'popularityLevel' not found in data. Evaluation metrics skipped.")
            else:
                st.error("Please upload a file first.")