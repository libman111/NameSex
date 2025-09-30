import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

# ----------------------------
# Load and prepare model
# ----------------------------
names_df = pd.read_csv("yob2024.txt", names=['name', 'sex', 'count'])
agg_df = names_df.groupby(['name', 'sex']).agg({'count':'sum'}).reset_index()

X_names = agg_df['name']
y = agg_df['sex'].map({'F': 0, 'M': 1}).values
sample_weights = agg_df['count'].values

vectorizer = CountVectorizer(analyzer='char', ngram_range=(1,2))
X = vectorizer.fit_transform(X_names)

model = LogisticRegression(max_iter=1000)
model.fit(X, y, sample_weight=sample_weights)

# ----------------------------
# Streamlit app
# ----------------------------
st.title("Baby Name Sex Predictor")

name_input = st.text_input("Enter a baby name:")

if name_input:
    X_new = vectorizer.transform([name_input])
    pred_label = model.predict(X_new)[0]
    pred_prob = model.predict_proba(X_new)[0]

    label_map = {0: "Female", 1: "Male"}
    st.write(f"Predicted sex: **{label_map[pred_label]}**")
    st.write(f"Confidence: Female = {pred_prob[0]:.2f}, Male = {pred_prob[1]:.2f}")
