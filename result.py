import pandas as pd
import numpy as np
import joblib
from src.sentiment.online_learning.preprocess import vect
import streamlit as st

model = joblib.load("models/movie_review_model_with_online_learning_01.joblib")

path = 'data/processed/test.csv'
df= pd.read_csv(path)

sample_reviews = df['review'].iloc[:5]
actual_labels = df['sentiment'].iloc[:5]

# preprocess
X = vect.transform(sample_reviews)

# Predict classes
predictions = model.predict(X)

# Predict probabilities
probabilities = model.predict_proba(X)

# Find the probability of the predicted class
predicted_probabilities = probabilities.max(axis=1)

# Create dataframe
df = pd.DataFrame({
    'Review': sample_reviews,
    'Probability': predicted_probabilities,
    'Predicted Class': predictions,
    'Actual Class': actual_labels
})

# Convert labels to readable names
df['Predicted Class'] = df['Predicted Class'].map({
    0: 'Negative',
    1: 'Positive'
})

df['Actual Class'] = df['Actual Class'].map({
    0: 'Negative',
    1: 'Positive'
})

df['Probability'] = (df['Probability'] * 100).round(2).astype(str) + '%'


st.dataframe(
    df,
    width="stretch",
    hide_index=True,
    height=400,
    row_height=100,
    column_config={
        "Review": st.column_config.TextColumn(
            "Movie Review",
            width="large"
        ),
        "Probability": st.column_config.TextColumn(
            "Probability",
            width="medium"
        ),
        "Predicted Class": st.column_config.TextColumn(
            "Predicted Class",
            width="medium"
        ),
        "Actual Class": st.column_config.TextColumn(
            "Actual Class",
            width="medium"
        )
    }
)

