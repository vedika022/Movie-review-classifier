import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))   # lets joblib find the tokenizer

import joblib
import pandas as pd
import streamlit as st

model = joblib.load(ROOT / "models" / "movie_review_pipeline_online_01.joblib")

df = pd.read_csv(ROOT / "data" / "processed" / "test.csv")
sample_reviews = df["review"].iloc[:5]
actual_labels = df["sentiment"].iloc[:5]

# no vect.transform needed anymore
predictions = model.predict(sample_reviews)
probabilities = model.predict_proba(sample_reviews)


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

