"""Loading the saved pipeline and turning its output into a Prediction."""
from dataclasses import dataclass

import joblib
import streamlit as st

from app import settings


@dataclass(frozen=True)
class Prediction:
    """Everything the UI needs to know about one prediction."""

    p_positive: float

    @property
    def is_positive(self) -> bool:
        return self.p_positive >= 0.5

    @property
    def label(self) -> str:
        return "Positive" if self.is_positive else "Negative"

    @property
    def confidence(self) -> float:
        return self.p_positive if self.is_positive else 1 - self.p_positive

    @property
    def confidence_text(self) -> str:
        if self.confidence > settings.VERY_HIGH_CONFIDENCE:
            return "over 99.9%"
        return f"{self.confidence:.1%}"

    @property
    def is_close_call(self) -> bool:
        return self.confidence < settings.CLOSE_CALL_THRESHOLD

    @property
    def marker_position(self) -> float:
        """Dot position on the meter in percent, kept inside the bar."""
        return min(max(self.p_positive * 100, 3), 97)


def model_exists() -> bool:
    return settings.MODEL_PATH.exists()


@st.cache_resource
def load_model():
    return joblib.load(settings.MODEL_PATH)


def predict(model, text: str) -> Prediction:
    proba = model.predict_proba([text])[0]
    positive_index = list(model.classes_).index(1)
    return Prediction(p_positive=float(proba[positive_index]))