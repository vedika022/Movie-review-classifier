"""Small UI building blocks. Each function renders one part of the page."""
import streamlit as st

from app import settings
from app.model_service import Prediction


def _set_text(text: str) -> None:
    st.session_state[settings.REVIEW_KEY] = text


def hero() -> None:
    st.markdown(
        f"""
        <div class="hero">
          <div class="hero-title">{settings.APP_TITLE}</div>
          <div class="hero-sub">{settings.APP_SUBTITLE}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def example_buttons() -> None:
    st.caption("Try an example")
    columns = st.columns(len(settings.EXAMPLES))
    for column, (label, text) in zip(columns, settings.EXAMPLES.items()):
        column.button(label, on_click=_set_text, args=(text,),
                      use_container_width=True)


def review_input() -> tuple[str, bool]:
    """Render the text box and buttons. Returns (review text, analyze clicked)."""
    review = st.text_area(
        "Your review",
        key=settings.REVIEW_KEY,
        height=170,
        placeholder="Type or paste a movie review here...",
    )
    left, right = st.columns(2)
    analyze = left.button("Analyze sentiment", type="primary",
                          use_container_width=True)
    right.button("Clear", on_click=_set_text, args=("",),
                 use_container_width=True)
    return review, analyze


def note(message: str) -> None:
    st.markdown(f'<div class="note">{message}</div>', unsafe_allow_html=True)


def result_card(prediction: Prediction) -> None:
    css_class = "pos" if prediction.is_positive else "neg"
    st.markdown(
        f"""
        <div class="result {css_class}">
          <div class="result-label">{prediction.label}</div>
          <div class="result-sub">The model is {prediction.confidence_text} confident.</div>
          <div class="meter">
            <div class="dot" style="left:{prediction.marker_position:.1f}%"></div>
          </div>
          <div class="meter-labels"><span>Negative</span><span>Positive</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if prediction.is_close_call:
        note(settings.CLOSE_CALL_NOTE)


def about() -> None:
    with st.expander("About this model"):
        st.markdown(
            f'<div class="about-text">{settings.ABOUT_TEXT}</div>',
            unsafe_allow_html=True,
        )