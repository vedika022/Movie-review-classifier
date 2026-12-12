"""Entry point. Run from the project root:

    streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src"):  # `app` package and `sentiment` package
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import streamlit as st

from app import components, settings, styles
from app.model_service import load_model, model_exists, predict


def main() -> None:
    st.set_page_config(page_title=settings.APP_TITLE)
    styles.inject()
    components.hero()

    if not model_exists():
        st.error(
            f"Model file not found: `{settings.MODEL_PATH.relative_to(settings.ROOT)}`. "
            "Run `python scripts/bundle_online_model.py` first."
        )
        st.stop()

    model = load_model()

    components.example_buttons()
    review, analyze = components.review_input()

    if analyze:
        if review.strip():
            components.result_card(predict(model, review))
        else:
            components.note(settings.EMPTY_INPUT_NOTE)

    components.about()


main()