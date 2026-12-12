"""Builds the page CSS from assets/style.css and injects it."""
from functools import lru_cache
from string import Template
from urllib.parse import quote

import streamlit as st

from app import settings


@lru_cache(maxsize=1)
def _flowers_data_uri() -> str:
    svg = (settings.ASSETS_DIR / "flowers.svg").read_text(encoding="utf-8")
    svg = " ".join(svg.split())  # collapse whitespace
    return "data:image/svg+xml," + quote(svg, safe="")


@lru_cache(maxsize=1)
def build_css() -> str:
    template = Template((settings.ASSETS_DIR / "style.css").read_text(encoding="utf-8"))
    return template.substitute(**settings.PALETTE, flowers=_flowers_data_uri())


def inject() -> None:
    st.markdown(f"<style>{build_css()}</style>", unsafe_allow_html=True)