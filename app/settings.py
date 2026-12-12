"""Constants and copy for the app. Change text, colours and paths here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP_DIR = Path(__file__).resolve().parent
ASSETS_DIR = APP_DIR / "assets"

MODEL_PATH = ROOT / "models" / "final_model.joblib"

# ---------- Copy ----------
APP_TITLE = "Movie Review Sentiment"
APP_SUBTITLE = "Paste a review and find out whether it reads as positive or negative."

EXAMPLES = {
    "Loved it": (
        "An absolute masterpiece. The acting was superb, the story kept me "
        "hooked from start to finish, and the ending gave me goosebumps."
    ),
    "Hated it": (
        "A complete waste of time. The plot made no sense, the dialogue was "
        "painful and I nearly walked out halfway through."
    ),
    "Mixed feelings": (
        "I expected to hate it, but it was not bad at all. Not great either, "
        "though some scenes were genuinely good."
    ),
}

ABOUT_TEXT = (
    "A linear classifier (SGD with log loss) trained with online learning on "
    "the IMDB 50k movie review dataset, using hashed bag-of-words features. "
    "It only sees word counts, so it can miss sarcasm, negation and context."
)

CLOSE_CALL_NOTE = (
    "This one is a close call. The review may be mixed or sarcastic, so "
    "treat the result with caution."
)
EMPTY_INPUT_NOTE = "Enter a review above, then select Analyze sentiment."

# ---------- Behaviour ----------
REVIEW_KEY = "review_text"          # st.session_state key for the text box
CLOSE_CALL_THRESHOLD = 0.65         # below this confidence, show a caution
VERY_HIGH_CONFIDENCE = 0.999        # above this, display "over 99.9%"

# ---------- Palette (dark purples, muted accents) ----------
PALETTE = {
    "ink": "#26123D",
    "plum_900": "#1E0F36",
    "plum_800": "#2E1650",
    "plum_700": "#43246F",
    "plum_600": "#5B2E91",
    "orchid": "#8E6BB0",
    "mauve": "#B88FA9",
    "lilac_300": "#D5C2E8",
    "lilac_200": "#E6DAF2",
    "lilac_100": "#F0E8F8",
    "mist": "#F6F1FA",
    "white": "#FFFFFF",
    "muted_text": "#6B5782",
}