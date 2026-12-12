import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import joblib
import numpy as np

from sentiment.online_learning.pipeline import build_pipeline
from sentiment.online_learning.preprocess import vect

src = ROOT / "models" / "sample.joblib"
dst = ROOT / "models" / "movie_review_pipeline_new_final.joblib"

clf = joblib.load(src)
pipe = build_pipeline(clf)

# sanity check: the pipeline must match the old two-step way
texts = [
    "This movie was absolutely wonderful, great acting :)",
    "Terrible. Boring plot and awful acting. <br />Waste of time.",
]
assert np.allclose(
    clf.predict_proba(vect.transform(texts)),
    pipe.predict_proba(texts),
)

joblib.dump(pipe, dst)
print(f"Saved pipeline to {dst}")