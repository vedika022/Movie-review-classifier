from sklearn.pipeline import Pipeline

from sentiment.online_learning.preprocess import vect


def build_pipeline(clf):
    """Bundle the (stateless) HashingVectorizer and a trained classifier."""
    return Pipeline([
        ("vect", vect),
        ("clf", clf),
    ])