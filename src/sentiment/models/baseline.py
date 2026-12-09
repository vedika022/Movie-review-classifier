from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from sentiment.features.vectorizer import get_tfidf_vectorizer


def build_baseline_model():
    """Build the sparse TF-IDF classifier used for both L1 and L2 search.

    SAGA supports both regularization choices on sparse input; the higher
    iteration budget gives it room to converge for weakly regularized models.
    """

    tfidf = get_tfidf_vectorizer()

    model = Pipeline([
        ('vect', tfidf),
        ('clf', LogisticRegression(
            l1_ratio=0.0,
            solver='saga',
            max_iter=5000,
            random_state=0
        ))
    ])

    return model