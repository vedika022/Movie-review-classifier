from sklearn.feature_extraction.text import TfidfVectorizer

def get_tfidf_vectorizer(**kwargs):

    return TfidfVectorizer(
        strip_accents=None,
        lowercase=False,
        preprocessor=None,
        **kwargs
    )