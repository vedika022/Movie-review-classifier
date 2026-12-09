from sklearn.model_selection import GridSearchCV

from sentiment.data.preprocess import (
    stemmed_stop,
    tokenizer,
    tokenizer_porter,
    stop
)

from sentiment.models.baseline import build_baseline_model


def tune_model(X_train, y_train):

    model = build_baseline_model()

    param_grid = [
        {
            'vect__ngram_range': [(1, 1)],
            'vect__stop_words': [stop, None],
            'vect__tokenizer': [tokenizer],
            'vect__token_pattern': [None],
            'clf__l1_ratio': [0.0, 1.0],
            'clf__C': [1.0, 10.0, 100.0]
        },
        {
            'vect__ngram_range': [(1, 1)],
            'vect__stop_words': [stemmed_stop, None],
            'vect__tokenizer': [tokenizer_porter],
            'vect__token_pattern': [None],
            'clf__l1_ratio': [0.0, 1.0],
            'clf__C': [1.0, 10.0, 100.0]
        },
        {
            'vect__ngram_range': [(1, 1)],
            'vect__stop_words': [stop, None],
            'vect__tokenizer': [tokenizer],
            'vect__token_pattern': [None],
            'vect__use_idf': [False],
            'vect__norm': [None],
            'clf__l1_ratio': [0.0, 1.0],
            'clf__C': [1.0, 10.0, 100.0]
        },
        {
            'vect__ngram_range': [(1, 1)],
            'vect__stop_words': [stemmed_stop, None],
            'vect__tokenizer': [tokenizer_porter],
            'vect__token_pattern': [None],
            'vect__use_idf': [False],
            'vect__norm': [None],
            'clf__l1_ratio': [0.0, 1.0],
            'clf__C': [1.0, 10.0, 100.0]
        }
    ]

    grid_search = GridSearchCV(
        model,
        param_grid,
        scoring='accuracy',
        cv=5,
        verbose=1,
        n_jobs=-1
    )

    grid_search.fit(X_train, y_train)

    return grid_search