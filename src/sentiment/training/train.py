from sentiment.training.tune import tune_model

def train(X_train, y_train):

    grid_search = tune_model(X_train, y_train)

    print("Best parameters:")
    print(grid_search.best_params_)

    print("Best CV accuracy:")
    print(grid_search.best_score_)

    return grid_search.best_estimator_