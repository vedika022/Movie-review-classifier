import pyprind
import numpy as np
from sklearn.linear_model import SGDClassifier
from sentiment.online_learning.data import get_minibatch
from sentiment.online_learning.preprocess import vect


def train(doc_stream) :
    pbar = pyprind.ProgBar(45)
    clf = SGDClassifier(loss='log_loss', random_state=1, max_iter=1)
    
    classes = np.array([0, 1])
    for _ in range(45):
        X_train, y_train = get_minibatch(doc_stream, size=1000)
        if not X_train:
            break
        X_train = vect.transform(X_train)
        clf.partial_fit(X_train, y_train, classes=classes)
        pbar.update()

    return clf 