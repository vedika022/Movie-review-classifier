import pyprind
import numpy as np
from sklearn.linear_model import SGDClassifier
from data import stream_docs
from data import get_minibatch
from sentiment.online_learning.preprocess import vect

pbar = pyprind.ProgBar(45)

def train() :
    clf = SGDClassifier(loss='log', random_state=1, n_iter=1)
    doc_stream = stream_docs(path='movie_data.csv')
    classes = np.array([0, 1])
    for _ in range(45):
        X_train, y_train = get_minibatch(doc_stream, size=1000)
        if not X_train:
            break
        X_train = vect.transform(X_train)
        clf.partial_fit(X_train, y_train, classes=classes)
        pbar.update()