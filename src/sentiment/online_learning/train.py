import pyprind
import numpy as np
from sklearn.linear_model import SGDClassifier
from sentiment.online_learning.data import get_minibatch
from sentiment.online_learning.preprocess import vect
from sklearn.metrics import f1_score

# X_val_raw = val_df["review"].tolist()
# y_val = val_df["sentiment"].to_numpy()
# X_val = vect.transform(X_val_raw)

def train(train_stream, val_df) :
    pbar = pyprind.ProgBar(45)

    clf = SGDClassifier(
                            loss="log_loss",
                            penalty="l2",
                            alpha=0.00001,
                            max_iter=1000,
                            random_state=42,
                            average=True
                        )
    
    classes = np.array([0, 1])
    for i in range(40):

        X_train, y_train = get_minibatch(train_stream, size=1000)
        if not X_train:
            break
        X_train = vect.transform(X_train)
        clf.partial_fit(X_train, y_train, classes=classes)

        if (i + 1) % 5 == 0:
            if i + 1 == 5:
                X_val_raw = val_df["review"].tolist()
                y_val = val_df["sentiment"].to_numpy()
                X_val = vect.transform(X_val_raw)

            y_pred = clf.predict(X_val)
            print(
                f"Batch {i + 1}:",
                f"Validation F1 = {f1_score(y_val, y_pred, average='macro'):.4f}"
                )

        pbar.update()

    return clf 