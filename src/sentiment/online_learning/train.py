import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import f1_score
from tqdm.auto import tqdm

from sentiment.online_learning.data import get_minibatch
from sentiment.online_learning.preprocess import vect


def train(train_stream, val_df, n_batches=40, batch_size=1000, eval_every=5):
    clf = SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=0.00001,
        max_iter=1000,
        random_state=42,
        average=True,
    )
    classes = np.array([0, 1])

    # vectorise the validation set once, not inside the loop
    X_val = vect.transform(val_df["review"].tolist())
    y_val = val_df["sentiment"].to_numpy()

    with tqdm(total=n_batches, desc="Training", unit="batch", ncols=100) as pbar:
        for i in range(1, n_batches + 1):
            X_raw, y = get_minibatch(train_stream, size=batch_size)
            if not X_raw:
                tqdm.write("  training stream ran out of data early")
                break

            clf.partial_fit(vect.transform(X_raw), y, classes=classes)

            if i % eval_every == 0:
                f1 = f1_score(y_val, clf.predict(X_val), average="macro")
                tqdm.write(f"  batch {i:>2}/{n_batches}: validation F1 = {f1:.4f}")
                pbar.set_postfix(val_f1=f"{f1:.4f}")
            pbar.update(1)

    return clf