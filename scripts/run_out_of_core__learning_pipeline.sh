
#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

export PYTHONPATH="$PROJECT_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"


echo "==> Downloading/assembling the raw dataset"
py -3.14 src/sentiment/data/download.py

echo "==> Training the sentiment model"
py -3.14 - <<'PY' 
from pathlib import Path
import joblib
import pandas as pd
from tqdm.auto import tqdm

from sentiment.online_learning.train import train
from sentiment.online_learning.data import stream_docs
from sentiment.online_learning.evaluate import evaluate
from sentiment.online_learning.split import split
from sentiment.online_learning.pipeline import build_pipeline

project_root = Path.cwd()
cleaned_data = project_root / "data" / "cleaned" / "movie_data_cleaned.csv"
model_path = project_root / "models" / "movie_review_model_new_02.joblib"

with tqdm(total=5, desc="Pipeline", unit="step") as progress:

    progress.set_description("Splitting data")
    train_df, val_df, test_df = split(cleaned_data)
    progress.update(1)

    progress.set_description("Getting document stream")
    train_stream = stream_docs(train_df)
    test_stream = stream_docs(test_df)
    progress.update(1)

    progress.set_description("Traning and Tuning the Algorithm")
    model = train(train_stream, val_df)
    model = build_pipeline(model)
    progress.update(1)

    progress.set_description("Evaluating model")
    evaluate(model, test_stream)
    progress.update(1)

    progress.set_description("Saving model")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    print(f"Saved model to {model_path}")
    progress.update(1)

PY

echo "==> Pipeline complete"