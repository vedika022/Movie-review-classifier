#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

export PYTHONPATH="$PROJECT_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

echo "==> Downloading/assembling the raw dataset"
py -3.14 src/sentiment/data/download.py

echo "==> Training the sentiment model"
py -3.14 - <<'PY'
import time
from contextlib import contextmanager
from pathlib import Path

import joblib

from sentiment.online_learning.train import train
from sentiment.online_learning.data import stream_docs
from sentiment.online_learning.evaluate import evaluate
from sentiment.online_learning.split import split
from sentiment.online_learning.pipeline import build_pipeline

project_root = Path.cwd()
cleaned_data = project_root / "data" / "cleaned" / "movie_data_cleaned.csv"
model_path = project_root / "models" / "movie_review_model_new_02.joblib"

TOTAL_STEPS = 4


@contextmanager
def step(number, title):
    print(f"\n[{number}/{TOTAL_STEPS}] {title}", flush=True)
    start = time.perf_counter()
    yield
    print(f"    done in {time.perf_counter() - start:.1f}s", flush=True)


pipeline_start = time.perf_counter()

with step(1, "Splitting data"):
    train_df, val_df, test_df = split(cleaned_data)
    train_stream = stream_docs(train_df)
    test_stream = stream_docs(test_df)

with step(2, "Training (online learning)"):
    model = build_pipeline(train(train_stream, val_df))

with step(3, "Evaluating on the test set"):
    evaluate(model, test_stream)

with step(4, "Saving model"):
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    print(f"    saved to {model_path}")

print(f"\nTotal time: {time.perf_counter() - pipeline_start:.1f}s")
PY

echo "==> Pipeline complete"