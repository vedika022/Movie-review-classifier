
#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

export PYTHONPATH="$PROJECT_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

echo "==> Downloading/assembling the raw dataset"
# python3 src/sentiment/data/download.py

echo "==> Preprocessing the dataset"
# python3 src/sentiment/data/clean.py

echo "==> Training the sentiment model"
python3 - <<'PY'      #for mac
# py -3.14 - <<'PY'       #for windows

from pathlib import Path
import joblib
import pandas as pd
from tqdm.auto import tqdm

from sentiment.data.split import split_data
from sentiment.evaluation.evaluate import evaluate_model
from sentiment.training.train import train

project_root = Path.cwd()
cleaned_data = project_root / "data" / "cleaned" / "movie_data_cleaned.csv"
model_path = project_root / "models" / "movie_review_model_basic.joblib"

if not cleaned_data.exists():
    raise FileNotFoundError(f"Cleaned dataset not found: {cleaned_data}")

with tqdm(total=5, desc="Pipeline", unit="step") as progress:
    progress.set_description("Loading cleaned data")
    df = pd.read_csv(cleaned_data)
    progress.update(1)

    progress.set_description("Splitting data")
    X_train, X_test, y_train, y_test = split_data(df)
    progress.update(1)

    progress.set_description("Training and tuning model")
    model = train(X_train, y_train)
    progress.update(1)

    progress.set_description("Evaluating model")
    evaluate_model(model, X_test, y_test)
    progress.update(1)

    progress.set_description("Saving model")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    print(f"Saved model to {model_path}")
    progress.update(1)
PY

echo "==> Pipeline complete"