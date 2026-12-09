
#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

export PYTHONPATH="$PROJECT_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

echo "==> Downloading/assembling the raw dataset"
# py -3.14 src/sentiment/data/download.py

echo "==> Preprocessing the dataset"
py -3.14 src/sentiment/data/clean.py

echo "==> Training the sentiment model"
py -3.14 - <<'PY'
from pathlib import Path
import joblib
import pandas as pd

from sentiment.data.split import split_data
from sentiment.evaluation.evaluate import evaluate_model
from sentiment.training.train import train

project_root = Path.cwd()
cleaned_data = project_root / "data" / "cleaned" / "movie_data_cleaned.csv"
model_path = project_root / "models" / "movie_review_model.joblib"

if not cleaned_data.exists():
    raise FileNotFoundError(f"Cleaned dataset not found: {cleaned_data}")

df = pd.read_csv(cleaned_data)
X_train, X_test, y_train, y_test = split_data(df)

model = train(X_train, y_train)
evaluate_model(model, X_test, y_test)

model_path.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(model, model_path)
print(f"Saved model to {model_path}")
PY

echo "==> Pipeline complete"

