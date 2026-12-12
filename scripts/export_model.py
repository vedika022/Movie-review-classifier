import argparse
import json
from pathlib import Path

# to be understood

def parse_args():
    parser = argparse.ArgumentParser(
        description="Export a trained movie-review sentiment model to ONNX."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/movie_review_model.joblib"),
        help="Input joblib model path.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/movie_review_model.onnx"),
        help="Output ONNX model path.",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("models/movie_review_model_metadata.json"),
        help="Output metadata JSON path.",
    )
    return parser.parse_args()


def get_input_type(model, float_tensor_type, string_tensor_type):
    vectorizer = getattr(model, "named_steps", {}).get("vect")
    if vectorizer is not None:
        return [("review", string_tensor_type([None, 1]))]
    return [("features", float_tensor_type([None, model.n_features_in_]))]


def main():
    args = parse_args()

    try:
        import joblib
        from skl2onnx import convert_sklearn
        from skl2onnx.common.data_types import FloatTensorType, StringTensorType
    except ImportError as exc:
        raise SystemExit(
            "Export dependencies are missing. Install them with "
            "`python -m pip install skl2onnx onnx joblib`."
        ) from exc

    project_root = Path.cwd()
    model_path = args.model if args.model.is_absolute() else project_root / args.model
    output_path = args.output if args.output.is_absolute() else project_root / args.output
    metadata_path = args.metadata if args.metadata.is_absolute() else project_root / args.metadata

    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found: {model_path}. "
            "Run scripts/run_pipeline.sh first."
        )

    model = joblib.load(model_path)
    onnx_model = convert_sklearn(
        model,
        initial_types=get_input_type(model, FloatTensorType, StringTensorType),
        target_opset=None,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(onnx_model.SerializeToString())

    classifier = getattr(model, "named_steps", {}).get("clf")
    classes = getattr(classifier, "classes_", getattr(model, "classes_", []))
    metadata = {
        "model_type": "scikit-learn Pipeline",
        "input_name": "review",
        "input_type": "string tensor [batch_size, 1]",
        "classes": [int(value) for value in classes],
        "onnx_output": str(output_path),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Exported ONNX model to {output_path}")
    print(f"Wrote metadata to {metadata_path}")


if __name__ == "__main__":
    main()
