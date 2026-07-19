"""Run the ML pipeline locally without AWS infrastructure.

Executes preprocessing, training, and evaluation steps using local file paths
instead of S3. Useful for development, testing, and demos without AWS costs.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline.preprocessing import (
    CATEGORICAL_COLUMNS,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    _build_quality_report,
    _encode_categoricals,
    _validate_schema,
)
from pipeline.training import FEATURE_COLUMNS as TRAIN_FEATURES
from pipeline.training import TARGET_COLUMN as TRAIN_TARGET

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split


def run_preprocessing(
    input_path: Path,
    output_dir: Path,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict:
    """Run preprocessing step locally."""
    print("\n" + "=" * 60)
    print("STEP 1: PREPROCESSING")
    print("=" * 60)
    
    raw = pd.read_csv(input_path)
    print(f"Loaded {len(raw)} rows from {input_path}")
    
    _validate_schema(raw)
    print("Schema validation passed")
    
    prepared = _encode_categoricals(raw)
    model_columns = FEATURE_COLUMNS + CATEGORICAL_COLUMNS + [TARGET_COLUMN, "order_id"]
    prepared = prepared[model_columns].dropna()
    print(f"After encoding and cleaning: {len(prepared)} rows")
    
    train_df, test_df = train_test_split(
        prepared,
        test_size=test_size,
        random_state=random_state,
        stratify=prepared[TARGET_COLUMN],
    )
    
    train_dir = output_dir / "train"
    test_dir = output_dir / "test"
    report_dir = output_dir / "report"
    train_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    
    train_df.to_csv(train_dir / "train.csv", index=False)
    test_df.to_csv(test_dir / "test.csv", index=False)
    
    report = _build_quality_report(prepared)
    with open(report_dir / "data_quality_report.json", "w") as f:
        json.dump(report, f, indent=2)
    
    print(f"Train set: {len(train_df)} rows ({len(train_df)/len(prepared):.1%})")
    print(f"Test set: {len(test_df)} rows ({len(test_df)/len(prepared):.1%})")
    print(f"Late rate: {prepared[TARGET_COLUMN].mean():.1%}")
    
    return {
        "train_path": str(train_dir / "train.csv"),
        "test_path": str(test_dir / "test.csv"),
        "report_path": str(report_dir / "data_quality_report.json"),
        "train_rows": len(train_df),
        "test_rows": len(test_df),
    }


def run_training(
    train_path: Path,
    model_dir: Path,
    n_estimators: int = 100,
    max_depth: int = 10,
    random_state: int = 42,
) -> dict:
    """Run training step locally."""
    print("\n" + "=" * 60)
    print("STEP 2: TRAINING")
    print("=" * 60)
    
    train_df = pd.read_csv(train_path)
    x_train = train_df[TRAIN_FEATURES]
    y_train = train_df[TRAIN_TARGET]
    
    print(f"Training on {len(train_df)} samples")
    print(f"Features: {len(TRAIN_FEATURES)}")
    print(f"Hyperparameters: n_estimators={n_estimators}, max_depth={max_depth}")
    
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        class_weight="balanced",
        n_jobs=-1,
    )
    model.fit(x_train, y_train)
    
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "model.joblib"
    joblib.dump(model, model_path)
    
    feature_importance = dict(zip(TRAIN_FEATURES, model.feature_importances_))
    top_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:5]
    
    print("\nTop 5 Feature Importances:")
    for feature, importance in top_features:
        print(f"  {feature}: {importance:.4f}")
    
    print(f"\nModel saved to {model_path}")
    
    return {
        "model_path": str(model_path),
        "feature_importance": feature_importance,
    }


def run_evaluation(
    model_path: Path,
    test_path: Path,
    output_dir: Path,
    f1_threshold: float = 0.75,
) -> dict:
    """Run evaluation step locally."""
    print("\n" + "=" * 60)
    print("STEP 3: EVALUATION")
    print("=" * 60)
    
    model = joblib.load(model_path)
    test_df = pd.read_csv(test_path)
    
    x_test = test_df[TRAIN_FEATURES]
    y_test = test_df[TRAIN_TARGET]
    
    predictions = model.predict(x_test)
    probabilities = model.predict_proba(x_test)[:, 1]
    
    metrics = {
        "f1_score": float(f1_score(y_test, predictions)),
        "auc": float(roc_auc_score(y_test, probabilities)),
        "precision": float(precision_score(y_test, predictions)),
        "recall": float(recall_score(y_test, predictions)),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "test_rows": int(len(test_df)),
    }
    
    output_dir.mkdir(parents=True, exist_ok=True)
    eval_path = output_dir / "evaluation.json"
    with open(eval_path, "w") as f:
        json.dump(metrics, f, indent=2)
    
    print("\nEvaluation Metrics:")
    print(f"  F1 Score:  {metrics['f1_score']:.4f}")
    print(f"  AUC:       {metrics['auc']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    
    return metrics, f1_threshold


def run_condition_check(metrics: dict, f1_threshold: float) -> bool:
    """Run condition step locally."""
    print("\n" + "=" * 60)
    print("STEP 4: QUALITY GATE")
    print("=" * 60)
    
    f1 = metrics["f1_score"]
    passed = f1 >= f1_threshold
    
    if passed:
        print(f"PASSED: F1 {f1:.4f} >= threshold {f1_threshold}")
        print("Model qualifies for registration.")
    else:
        print(f"FAILED: F1 {f1:.4f} < threshold {f1_threshold}")
        print("Model does not meet quality gate. Review feature drift or retrain.")
    
    return passed


def run_inference_test(model_path: Path, test_path: Path, n_samples: int = 5) -> None:
    """Test inference on sample orders."""
    print("\n" + "=" * 60)
    print("STEP 5: INFERENCE TEST")
    print("=" * 60)
    
    model = joblib.load(model_path)
    test_df = pd.read_csv(test_path)
    
    sample = test_df.sample(n=min(n_samples, len(test_df)), random_state=42)
    x_sample = sample[TRAIN_FEATURES]
    
    predictions = model.predict(x_sample)
    probabilities = model.predict_proba(x_sample)[:, 1]
    
    print("\nSample Predictions:")
    print("-" * 80)
    for idx, (_, row) in enumerate(sample.iterrows()):
        order_id = row.get("order_id", f"order-{idx}")
        actual = int(row[TRAIN_TARGET])
        pred = int(predictions[idx])
        prob = float(probabilities[idx])
        status = "CORRECT" if actual == pred else "MISS"
        
        print(f"Order: {order_id}")
        print(f"  Actual: {actual} | Predicted: {pred} | Probability: {prob:.3f} | {status}")
    print("-" * 80)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ML pipeline locally")
    parser.add_argument(
        "--input",
        type=str,
        default="data/erp_features.csv",
        help="Path to input CSV",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="local_pipeline_output",
        help="Directory for pipeline outputs",
    )
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--max-depth", type=int, default=10)
    parser.add_argument("--f1-threshold", type=float, default=0.75)
    parser.add_argument("--clean", action="store_true", help="Clean output directory first")
    args = parser.parse_args()
    
    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    
    if not input_path.exists():
        print(f"Input file not found: {input_path}")
        print("Run: python scripts/generate_sample_data.py --output data/erp_features.csv")
        sys.exit(1)
    
    if args.clean and output_dir.exists():
        shutil.rmtree(output_dir)
        print(f"Cleaned {output_dir}")
    
    print("=" * 60)
    print("LOCAL PIPELINE EXECUTION")
    print("=" * 60)
    print(f"Input: {input_path}")
    print(f"Output: {output_dir}")
    
    preprocess_result = run_preprocessing(
        input_path=input_path,
        output_dir=output_dir / "processed",
    )
    
    train_result = run_training(
        train_path=Path(preprocess_result["train_path"]),
        model_dir=output_dir / "model",
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
    )
    
    metrics, threshold = run_evaluation(
        model_path=Path(train_result["model_path"]),
        test_path=Path(preprocess_result["test_path"]),
        output_dir=output_dir / "evaluation",
        f1_threshold=args.f1_threshold,
    )
    
    passed = run_condition_check(metrics, threshold)
    
    run_inference_test(
        model_path=Path(train_result["model_path"]),
        test_path=Path(preprocess_result["test_path"]),
    )
    
    print("\n" + "=" * 60)
    print("PIPELINE SUMMARY")
    print("=" * 60)
    print(f"Quality Gate: {'PASSED' if passed else 'FAILED'}")
    print(f"F1 Score: {metrics['f1_score']:.4f}")
    print(f"Model Path: {train_result['model_path']}")
    print(f"Evaluation: {output_dir / 'evaluation' / 'evaluation.json'}")
    
    if passed:
        print("\nNext steps:")
        print("  1. Review model in local_pipeline_output/model/")
        print("  2. Deploy to SageMaker with: python pipeline/pipeline_definition.py")
        sys.exit(0)
    else:
        sys.exit(1)


if __name__ == "__main__":
    main()
