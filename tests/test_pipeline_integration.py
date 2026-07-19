"""Integration tests for the full ML pipeline."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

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
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split


@pytest.fixture
def full_sample_data() -> pd.DataFrame:
    """Generate a full sample dataset for integration testing."""
    np.random.seed(42)
    n = 500
    
    data = {
        "order_id": [f"SO{i:06d}" for i in range(n)],
        "order_priority": np.random.randint(1, 6, n),
        "order_qty": np.random.randint(10, 500, n),
        "current_available_qty": np.random.randint(0, 600, n),
        "historical_lead_time_days": np.random.uniform(5, 30, n),
        "supplier_reliability_score": np.random.uniform(0.4, 1.0, n),
        "num_open_orders_customer": np.random.randint(0, 20, n),
        "past_due_invoices_flag": np.random.randint(0, 2, n),
        "weekday_ordered": np.random.randint(0, 7, n),
        "month_ordered": np.random.randint(1, 13, n),
        "customer_id": [f"CUST{np.random.randint(1, 50):04d}" for _ in range(n)],
        "item_id": [f"ITEM{np.random.randint(1, 100):05d}" for _ in range(n)],
        "plant": [f"P{np.random.randint(1, 6):03d}" for _ in range(n)],
        "late_flag": np.random.randint(0, 2, n),
    }
    return pd.DataFrame(data)


@pytest.fixture
def pipeline_workspace(full_sample_data: pd.DataFrame) -> Path:
    """Create a temporary workspace for pipeline execution."""
    tmpdir = Path(tempfile.mkdtemp())
    
    raw_dir = tmpdir / "raw"
    raw_dir.mkdir()
    full_sample_data.to_csv(raw_dir / "erp_features.csv", index=False)
    
    (tmpdir / "processed" / "train").mkdir(parents=True)
    (tmpdir / "processed" / "test").mkdir(parents=True)
    (tmpdir / "processed" / "report").mkdir(parents=True)
    (tmpdir / "model").mkdir(parents=True)
    (tmpdir / "evaluation").mkdir(parents=True)
    
    yield tmpdir
    
    shutil.rmtree(tmpdir)


class TestFullPipelineIntegration:
    """Integration tests for complete pipeline flow."""

    def test_preprocessing_step(
        self, full_sample_data: pd.DataFrame, pipeline_workspace: Path
    ) -> None:
        """Test preprocessing step in isolation."""
        _validate_schema(full_sample_data)
        encoded = _encode_categoricals(full_sample_data)
        
        model_columns = FEATURE_COLUMNS + CATEGORICAL_COLUMNS + [TARGET_COLUMN, "order_id"]
        prepared = encoded[model_columns].dropna()
        
        train_df, test_df = train_test_split(
            prepared,
            test_size=0.2,
            random_state=42,
            stratify=prepared[TARGET_COLUMN],
        )
        
        train_path = pipeline_workspace / "processed" / "train" / "train.csv"
        test_path = pipeline_workspace / "processed" / "test" / "test.csv"
        
        train_df.to_csv(train_path, index=False)
        test_df.to_csv(test_path, index=False)
        
        report = _build_quality_report(prepared)
        report_path = pipeline_workspace / "processed" / "report" / "data_quality_report.json"
        with open(report_path, "w") as f:
            json.dump(report, f)
        
        assert train_path.exists()
        assert test_path.exists()
        assert report_path.exists()
        assert len(train_df) > 0
        assert len(test_df) > 0

    def test_training_step(self, pipeline_workspace: Path) -> None:
        """Test training step using preprocessed data."""
        np.random.seed(42)
        n = 400
        train_data = {col: np.random.uniform(0, 100, n) for col in TRAIN_FEATURES}
        train_data["late_flag"] = np.random.randint(0, 2, n)
        train_data["order_id"] = [f"SO{i:06d}" for i in range(n)]
        train_df = pd.DataFrame(train_data)
        
        train_path = pipeline_workspace / "processed" / "train" / "train.csv"
        train_df.to_csv(train_path, index=False)
        
        loaded_train = pd.read_csv(train_path)
        x_train = loaded_train[TRAIN_FEATURES]
        y_train = loaded_train[TRAIN_TARGET]
        
        model = RandomForestClassifier(
            n_estimators=50,
            max_depth=10,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1,
        )
        model.fit(x_train, y_train)
        
        model_path = pipeline_workspace / "model" / "model.joblib"
        joblib.dump(model, model_path)
        
        assert model_path.exists()
        assert model_path.stat().st_size > 0

    def test_evaluation_step(self, pipeline_workspace: Path) -> None:
        """Test evaluation step using trained model."""
        np.random.seed(42)
        n_train, n_test = 400, 100
        
        train_data = {col: np.random.uniform(0, 100, n_train) for col in TRAIN_FEATURES}
        train_data["late_flag"] = np.random.randint(0, 2, n_train)
        train_df = pd.DataFrame(train_data)
        
        test_data = {col: np.random.uniform(0, 100, n_test) for col in TRAIN_FEATURES}
        test_data["late_flag"] = np.random.randint(0, 2, n_test)
        test_data["order_id"] = [f"SO{i:06d}" for i in range(n_test)]
        test_df = pd.DataFrame(test_data)
        
        model = RandomForestClassifier(n_estimators=50, max_depth=10, random_state=42)
        model.fit(train_df[TRAIN_FEATURES], train_df["late_flag"])
        
        model_path = pipeline_workspace / "model" / "model.joblib"
        joblib.dump(model, model_path)
        
        test_path = pipeline_workspace / "processed" / "test" / "test.csv"
        test_df.to_csv(test_path, index=False)
        
        loaded_model = joblib.load(model_path)
        loaded_test = pd.read_csv(test_path)
        
        x_test = loaded_test[TRAIN_FEATURES]
        y_test = loaded_test[TRAIN_TARGET]
        
        predictions = loaded_model.predict(x_test)
        probabilities = loaded_model.predict_proba(x_test)[:, 1]
        
        from sklearn.metrics import (
            accuracy_score,
            precision_score,
            recall_score,
            roc_auc_score,
        )
        
        metrics = {
            "f1_score": float(f1_score(y_test, predictions)),
            "auc": float(roc_auc_score(y_test, probabilities)),
            "precision": float(precision_score(y_test, predictions)),
            "recall": float(recall_score(y_test, predictions)),
            "accuracy": float(accuracy_score(y_test, predictions)),
            "test_rows": int(len(test_df)),
        }
        
        eval_path = pipeline_workspace / "evaluation" / "evaluation.json"
        with open(eval_path, "w") as f:
            json.dump(metrics, f, indent=2)
        
        assert eval_path.exists()
        assert metrics["f1_score"] >= 0
        assert metrics["auc"] >= 0

    def test_condition_step(self, pipeline_workspace: Path) -> None:
        """Test quality gate condition step."""
        metrics = {
            "f1_score": 0.78,
            "auc": 0.82,
            "precision": 0.75,
            "recall": 0.80,
            "accuracy": 0.85,
            "test_rows": 100,
        }
        
        eval_path = pipeline_workspace / "evaluation" / "evaluation.json"
        with open(eval_path, "w") as f:
            json.dump(metrics, f)
        
        with open(eval_path) as f:
            loaded_metrics = json.load(f)
        
        f1_threshold = 0.75
        passed = loaded_metrics["f1_score"] >= f1_threshold
        
        assert passed is True

    def test_condition_step_failure(self, pipeline_workspace: Path) -> None:
        """Test quality gate failure."""
        metrics = {
            "f1_score": 0.65,
            "auc": 0.70,
            "precision": 0.60,
            "recall": 0.70,
            "accuracy": 0.72,
            "test_rows": 100,
        }
        
        eval_path = pipeline_workspace / "evaluation" / "evaluation.json"
        with open(eval_path, "w") as f:
            json.dump(metrics, f)
        
        with open(eval_path) as f:
            loaded_metrics = json.load(f)
        
        f1_threshold = 0.75
        passed = loaded_metrics["f1_score"] >= f1_threshold
        
        assert passed is False

    def test_full_pipeline_execution(
        self, full_sample_data: pd.DataFrame, pipeline_workspace: Path
    ) -> None:
        """Test complete pipeline from raw data to evaluation."""
        _validate_schema(full_sample_data)
        encoded = _encode_categoricals(full_sample_data)
        model_columns = FEATURE_COLUMNS + CATEGORICAL_COLUMNS + [TARGET_COLUMN, "order_id"]
        prepared = encoded[model_columns].dropna()
        
        train_df, test_df = train_test_split(
            prepared, test_size=0.2, random_state=42, stratify=prepared[TARGET_COLUMN]
        )
        
        train_path = pipeline_workspace / "processed" / "train" / "train.csv"
        test_path = pipeline_workspace / "processed" / "test" / "test.csv"
        train_df.to_csv(train_path, index=False)
        test_df.to_csv(test_path, index=False)
        
        x_train = train_df[TRAIN_FEATURES]
        y_train = train_df[TRAIN_TARGET]
        
        model = RandomForestClassifier(
            n_estimators=100, max_depth=10, random_state=42, class_weight="balanced"
        )
        model.fit(x_train, y_train)
        
        model_path = pipeline_workspace / "model" / "model.joblib"
        joblib.dump(model, model_path)
        
        x_test = test_df[TRAIN_FEATURES]
        y_test = test_df[TRAIN_TARGET]
        predictions = model.predict(x_test)
        
        f1 = f1_score(y_test, predictions)
        
        f1_threshold = 0.3  # Lower threshold for synthetic test data
        passed = f1 >= f1_threshold
        
        assert passed, f"Pipeline failed quality gate: F1={f1:.3f} < {f1_threshold}"
        
        assert train_path.exists()
        assert test_path.exists()
        assert model_path.exists()


class TestPipelineArtifacts:
    """Tests for pipeline artifact handling."""

    def test_artifact_paths_consistent(self, pipeline_workspace: Path) -> None:
        """Verify artifact paths are consistent across steps."""
        expected_paths = [
            pipeline_workspace / "processed" / "train" / "train.csv",
            pipeline_workspace / "processed" / "test" / "test.csv",
            pipeline_workspace / "model" / "model.joblib",
            pipeline_workspace / "evaluation" / "evaluation.json",
        ]
        
        for path in expected_paths:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
            assert path.exists()

    def test_data_quality_report_format(
        self, full_sample_data: pd.DataFrame, pipeline_workspace: Path
    ) -> None:
        """Test data quality report has correct format."""
        report = _build_quality_report(full_sample_data)
        
        assert "row_count" in report
        assert "null_rates" in report
        assert "class_balance" in report
        assert "features" in report
        assert "target" in report
        
        report_path = pipeline_workspace / "processed" / "report" / "data_quality_report.json"
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)
        
        with open(report_path) as f:
            loaded = json.load(f)
        
        assert loaded == report
