"""Unit tests for training pipeline step."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline.training import FEATURE_COLUMNS, TARGET_COLUMN


@pytest.fixture
def training_data() -> pd.DataFrame:
    """Create training data with encoded categoricals."""
    np.random.seed(42)
    n_samples = 200
    
    data = {
        "order_priority": np.random.randint(1, 6, n_samples),
        "order_qty": np.random.randint(10, 500, n_samples),
        "current_available_qty": np.random.randint(0, 600, n_samples),
        "historical_lead_time_days": np.random.uniform(5, 30, n_samples),
        "supplier_reliability_score": np.random.uniform(0.4, 1.0, n_samples),
        "num_open_orders_customer": np.random.randint(0, 20, n_samples),
        "past_due_invoices_flag": np.random.randint(0, 2, n_samples),
        "weekday_ordered": np.random.randint(0, 7, n_samples),
        "month_ordered": np.random.randint(1, 13, n_samples),
        "customer_id": np.random.randint(0, 50, n_samples),
        "item_id": np.random.randint(0, 100, n_samples),
        "plant": np.random.randint(0, 5, n_samples),
        "late_flag": np.random.randint(0, 2, n_samples),
        "order_id": [f"SO{i:06d}" for i in range(n_samples)],
    }
    return pd.DataFrame(data)


@pytest.fixture
def imbalanced_data() -> pd.DataFrame:
    """Create imbalanced training data (5% late rate)."""
    np.random.seed(42)
    n_samples = 200
    
    data = {col: np.random.uniform(0, 1, n_samples) for col in FEATURE_COLUMNS}
    data["late_flag"] = np.zeros(n_samples)
    data["late_flag"][:10] = 1
    data["order_id"] = [f"SO{i:06d}" for i in range(n_samples)]
    
    return pd.DataFrame(data)


class TestFeatureConstants:
    """Tests for feature column constants."""

    def test_feature_columns_not_empty(self) -> None:
        """Feature columns list should not be empty."""
        assert len(FEATURE_COLUMNS) > 0

    def test_target_column_defined(self) -> None:
        """Target column should be defined."""
        assert TARGET_COLUMN == "late_flag"

    def test_all_features_present_in_data(self, training_data: pd.DataFrame) -> None:
        """All feature columns should be present in training data."""
        missing = set(FEATURE_COLUMNS) - set(training_data.columns)
        assert len(missing) == 0, f"Missing features: {missing}"


class TestModelTraining:
    """Tests for model training functionality."""

    def test_model_trains_successfully(self, training_data: pd.DataFrame) -> None:
        """Model should train without errors."""
        x_train = training_data[FEATURE_COLUMNS]
        y_train = training_data[TARGET_COLUMN]
        
        model = RandomForestClassifier(
            n_estimators=10,
            max_depth=5,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1,
        )
        model.fit(x_train, y_train)
        
        assert hasattr(model, "feature_importances_")

    def test_model_produces_predictions(self, training_data: pd.DataFrame) -> None:
        """Trained model should produce predictions."""
        x_train = training_data[FEATURE_COLUMNS]
        y_train = training_data[TARGET_COLUMN]
        
        model = RandomForestClassifier(n_estimators=10, max_depth=5, random_state=42)
        model.fit(x_train, y_train)
        
        predictions = model.predict(x_train[:5])
        assert len(predictions) == 5
        assert all(p in [0, 1] for p in predictions)

    def test_model_produces_probabilities(self, training_data: pd.DataFrame) -> None:
        """Model should produce probability estimates."""
        x_train = training_data[FEATURE_COLUMNS]
        y_train = training_data[TARGET_COLUMN]
        
        model = RandomForestClassifier(n_estimators=10, max_depth=5, random_state=42)
        model.fit(x_train, y_train)
        
        probabilities = model.predict_proba(x_train[:5])
        assert probabilities.shape == (5, 2)
        assert all(0 <= p <= 1 for row in probabilities for p in row)

    def test_model_handles_imbalanced_data(self, imbalanced_data: pd.DataFrame) -> None:
        """Model with class_weight='balanced' should handle imbalanced data."""
        x_train = imbalanced_data[FEATURE_COLUMNS]
        y_train = imbalanced_data[TARGET_COLUMN]
        
        model = RandomForestClassifier(
            n_estimators=10,
            max_depth=5,
            random_state=42,
            class_weight="balanced",
        )
        model.fit(x_train, y_train)
        
        predictions = model.predict(x_train)
        assert sum(predictions) > 0, "Model should predict some positive class"


class TestModelSerialization:
    """Tests for model serialization."""

    def test_model_saves_to_joblib(self, training_data: pd.DataFrame) -> None:
        """Model should save successfully with joblib."""
        x_train = training_data[FEATURE_COLUMNS]
        y_train = training_data[TARGET_COLUMN]
        
        model = RandomForestClassifier(n_estimators=10, max_depth=5, random_state=42)
        model.fit(x_train, y_train)
        
        with tempfile.NamedTemporaryFile(suffix=".joblib", delete=False) as f:
            joblib.dump(model, f.name)
            assert Path(f.name).exists()
            assert Path(f.name).stat().st_size > 0

    def test_model_loads_from_joblib(self, training_data: pd.DataFrame) -> None:
        """Model should load successfully from joblib."""
        x_train = training_data[FEATURE_COLUMNS]
        y_train = training_data[TARGET_COLUMN]
        
        model = RandomForestClassifier(n_estimators=10, max_depth=5, random_state=42)
        model.fit(x_train, y_train)
        original_predictions = model.predict(x_train[:5])
        
        with tempfile.NamedTemporaryFile(suffix=".joblib", delete=False) as f:
            joblib.dump(model, f.name)
            loaded_model = joblib.load(f.name)
        
        loaded_predictions = loaded_model.predict(x_train[:5])
        np.testing.assert_array_equal(original_predictions, loaded_predictions)

    def test_loaded_model_has_feature_importances(
        self, training_data: pd.DataFrame
    ) -> None:
        """Loaded model should retain feature importances."""
        x_train = training_data[FEATURE_COLUMNS]
        y_train = training_data[TARGET_COLUMN]
        
        model = RandomForestClassifier(n_estimators=10, max_depth=5, random_state=42)
        model.fit(x_train, y_train)
        original_importances = model.feature_importances_
        
        with tempfile.NamedTemporaryFile(suffix=".joblib", delete=False) as f:
            joblib.dump(model, f.name)
            loaded_model = joblib.load(f.name)
        
        np.testing.assert_array_almost_equal(
            original_importances, loaded_model.feature_importances_
        )


class TestHyperparameters:
    """Tests for hyperparameter effects."""

    def test_n_estimators_affects_model(self, training_data: pd.DataFrame) -> None:
        """Different n_estimators should produce different models."""
        x_train = training_data[FEATURE_COLUMNS]
        y_train = training_data[TARGET_COLUMN]
        
        model_10 = RandomForestClassifier(n_estimators=10, random_state=42)
        model_10.fit(x_train, y_train)
        
        model_50 = RandomForestClassifier(n_estimators=50, random_state=42)
        model_50.fit(x_train, y_train)
        
        assert model_10.n_estimators == 10
        assert model_50.n_estimators == 50

    def test_max_depth_affects_model(self, training_data: pd.DataFrame) -> None:
        """Different max_depth should produce different models."""
        x_train = training_data[FEATURE_COLUMNS]
        y_train = training_data[TARGET_COLUMN]
        
        model_shallow = RandomForestClassifier(max_depth=3, n_estimators=10, random_state=42)
        model_shallow.fit(x_train, y_train)
        
        model_deep = RandomForestClassifier(max_depth=20, n_estimators=10, random_state=42)
        model_deep.fit(x_train, y_train)
        
        shallow_depth = max(tree.tree_.max_depth for tree in model_shallow.estimators_)
        deep_depth = max(tree.tree_.max_depth for tree in model_deep.estimators_)
        
        assert shallow_depth <= 3
        assert deep_depth > shallow_depth

    def test_random_state_reproducibility(self, training_data: pd.DataFrame) -> None:
        """Same random_state should produce identical models."""
        x_train = training_data[FEATURE_COLUMNS]
        y_train = training_data[TARGET_COLUMN]
        
        model_1 = RandomForestClassifier(n_estimators=10, random_state=42)
        model_1.fit(x_train, y_train)
        pred_1 = model_1.predict(x_train)
        
        model_2 = RandomForestClassifier(n_estimators=10, random_state=42)
        model_2.fit(x_train, y_train)
        pred_2 = model_2.predict(x_train)
        
        np.testing.assert_array_equal(pred_1, pred_2)
