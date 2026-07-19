"""SHAP-based model explanations for ERP delay risk predictions.

Provides local and global feature explanations using SHAP (SHapley Additive exPlanations).
Translates technical SHAP values into operations-meaningful insights.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import joblib
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

FEATURE_LABELS = {
    "historical_lead_time_days": "Lead Time (days)",
    "supplier_reliability_score": "Supplier Reliability",
    "current_available_qty": "Available Inventory (ATP)",
    "num_open_orders_customer": "Customer Backlog",
    "past_due_invoices_flag": "AR Past Due Flag",
    "order_priority": "Order Priority",
    "order_qty": "Order Quantity",
    "weekday_ordered": "Day of Week",
    "month_ordered": "Month",
    "customer_id": "Customer",
    "item_id": "Item/SKU",
    "plant": "Plant/Facility",
}

FEATURE_INTERPRETATION = {
    "historical_lead_time_days": {
        "high_risk": "Long historical lead times increase delay probability",
        "low_risk": "Short lead times suggest on-time delivery likely",
    },
    "supplier_reliability_score": {
        "high_risk": "Low supplier reliability increases delay risk",
        "low_risk": "High supplier reliability reduces delay risk",
    },
    "current_available_qty": {
        "high_risk": "Low inventory coverage may cause delays",
        "low_risk": "Sufficient inventory supports on-time delivery",
    },
    "num_open_orders_customer": {
        "high_risk": "High customer backlog may strain fulfillment",
        "low_risk": "Low backlog suggests capacity for timely delivery",
    },
    "past_due_invoices_flag": {
        "high_risk": "AR issues may correlate with operational challenges",
        "low_risk": "Clean AR suggests smooth operations",
    },
}


class SHAPExplainer:
    """
    SHAP-based explainability for delay risk predictions.
    
    Provides:
    - Global feature importance via mean |SHAP values|
    - Local explanations for individual predictions
    - Operations-friendly interpretation of SHAP contributions
    """

    def __init__(
        self,
        model: Any = None,
        model_path: Optional[str] = None,
        feature_names: Optional[List[str]] = None,
    ) -> None:
        """
        Initialize SHAP explainer.
        
        Args:
            model: Trained model object.
            model_path: Path to saved model file.
            feature_names: List of feature names in model input order.
        """
        if model is not None:
            self.model = model
        elif model_path:
            self.model = joblib.load(model_path)
        else:
            self.model = None
        
        self.feature_names = feature_names or list(FEATURE_LABELS.keys())
        self._explainer = None
        self._shap_values = None

    def fit(self, X: Union[pd.DataFrame, np.ndarray], max_samples: int = 100) -> "SHAPExplainer":
        """
        Fit the SHAP explainer on background data.
        
        Args:
            X: Background dataset for SHAP computation.
            max_samples: Maximum samples for background (performance).
        
        Returns:
            Self for method chaining.
        """
        try:
            import shap
        except ImportError:
            raise ImportError("SHAP not installed. Run: pip install shap")
        
        if isinstance(X, pd.DataFrame):
            X_bg = X.values
            if self.feature_names is None:
                self.feature_names = list(X.columns)
        else:
            X_bg = X
        
        if len(X_bg) > max_samples:
            indices = np.random.choice(len(X_bg), max_samples, replace=False)
            X_bg = X_bg[indices]
        
        self._explainer = shap.TreeExplainer(self.model, X_bg)
        logger.info("SHAP explainer fitted with %d background samples", len(X_bg))
        
        return self

    def explain(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        return_raw: bool = False,
    ) -> Union[np.ndarray, Dict[str, Any]]:
        """
        Compute SHAP values for input data.
        
        Args:
            X: Input features to explain.
            return_raw: Return raw SHAP values instead of structured dict.
        
        Returns:
            SHAP values or structured explanation dict.
        """
        if self._explainer is None:
            raise RuntimeError("Explainer not fitted. Call fit() first.")
        
        if isinstance(X, pd.DataFrame):
            X_vals = X.values
        else:
            X_vals = X
        
        shap_values = self._explainer.shap_values(X_vals)
        
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        
        if return_raw:
            return shap_values
        
        return self._structure_explanations(X_vals, shap_values)

    def explain_prediction(
        self,
        features: Dict[str, Any],
        prediction: int,
        probability: float,
    ) -> Dict[str, Any]:
        """
        Generate human-readable explanation for a single prediction.
        
        Args:
            features: Input feature values.
            prediction: Model prediction (0 or 1).
            probability: Prediction probability.
        
        Returns:
            Structured explanation with operational context.
        """
        feature_array = np.array([[features.get(f, 0) for f in self.feature_names]])
        
        shap_values = self.explain(feature_array, return_raw=True)[0]
        
        contributions = []
        for idx, (feat, shap_val) in enumerate(zip(self.feature_names, shap_values)):
            feat_val = feature_array[0, idx]
            direction = "increases" if shap_val > 0 else "decreases"
            
            contributions.append({
                "feature": feat,
                "label": FEATURE_LABELS.get(feat, feat),
                "value": float(feat_val),
                "shap_value": float(shap_val),
                "direction": direction,
                "abs_importance": abs(float(shap_val)),
            })
        
        contributions.sort(key=lambda x: x["abs_importance"], reverse=True)
        
        top_contributors = contributions[:5]
        interpretation = self._interpret_prediction(
            prediction, probability, top_contributors
        )
        
        return {
            "prediction": prediction,
            "probability": probability,
            "prediction_label": "Late" if prediction == 1 else "On-Time",
            "confidence": "High" if abs(probability - 0.5) > 0.3 else "Medium" if abs(probability - 0.5) > 0.15 else "Low",
            "top_contributors": top_contributors,
            "interpretation": interpretation,
            "all_contributions": contributions,
        }

    def get_global_importance(
        self,
        X: Union[pd.DataFrame, np.ndarray],
    ) -> pd.DataFrame:
        """
        Compute global feature importance from SHAP values.
        
        Args:
            X: Dataset to compute importance over.
        
        Returns:
            DataFrame with feature importance rankings.
        """
        shap_values = self.explain(X, return_raw=True)
        
        mean_abs_shap = np.abs(shap_values).mean(axis=0)
        
        importance_df = pd.DataFrame({
            "feature": self.feature_names,
            "label": [FEATURE_LABELS.get(f, f) for f in self.feature_names],
            "mean_abs_shap": mean_abs_shap,
            "std_shap": shap_values.std(axis=0),
        })
        
        importance_df = importance_df.sort_values("mean_abs_shap", ascending=False)
        importance_df["rank"] = range(1, len(importance_df) + 1)
        
        return importance_df

    def _structure_explanations(
        self,
        X: np.ndarray,
        shap_values: np.ndarray,
    ) -> Dict[str, Any]:
        """Structure SHAP values into a readable format."""
        n_samples = len(X)
        
        explanations = []
        for i in range(n_samples):
            exp = {
                "sample_index": i,
                "contributions": {},
            }
            for j, feat in enumerate(self.feature_names):
                exp["contributions"][feat] = {
                    "value": float(X[i, j]),
                    "shap": float(shap_values[i, j]),
                }
            explanations.append(exp)
        
        return {
            "n_samples": n_samples,
            "feature_names": self.feature_names,
            "explanations": explanations,
            "global_importance": dict(zip(
                self.feature_names,
                np.abs(shap_values).mean(axis=0).tolist()
            )),
        }

    def _interpret_prediction(
        self,
        prediction: int,
        probability: float,
        top_contributors: List[Dict],
    ) -> str:
        """Generate natural language interpretation."""
        if prediction == 1:
            base = f"This order has a {probability:.0%} probability of being late."
        else:
            base = f"This order has a {1-probability:.0%} probability of being on-time."
        
        reasons = []
        for contrib in top_contributors[:3]:
            feat = contrib["feature"]
            direction = contrib["direction"]
            
            if feat in FEATURE_INTERPRETATION:
                if direction == "increases" and prediction == 1:
                    reasons.append(FEATURE_INTERPRETATION[feat]["high_risk"])
                elif direction == "decreases" and prediction == 0:
                    reasons.append(FEATURE_INTERPRETATION[feat]["low_risk"])
        
        if reasons:
            base += " Key factors: " + "; ".join(reasons[:2]) + "."
        
        return base

    def save_explanations(
        self,
        explanations: Dict[str, Any],
        output_path: str,
    ) -> None:
        """Save explanations to JSON file."""
        with open(output_path, "w") as f:
            json.dump(explanations, f, indent=2, default=str)
        logger.info("Saved explanations to %s", output_path)

    def plot_summary(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        max_display: int = 10,
        output_path: Optional[str] = None,
    ) -> None:
        """
        Generate SHAP summary plot.
        
        Args:
            X: Dataset to explain.
            max_display: Maximum features to display.
            output_path: Optional path to save plot.
        """
        try:
            import shap
            import matplotlib.pyplot as plt
        except ImportError:
            raise ImportError("SHAP and matplotlib required for plotting")
        
        shap_values = self.explain(X, return_raw=True)
        
        if isinstance(X, pd.DataFrame):
            feature_names = list(X.columns)
        else:
            feature_names = self.feature_names
        
        plt.figure(figsize=(10, 8))
        shap.summary_plot(
            shap_values,
            X,
            feature_names=feature_names,
            max_display=max_display,
            show=False,
        )
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches="tight")
            logger.info("Saved SHAP summary plot to %s", output_path)
        else:
            plt.show()


def explain_prediction_cli():
    """CLI for explaining individual predictions."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Explain delay risk prediction")
    parser.add_argument("--model", required=True, help="Path to model file")
    parser.add_argument("--features", required=True, help="JSON file with features")
    parser.add_argument("--output", help="Output path for explanation")
    args = parser.parse_args()
    
    with open(args.features) as f:
        features = json.load(f)
    
    explainer = SHAPExplainer(model_path=args.model)
    
    explanation = explainer.explain_prediction(
        features=features,
        prediction=1,
        probability=0.75,
    )
    
    print(json.dumps(explanation, indent=2))
    
    if args.output:
        explainer.save_explanations(explanation, args.output)


if __name__ == "__main__":
    explain_prediction_cli()
