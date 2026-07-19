"""Shadow deployment for delay risk model testing.

Enables testing new models in production without affecting live traffic.
Production traffic is mirrored to shadow endpoints for validation.
"""

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional

import boto3
import sagemaker

logger = logging.getLogger(__name__)


@dataclass
class ShadowDeploymentConfig:
    """Configuration for shadow deployment."""
    
    production_endpoint: str
    shadow_endpoint: str
    capture_percentage: float = 100.0
    comparison_metrics: List[str] = None
    
    def __post_init__(self):
        if self.comparison_metrics is None:
            self.comparison_metrics = ["prediction", "probability", "latency_ms"]


class ShadowDeploymentManager:
    """
    Manages shadow deployments for delay risk models.
    
    Shadow deployment pattern:
    1. Production endpoint serves live traffic
    2. Shadow endpoint receives copy of traffic
    3. Shadow predictions are logged, not returned
    4. Compare predictions offline for validation
    """

    def __init__(
        self,
        config: ShadowDeploymentConfig,
        region: Optional[str] = None,
    ) -> None:
        """
        Initialize shadow deployment manager.
        
        Args:
            config: Shadow deployment configuration.
            region: AWS region.
        """
        self.config = config
        self._boto_session = boto3.Session(region_name=region)
        self._runtime_client = self._boto_session.client("sagemaker-runtime")
        self._s3_client = self._boto_session.client("s3")
        
        self._comparison_results = []

    def invoke_with_shadow(
        self,
        payload: Dict[str, Any],
        content_type: str = "application/json",
        log_comparison: bool = True,
    ) -> Dict[str, Any]:
        """
        Invoke production endpoint with shadow mirroring.
        
        Args:
            payload: Inference request payload.
            content_type: Request content type.
            log_comparison: Log comparison between endpoints.
        
        Returns:
            Production prediction (shadow is logged only).
        """
        import time
        
        production_start = time.time()
        production_response = self._runtime_client.invoke_endpoint(
            EndpointName=self.config.production_endpoint,
            ContentType=content_type,
            Body=json.dumps(payload),
        )
        production_latency = (time.time() - production_start) * 1000
        production_result = json.loads(production_response["Body"].read())
        
        if self._should_mirror():
            try:
                shadow_start = time.time()
                shadow_response = self._runtime_client.invoke_endpoint(
                    EndpointName=self.config.shadow_endpoint,
                    ContentType=content_type,
                    Body=json.dumps(payload),
                )
                shadow_latency = (time.time() - shadow_start) * 1000
                shadow_result = json.loads(shadow_response["Body"].read())
                
                if log_comparison:
                    self._log_comparison(
                        payload=payload,
                        production_result=production_result,
                        shadow_result=shadow_result,
                        production_latency=production_latency,
                        shadow_latency=shadow_latency,
                    )
            except Exception as e:
                logger.error("Shadow invocation failed: %s", e)
        
        return production_result

    def _should_mirror(self) -> bool:
        """Determine if request should be mirrored to shadow."""
        import random
        return random.random() * 100 < self.config.capture_percentage

    def _log_comparison(
        self,
        payload: Dict[str, Any],
        production_result: Any,
        shadow_result: Any,
        production_latency: float,
        shadow_latency: float,
    ) -> None:
        """Log comparison between production and shadow predictions."""
        comparison = {
            "timestamp": datetime.utcnow().isoformat(),
            "payload": payload,
            "production": {
                "result": production_result,
                "latency_ms": production_latency,
            },
            "shadow": {
                "result": shadow_result,
                "latency_ms": shadow_latency,
            },
            "predictions_match": self._compare_predictions(
                production_result, shadow_result
            ),
        }
        
        self._comparison_results.append(comparison)
        logger.info(
            "Shadow comparison: match=%s, prod_latency=%.1fms, shadow_latency=%.1fms",
            comparison["predictions_match"],
            production_latency,
            shadow_latency,
        )

    def _compare_predictions(
        self,
        production: Any,
        shadow: Any,
    ) -> bool:
        """Compare production and shadow predictions."""
        if isinstance(production, list) and isinstance(shadow, list):
            if len(production) != len(shadow):
                return False
            
            for prod_item, shadow_item in zip(production, shadow):
                if isinstance(prod_item, dict) and isinstance(shadow_item, dict):
                    if prod_item.get("late_flag_pred") != shadow_item.get("late_flag_pred"):
                        return False
            return True
        
        return production == shadow

    def get_comparison_summary(self) -> Dict[str, Any]:
        """
        Get summary of shadow comparison results.
        
        Returns:
            Comparison statistics.
        """
        if not self._comparison_results:
            return {"total_comparisons": 0, "message": "No comparisons logged"}
        
        total = len(self._comparison_results)
        matches = sum(1 for c in self._comparison_results if c["predictions_match"])
        
        prod_latencies = [c["production"]["latency_ms"] for c in self._comparison_results]
        shadow_latencies = [c["shadow"]["latency_ms"] for c in self._comparison_results]
        
        return {
            "total_comparisons": total,
            "prediction_match_rate": matches / total,
            "prediction_mismatch_rate": (total - matches) / total,
            "production_latency": {
                "mean_ms": sum(prod_latencies) / len(prod_latencies),
                "min_ms": min(prod_latencies),
                "max_ms": max(prod_latencies),
            },
            "shadow_latency": {
                "mean_ms": sum(shadow_latencies) / len(shadow_latencies),
                "min_ms": min(shadow_latencies),
                "max_ms": max(shadow_latencies),
            },
        }

    def analyze_mismatches(self) -> List[Dict[str, Any]]:
        """
        Analyze prediction mismatches between production and shadow.
        
        Returns:
            List of mismatch details.
        """
        mismatches = [
            c for c in self._comparison_results
            if not c["predictions_match"]
        ]
        
        analysis = []
        for mismatch in mismatches:
            analysis.append({
                "timestamp": mismatch["timestamp"],
                "production_prediction": mismatch["production"]["result"],
                "shadow_prediction": mismatch["shadow"]["result"],
                "payload_summary": {
                    k: v for k, v in mismatch["payload"].items()
                    if k in ["order_id", "order_priority", "historical_lead_time_days"]
                },
            })
        
        return analysis

    def export_comparisons(
        self,
        s3_bucket: str,
        s3_prefix: str,
    ) -> str:
        """
        Export comparison results to S3.
        
        Args:
            s3_bucket: S3 bucket name.
            s3_prefix: S3 key prefix.
        
        Returns:
            S3 URI of exported data.
        """
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        s3_key = f"{s3_prefix}/shadow_comparisons_{timestamp}.json"
        
        export_data = {
            "export_timestamp": datetime.utcnow().isoformat(),
            "config": {
                "production_endpoint": self.config.production_endpoint,
                "shadow_endpoint": self.config.shadow_endpoint,
                "capture_percentage": self.config.capture_percentage,
            },
            "summary": self.get_comparison_summary(),
            "comparisons": self._comparison_results,
        }
        
        self._s3_client.put_object(
            Bucket=s3_bucket,
            Key=s3_key,
            Body=json.dumps(export_data, indent=2, default=str),
            ContentType="application/json",
        )
        
        s3_uri = f"s3://{s3_bucket}/{s3_key}"
        logger.info("Exported comparisons to %s", s3_uri)
        return s3_uri

    def validate_shadow_ready(self) -> Dict[str, Any]:
        """
        Validate shadow endpoint is ready for promotion.
        
        Returns:
            Validation result with recommendation.
        """
        summary = self.get_comparison_summary()
        
        if summary["total_comparisons"] == 0:
            return {
                "ready": False,
                "reason": "No comparison data available",
                "recommendation": "Run shadow traffic before evaluation",
            }
        
        match_rate = summary["prediction_match_rate"]
        
        if match_rate >= 0.99:
            return {
                "ready": True,
                "match_rate": match_rate,
                "recommendation": "Shadow model matches production. Safe to promote.",
            }
        elif match_rate >= 0.95:
            return {
                "ready": True,
                "match_rate": match_rate,
                "recommendation": "Minor prediction differences. Review mismatches before promoting.",
                "mismatches": self.analyze_mismatches()[:5],
            }
        else:
            return {
                "ready": False,
                "match_rate": match_rate,
                "reason": f"Match rate {match_rate:.1%} below threshold",
                "recommendation": "Investigate prediction differences before promoting.",
                "mismatches": self.analyze_mismatches()[:10],
            }


def shadow_deployment_cli():
    """CLI for shadow deployment operations."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Shadow deployment management")
    parser.add_argument("--production-endpoint", required=True)
    parser.add_argument("--shadow-endpoint", required=True)
    parser.add_argument("--capture-pct", type=float, default=100.0)
    parser.add_argument("--test-payload", help="JSON payload for testing")
    parser.add_argument("--region", default=None)
    args = parser.parse_args()
    
    config = ShadowDeploymentConfig(
        production_endpoint=args.production_endpoint,
        shadow_endpoint=args.shadow_endpoint,
        capture_percentage=args.capture_pct,
    )
    
    manager = ShadowDeploymentManager(config, region=args.region)
    
    if args.test_payload:
        payload = json.loads(args.test_payload)
        result = manager.invoke_with_shadow(payload)
        print("Production result:", json.dumps(result, indent=2))
        print("\nComparison summary:", json.dumps(manager.get_comparison_summary(), indent=2))
    else:
        print(json.dumps({
            "production_endpoint": args.production_endpoint,
            "shadow_endpoint": args.shadow_endpoint,
            "capture_percentage": args.capture_pct,
            "status": "configured",
        }, indent=2))


if __name__ == "__main__":
    shadow_deployment_cli()
