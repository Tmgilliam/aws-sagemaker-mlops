"""SageMaker Model Monitor — data quality baseline and scheduling.

AWS-native drift detection for ERP delay risk features. Equivalent to:
  - Vertex AI Model Monitoring (feature distribution drift)
  - ERP AI Delay Risk Phase 2 drift_monitor.py (KS-test baseline comparison)

If lead time variance features drift from their training distribution, the model
may underestimate risk for a new category of delays — exactly the operational
failure mode this monitoring is designed to catch.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import boto3
from sagemaker.model_monitor import (
    CronExpressionGenerator,
    DataCaptureConfig,
    DefaultModelMonitor,
    ModelQualityMonitor,
)

logger = logging.getLogger(__name__)

# ERP operational features monitored for distribution drift.
ERP_NUMERIC_FEATURES = [
    "historical_lead_time_days",
    "supplier_reliability_score",
    "current_available_qty",
    "num_open_orders_customer",
    "order_qty",
    "order_priority",
]

ERP_FEATURE_LABELS = {
    "historical_lead_time_days": "Lead Time Variance",
    "supplier_reliability_score": "Supplier Reliability",
    "current_available_qty": "Inventory Coverage (ATP)",
    "num_open_orders_customer": "Customer Backlog",
    "order_qty": "Order Quantity",
    "order_priority": "Order Priority",
}


class DataQualityMonitor:
    """
    SageMaker Model Monitor wrapper for ERP delay risk data quality.

    Establishes a training baseline, schedules ongoing monitoring against a
    real-time endpoint, and surfaces constraint violations in operations language.
    """

    def __init__(
        self,
        role_arn: str,
        instance_type: str = "ml.m5.large",
        volume_size_in_gb: int = 20,
        max_runtime_in_seconds: int = 3600,
        region: Optional[str] = None,
    ) -> None:
        self.role_arn = role_arn
        self.instance_type = instance_type
        self.volume_size_in_gb = volume_size_in_gb
        self.max_runtime_in_seconds = max_runtime_in_seconds
        self.region = region
        self._session = boto3.Session(region_name=region)
        self._sagemaker = self._session.client("sagemaker")
        self._monitor = DefaultModelMonitor(
            role=role_arn,
            instance_type=instance_type,
            volume_size_in_gb=volume_size_in_gb,
            max_runtime_in_seconds=max_runtime_in_seconds,
            sagemaker_session=self._boto3_sagemaker_session(),
        )

    def _boto3_sagemaker_session(self):
        import sagemaker

        return sagemaker.Session(boto_session=self._session)

    def create_baseline(
        self,
        training_data_s3_uri: str,
        output_s3_uri: str,
        dataset_format: str = "csv",
        record_preprocessor_script: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Run a baseline job to establish feature distribution statistics.

        Args:
            training_data_s3_uri: S3 URI to training CSV used at model build time.
            output_s3_uri: S3 prefix for baseline statistics and constraints.
            dataset_format: Input format (csv or jsonlines).
            record_preprocessor_script: Optional preprocessor for captured records.

        Returns:
            Metadata including baseline job name and output location.
        """
        logger.info("Creating data quality baseline from %s", training_data_s3_uri)
        self._monitor.suggest_baseline(
            baseline_dataset=training_data_s3_uri,
            dataset_format=dataset_format,
            output_s3_uri=output_s3_uri,
            record_preprocessor_script=record_preprocessor_script,
        )
        baseline_job_name = self._monitor.latest_baseline_job_name
        return {
            "baseline_job_name": baseline_job_name,
            "baseline_s3_uri": output_s3_uri,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "monitored_features": ERP_NUMERIC_FEATURES,
        }

    def create_monitoring_schedule(
        self,
        endpoint_name: str,
        baseline_s3_uri: str,
        schedule_cron: str = CronExpressionGenerator.hourly(),
        monitoring_output_s3_uri: Optional[str] = None,
        enable_cloudwatch_metrics: bool = True,
    ) -> Dict[str, Any]:
        """
        Create a recurring monitoring schedule for a SageMaker endpoint.

        Args:
            endpoint_name: Real-time endpoint to monitor.
            baseline_s3_uri: S3 URI from create_baseline().
            schedule_cron: Cron expression (hourly or daily recommended).
            monitoring_output_s3_uri: S3 prefix for monitoring reports.
            enable_cloudwatch_metrics: Publish violation metrics to CloudWatch.

        Returns:
            Schedule metadata including schedule name and cron expression.
        """
        output_uri = monitoring_output_s3_uri or f"{baseline_s3_uri}/monitoring"
        logger.info(
            "Creating monitoring schedule for endpoint %s (%s)",
            endpoint_name,
            schedule_cron,
        )
        self._monitor.create_monitoring_schedule(
            monitor_schedule_name=f"{endpoint_name}-data-quality",
            endpoint_input=endpoint_name,
            output_s3_uri=output_uri,
            statistics=self._monitor.baseline_statistics(),
            constraints=self._monitor.suggested_constraints(),
            schedule_cron_expression=schedule_cron,
            enable_cloudwatch_metrics=enable_cloudwatch_metrics,
        )
        return {
            "schedule_name": f"{endpoint_name}-data-quality",
            "endpoint_name": endpoint_name,
            "schedule_cron": schedule_cron,
            "monitoring_output_s3_uri": output_uri,
            "baseline_s3_uri": baseline_s3_uri,
        }

    def get_latest_violations(
        self,
        schedule_name: Optional[str] = None,
        endpoint_name: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve constraint violations from the latest monitoring execution.

        Provide either schedule_name or endpoint_name (resolves to
        `{endpoint_name}-data-quality`).
        """
        resolved_schedule = schedule_name
        if not resolved_schedule:
            if not endpoint_name:
                raise ValueError("Provide schedule_name or endpoint_name")
            resolved_schedule = f"{endpoint_name}-data-quality"

        response = self._sagemaker.list_monitoring_executions(
            MonitoringScheduleName=resolved_schedule,
            SortBy="ScheduledTime",
            SortOrder="Descending",
            MaxResults=1,
        )
        summaries = response.get("MonitoringExecutionSummaries", [])
        if not summaries:
            return []

        execution = summaries[0]
        if execution.get("MonitoringExecutionStatus") != "Completed":
            return [
                {
                    "status": execution.get("MonitoringExecutionStatus"),
                    "message": "Latest monitoring run did not complete successfully.",
                }
            ]

        report_uri = execution.get("MonitoringOutput", {}).get("S3Output", {}).get("S3Uri")
        if not report_uri:
            return []

        violations = self._load_violations_from_s3(report_uri)
        return violations

    def _load_violations_from_s3(self, report_s3_uri: str) -> List[Dict[str, Any]]:
        """Parse constraint violations JSON from a Model Monitor S3 report."""
        if not report_s3_uri.startswith("s3://"):
            raise ValueError(f"Expected S3 URI, got: {report_s3_uri}")

        _, _, remainder = report_s3_uri.partition("s3://")
        bucket, _, prefix = remainder.partition("/")
        s3 = self._session.client("s3")

        paginator = s3.get_paginator("list_objects_v2")
        violation_objects = []
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                if "constraint_violations" in key and key.endswith(".json"):
                    violation_objects.append(key)

        if not violation_objects:
            return []

        latest_key = sorted(violation_objects)[-1]
        body = s3.get_object(Bucket=bucket, Key=latest_key)["Body"].read()
        payload = json.loads(body)
        return payload.get("violations", [])

    def interpret_violations(self, violations: List[Dict[str, Any]]) -> str:
        """
        Return a human-readable summary of feature drift and operational impact.

        Connects statistical constraint breaches to ERP planning implications.
        """
        if not violations:
            return (
                "No data quality violations detected. ERP feature distributions "
                "are within training baseline constraints."
            )

        lines = [
            "DATA QUALITY ALERT — ERP Delay Risk Model",
            f"Violations detected: {len(violations)}",
            "",
        ]

        for violation in violations:
            feature = violation.get("feature_name", "unknown_feature")
            label = ERP_FEATURE_LABELS.get(feature, feature.replace("_", " ").title())
            constraint = violation.get("constraint_check_type", "distribution")
            observed = violation.get("description", violation.get("violation", ""))

            implication = self._operational_implication(feature)
            lines.extend(
                [
                    f"Feature: {label} ({feature})",
                    f"  Check: {constraint}",
                    f"  Detail: {observed}",
                    f"  Operational implication: {implication}",
                    "",
                ]
            )

        lines.append(
            "Recommended action: Review recent ERP extracts for supplier or lead-time "
            "changes before trusting delay risk scores for expedite decisions."
        )
        return "\n".join(lines)

    @staticmethod
    def _operational_implication(feature: str) -> str:
        """Map a drifting ERP feature to a planning consequence."""
        implications = {
            "historical_lead_time_days": (
                "Lead time variance has shifted. The model may underestimate delay "
                "risk for orders in categories with longer or more volatile lead times."
            ),
            "supplier_reliability_score": (
                "Supplier reliability distribution has changed. Risk scores may not "
                "reflect current vendor performance — review flagged suppliers."
            ),
            "current_available_qty": (
                "Inventory coverage (ATP) patterns have drifted. ATP-driven risk "
                "signals may be miscalibrated for current stock positions."
            ),
            "num_open_orders_customer": (
                "Customer backlog distribution has shifted. Backlog pressure may be "
                "under- or over-weighted in current predictions."
            ),
            "order_qty": (
                "Order size distribution has changed. Large-order delay patterns "
                "may no longer match training assumptions."
            ),
            "order_priority": (
                "Priority tier mix has shifted. Expedite vs. standard order scoring "
                "may need recalibration."
            ),
        }
        return implications.get(
            feature,
            "Feature distribution drift detected. Model calibration may be stale.",
        )

    @staticmethod
    def build_data_capture_config(
        sampling_percentage: int = 100,
        capture_content_type: Optional[List[str]] = None,
    ) -> DataCaptureConfig:
        """Return a DataCaptureConfig for endpoint deployment."""
        return DataCaptureConfig(
            enable_capture=True,
            sampling_percentage=sampling_percentage,
            capture_content_type=capture_content_type or ["text/csv", "application/json"],
        )


class ModelQualityMonitorSetup:
    """
    Companion setup for SageMaker Model Quality Monitor (prediction drift).

    Tracks F1 degradation over time — the SageMaker equivalent of the
    model quality checks documented in ERP AI Delay Risk Phase 2.
    """

    def __init__(
        self,
        role_arn: str,
        instance_type: str = "ml.m5.large",
        region: Optional[str] = None,
    ) -> None:
        self.role_arn = role_arn
        self.instance_type = instance_type
        self._session = boto3.Session(region_name=region)
        import sagemaker

        self._monitor = ModelQualityMonitor(
            role=role_arn,
            instance_type=instance_type,
            sagemaker_session=sagemaker.Session(boto_session=self._session),
        )

    def create_baseline(
        self,
        baseline_dataset_s3_uri: str,
        output_s3_uri: str,
        problem_type: str = "BinaryClassification",
        inference_attribute: str = "late_flag_pred",
        probability_attribute: str = "late_probability",
        ground_truth_attribute: str = "late_flag",
    ) -> Dict[str, Any]:
        """Establish model quality baseline from labeled ground-truth dataset."""
        self._monitor.suggest_baseline(
            baseline_dataset=baseline_dataset_s3_uri,
            dataset_format="csv",
            output_s3_uri=output_s3_uri,
            problem_type=problem_type,
            inference_attribute=inference_attribute,
            probability_attribute=probability_attribute,
            ground_truth_attribute=ground_truth_attribute,
        )
        return {
            "baseline_job_name": self._monitor.latest_baseline_job_name,
            "baseline_s3_uri": output_s3_uri,
            "problem_type": problem_type,
        }
