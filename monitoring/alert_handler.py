"""Lambda function for handling MLOps alerts and violations.

Processes Model Monitor violations, pipeline failures, and endpoint issues.
Enriches alerts with operational context and routes to appropriate channels.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from typing import Any, Dict, List, Optional

import boto3

logger = logging.getLogger()
logger.setLevel(logging.INFO)

SNS_TOPIC_ARN = os.environ.get("SNS_TOPIC_ARN", "")
SLACK_WEBHOOK_SECRET = os.environ.get("SLACK_WEBHOOK_SECRET", "")
ENVIRONMENT = os.environ.get("ENVIRONMENT", "dev")
PROJECT_NAME = os.environ.get("PROJECT_NAME", "erp-delay-risk")


class AlertHandler:
    """
    Handles MLOps alerts from various AWS services.
    
    Processes events from:
    - SageMaker Model Monitor (data quality violations)
    - SageMaker Pipelines (execution failures)
    - SageMaker Endpoints (health issues)
    - CloudWatch Alarms (metric breaches)
    """

    def __init__(self) -> None:
        self._sns_client = boto3.client("sns")
        self._sm_client = boto3.client("sagemaker")
        self._s3_client = boto3.client("s3")

    def handle_event(self, event: Dict[str, Any]) -> Dict[str, Any]:
        """
        Route event to appropriate handler based on source.
        
        Args:
            event: EventBridge event payload.
        
        Returns:
            Handler response.
        """
        source = event.get("source", "")
        detail_type = event.get("detail-type", "")
        detail = event.get("detail", {})
        
        logger.info("Handling event: source=%s, detail_type=%s", source, detail_type)
        
        if "Model Monitor" in detail_type:
            return self._handle_model_monitor_event(detail)
        elif "Pipeline" in detail_type:
            return self._handle_pipeline_event(detail)
        elif "Model Package" in detail_type:
            return self._handle_model_approval_event(detail)
        elif source == "aws.cloudwatch":
            return self._handle_cloudwatch_alarm(detail)
        else:
            logger.warning("Unhandled event type: %s", detail_type)
            return {"status": "skipped", "reason": "unhandled_event_type"}

    def _handle_model_monitor_event(self, detail: Dict[str, Any]) -> Dict[str, Any]:
        """Handle Model Monitor execution completion events."""
        status = detail.get("MonitoringExecutionStatus", "")
        schedule_name = detail.get("MonitoringScheduleName", "")
        
        if status == "CompletedWithViolations":
            violations = self._get_monitor_violations(detail)
            
            alert = self._build_monitor_alert(
                schedule_name=schedule_name,
                status=status,
                violations=violations,
            )
            
            self._send_alert(alert)
            
            return {"status": "alert_sent", "violations_count": len(violations)}
        
        elif status == "Failed":
            alert = {
                "title": "Model Monitor Execution Failed",
                "severity": "HIGH",
                "environment": ENVIRONMENT,
                "details": {
                    "schedule_name": schedule_name,
                    "status": status,
                    "failure_reason": detail.get("FailureReason", "Unknown"),
                },
                "timestamp": datetime.utcnow().isoformat(),
            }
            
            self._send_alert(alert)
            return {"status": "alert_sent", "failure": True}
        
        return {"status": "ok", "monitor_status": status}

    def _handle_pipeline_event(self, detail: Dict[str, Any]) -> Dict[str, Any]:
        """Handle SageMaker Pipeline execution events."""
        status = detail.get("currentPipelineExecutionStatus", "")
        pipeline_name = detail.get("pipelineName", "")
        execution_arn = detail.get("pipelineExecutionArn", "")
        
        if status == "Failed":
            failure_reason = self._get_pipeline_failure_reason(execution_arn)
            
            alert = {
                "title": "Pipeline Execution Failed",
                "severity": "HIGH",
                "environment": ENVIRONMENT,
                "details": {
                    "pipeline_name": pipeline_name,
                    "execution_arn": execution_arn,
                    "status": status,
                    "failure_reason": failure_reason,
                },
                "action_required": "Review pipeline logs and fix the failing step",
                "timestamp": datetime.utcnow().isoformat(),
            }
            
            self._send_alert(alert)
            return {"status": "alert_sent", "failure": True}
        
        elif status == "Succeeded":
            metrics = self._get_pipeline_metrics(execution_arn)
            
            notification = {
                "title": "Pipeline Execution Succeeded",
                "severity": "INFO",
                "environment": ENVIRONMENT,
                "details": {
                    "pipeline_name": pipeline_name,
                    "execution_arn": execution_arn,
                    "metrics": metrics,
                },
                "timestamp": datetime.utcnow().isoformat(),
            }
            
            self._send_notification(notification)
            return {"status": "notification_sent", "metrics": metrics}
        
        return {"status": "ok", "pipeline_status": status}

    def _handle_model_approval_event(self, detail: Dict[str, Any]) -> Dict[str, Any]:
        """Handle model package approval status changes."""
        approval_status = detail.get("ModelApprovalStatus", "")
        model_package_arn = detail.get("ModelPackageArn", "")
        model_package_group = detail.get("ModelPackageGroupName", "")
        
        if approval_status == "Approved":
            notification = {
                "title": "Model Approved for Deployment",
                "severity": "INFO",
                "environment": ENVIRONMENT,
                "details": {
                    "model_package_arn": model_package_arn,
                    "model_package_group": model_package_group,
                    "approval_status": approval_status,
                },
                "next_steps": "Model is ready for deployment to endpoint",
                "timestamp": datetime.utcnow().isoformat(),
            }
            
            self._send_notification(notification)
            return {"status": "notification_sent", "approved": True}
        
        elif approval_status == "Rejected":
            alert = {
                "title": "Model Rejected",
                "severity": "MEDIUM",
                "environment": ENVIRONMENT,
                "details": {
                    "model_package_arn": model_package_arn,
                    "model_package_group": model_package_group,
                    "approval_status": approval_status,
                },
                "action_required": "Review model metrics and retrain if necessary",
                "timestamp": datetime.utcnow().isoformat(),
            }
            
            self._send_alert(alert)
            return {"status": "alert_sent", "rejected": True}
        
        return {"status": "ok", "approval_status": approval_status}

    def _handle_cloudwatch_alarm(self, detail: Dict[str, Any]) -> Dict[str, Any]:
        """Handle CloudWatch alarm state changes."""
        alarm_name = detail.get("alarmName", "")
        state = detail.get("state", {})
        new_state = state.get("value", "")
        reason = state.get("reason", "")
        
        if new_state == "ALARM":
            alert = {
                "title": f"CloudWatch Alarm: {alarm_name}",
                "severity": "HIGH",
                "environment": ENVIRONMENT,
                "details": {
                    "alarm_name": alarm_name,
                    "state": new_state,
                    "reason": reason,
                },
                "timestamp": datetime.utcnow().isoformat(),
            }
            
            self._send_alert(alert)
            return {"status": "alert_sent", "alarm_state": new_state}
        
        elif new_state == "OK":
            notification = {
                "title": f"CloudWatch Alarm Resolved: {alarm_name}",
                "severity": "INFO",
                "environment": ENVIRONMENT,
                "details": {
                    "alarm_name": alarm_name,
                    "state": new_state,
                    "reason": reason,
                },
                "timestamp": datetime.utcnow().isoformat(),
            }
            
            self._send_notification(notification)
            return {"status": "notification_sent", "alarm_state": new_state}
        
        return {"status": "ok", "alarm_state": new_state}

    def _get_monitor_violations(self, detail: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Retrieve violation details from Model Monitor output."""
        output_s3_uri = (
            detail.get("MonitoringOutput", {})
            .get("S3Output", {})
            .get("S3Uri", "")
        )
        
        if not output_s3_uri:
            return []
        
        try:
            bucket, key_prefix = self._parse_s3_uri(output_s3_uri)
            
            response = self._s3_client.list_objects_v2(
                Bucket=bucket,
                Prefix=key_prefix,
            )
            
            for obj in response.get("Contents", []):
                if "constraint_violations" in obj["Key"]:
                    violation_obj = self._s3_client.get_object(
                        Bucket=bucket,
                        Key=obj["Key"],
                    )
                    violations = json.loads(violation_obj["Body"].read())
                    return violations.get("violations", [])
            
        except Exception as e:
            logger.error("Failed to retrieve violations: %s", e)
        
        return []

    def _build_monitor_alert(
        self,
        schedule_name: str,
        status: str,
        violations: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Build a structured alert for Model Monitor violations."""
        from monitoring.data_quality_monitor import DataQualityMonitor
        
        violation_summary = []
        for v in violations[:5]:
            feature = v.get("feature_name", "unknown")
            constraint = v.get("constraint_check_type", "unknown")
            description = v.get("description", "")
            
            violation_summary.append({
                "feature": feature,
                "constraint": constraint,
                "description": description[:200],
            })
        
        return {
            "title": "Data Quality Violations Detected",
            "severity": "HIGH",
            "environment": ENVIRONMENT,
            "details": {
                "schedule_name": schedule_name,
                "status": status,
                "total_violations": len(violations),
                "violations": violation_summary,
            },
            "operational_impact": (
                "Feature distributions have drifted from training baseline. "
                "Model predictions may not reflect current operational reality. "
                "Review ERP extracts for supplier or lead-time changes."
            ),
            "action_required": "Review drift report and consider model retraining",
            "timestamp": datetime.utcnow().isoformat(),
        }

    def _get_pipeline_failure_reason(self, execution_arn: str) -> str:
        """Get failure reason from pipeline execution."""
        try:
            response = self._sm_client.describe_pipeline_execution(
                PipelineExecutionArn=execution_arn
            )
            return response.get("FailureReason", "Unknown failure reason")
        except Exception as e:
            logger.error("Failed to get pipeline failure reason: %s", e)
            return str(e)

    def _get_pipeline_metrics(self, execution_arn: str) -> Dict[str, Any]:
        """Get metrics from successful pipeline execution."""
        return {"execution_arn": execution_arn}

    def _send_alert(self, alert: Dict[str, Any]) -> None:
        """Send alert to SNS topic."""
        if SNS_TOPIC_ARN:
            self._sns_client.publish(
                TopicArn=SNS_TOPIC_ARN,
                Subject=f"[{alert['severity']}] {alert['title']}",
                Message=json.dumps(alert, indent=2),
            )
            logger.info("Alert sent to SNS: %s", alert["title"])

    def _send_notification(self, notification: Dict[str, Any]) -> None:
        """Send non-critical notification."""
        if SNS_TOPIC_ARN:
            self._sns_client.publish(
                TopicArn=SNS_TOPIC_ARN,
                Subject=f"[INFO] {notification['title']}",
                Message=json.dumps(notification, indent=2),
            )

    @staticmethod
    def _parse_s3_uri(s3_uri: str) -> tuple:
        """Parse S3 URI into bucket and key."""
        if not s3_uri.startswith("s3://"):
            raise ValueError(f"Invalid S3 URI: {s3_uri}")
        
        path = s3_uri[5:]
        bucket, _, key = path.partition("/")
        return bucket, key


def handler(event: Dict[str, Any], context: Any) -> Dict[str, Any]:
    """Lambda handler entry point."""
    logger.info("Received event: %s", json.dumps(event))
    
    alert_handler = AlertHandler()
    
    try:
        result = alert_handler.handle_event(event)
        logger.info("Handler result: %s", result)
        return {"statusCode": 200, "body": json.dumps(result)}
    except Exception as e:
        logger.error("Handler error: %s", e, exc_info=True)
        return {"statusCode": 500, "body": json.dumps({"error": str(e)})}


if __name__ == "__main__":
    test_event = {
        "source": "aws.sagemaker",
        "detail-type": "SageMaker Model Monitor Execution State Change",
        "detail": {
            "MonitoringScheduleName": "erp-delay-risk-data-quality",
            "MonitoringExecutionStatus": "CompletedWithViolations",
        },
    }
    
    result = handler(test_event, None)
    print(json.dumps(result, indent=2))
