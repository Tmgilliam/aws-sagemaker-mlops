"""Slack notification integration for MLOps alerts.

Sends formatted alerts to Slack channels using webhooks or the Slack API.
Provides rich message formatting with operational context.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from typing import Any, Dict, List, Optional
from urllib import request, error

import boto3

logger = logging.getLogger(__name__)

SLACK_WEBHOOK_URL = os.environ.get("SLACK_WEBHOOK_URL", "")
SLACK_WEBHOOK_SECRET_NAME = os.environ.get("SLACK_WEBHOOK_SECRET_NAME", "")
ENVIRONMENT = os.environ.get("ENVIRONMENT", "dev")
PROJECT_NAME = os.environ.get("PROJECT_NAME", "erp-delay-risk")

SEVERITY_COLORS = {
    "CRITICAL": "#dc3545",
    "HIGH": "#fd7e14",
    "MEDIUM": "#ffc107",
    "LOW": "#17a2b8",
    "INFO": "#28a745",
}

SEVERITY_EMOJIS = {
    "CRITICAL": ":rotating_light:",
    "HIGH": ":warning:",
    "MEDIUM": ":large_orange_diamond:",
    "LOW": ":information_source:",
    "INFO": ":white_check_mark:",
}


class SlackNotifier:
    """
    Sends formatted notifications to Slack.

    Supports:
    - Model Monitor violation alerts
    - Pipeline execution notifications
    - Endpoint health alerts
    - Custom operational messages
    """

    def __init__(
        self,
        webhook_url: Optional[str] = None,
        channel: Optional[str] = None,
    ) -> None:
        """
        Initialize Slack notifier.

        Args:
            webhook_url: Slack webhook URL (or retrieve from Secrets Manager).
            channel: Override channel for messages.
        """
        self._webhook_url = webhook_url or self._get_webhook_url()
        self._channel = channel

    def _get_webhook_url(self) -> str:
        """Retrieve webhook URL from environment or Secrets Manager."""
        if SLACK_WEBHOOK_URL:
            return SLACK_WEBHOOK_URL

        if SLACK_WEBHOOK_SECRET_NAME:
            try:
                secrets = boto3.client("secretsmanager")
                response = secrets.get_secret_value(SecretId=SLACK_WEBHOOK_SECRET_NAME)
                secret = json.loads(response["SecretString"])
                return secret.get("webhook_url", "")
            except Exception as e:
                logger.error("Failed to retrieve Slack webhook: %s", e)

        return ""

    def send_alert(self, alert: Dict[str, Any]) -> bool:
        """
        Send an alert to Slack.

        Args:
            alert: Alert dictionary with title, severity, details, etc.

        Returns:
            True if sent successfully.
        """
        if not self._webhook_url:
            logger.warning("No Slack webhook configured")
            return False

        message = self._build_alert_message(alert)
        return self._send_message(message)

    def send_model_monitor_alert(
        self,
        schedule_name: str,
        violations: List[Dict[str, Any]],
        operational_impact: str,
    ) -> bool:
        """
        Send a formatted Model Monitor violation alert.

        Args:
            schedule_name: Name of the monitoring schedule.
            violations: List of violation details.
            operational_impact: Business impact description.

        Returns:
            True if sent successfully.
        """
        blocks = [
            {
                "type": "header",
                "text": {
                    "type": "plain_text",
                    "text": ":warning: Data Quality Violations Detected",
                    "emoji": True,
                },
            },
            {
                "type": "section",
                "fields": [
                    {
                        "type": "mrkdwn",
                        "text": f"*Environment:*\n{ENVIRONMENT}",
                    },
                    {
                        "type": "mrkdwn",
                        "text": f"*Schedule:*\n{schedule_name}",
                    },
                    {
                        "type": "mrkdwn",
                        "text": f"*Violations:*\n{len(violations)}",
                    },
                    {
                        "type": "mrkdwn",
                        "text": f"*Time:*\n{datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}",
                    },
                ],
            },
            {"type": "divider"},
        ]

        for i, violation in enumerate(violations[:5]):
            feature = violation.get("feature_name", "unknown")
            constraint = violation.get("constraint_check_type", "")
            description = violation.get("description", "")[:150]

            blocks.append(
                {
                    "type": "section",
                    "text": {
                        "type": "mrkdwn",
                        "text": f"*{feature}*\n_{constraint}_\n{description}",
                    },
                }
            )

        if len(violations) > 5:
            blocks.append(
                {
                    "type": "context",
                    "elements": [
                        {
                            "type": "mrkdwn",
                            "text": f"_...and {len(violations) - 5} more violations_",
                        }
                    ],
                }
            )

        blocks.extend(
            [
                {"type": "divider"},
                {
                    "type": "section",
                    "text": {
                        "type": "mrkdwn",
                        "text": f"*Operational Impact:*\n{operational_impact}",
                    },
                },
                {
                    "type": "section",
                    "text": {
                        "type": "mrkdwn",
                        "text": "*Action Required:* Review drift report and ERP extracts. Consider model retraining if drift persists.",
                    },
                },
            ]
        )

        message = {
            "blocks": blocks,
            "attachments": [
                {
                    "color": SEVERITY_COLORS["HIGH"],
                }
            ],
        }

        return self._send_message(message)

    def send_pipeline_notification(
        self,
        pipeline_name: str,
        status: str,
        execution_arn: str,
        metrics: Optional[Dict[str, Any]] = None,
        failure_reason: Optional[str] = None,
    ) -> bool:
        """
        Send pipeline execution notification.

        Args:
            pipeline_name: Name of the pipeline.
            status: Execution status (Succeeded, Failed, etc.).
            execution_arn: Pipeline execution ARN.
            metrics: Optional evaluation metrics for successful runs.
            failure_reason: Reason for failure if applicable.

        Returns:
            True if sent successfully.
        """
        if status == "Succeeded":
            emoji = ":white_check_mark:"
            color = SEVERITY_COLORS["INFO"]
            title = "Pipeline Execution Succeeded"
        elif status == "Failed":
            emoji = ":x:"
            color = SEVERITY_COLORS["HIGH"]
            title = "Pipeline Execution Failed"
        else:
            emoji = ":hourglass:"
            color = SEVERITY_COLORS["MEDIUM"]
            title = f"Pipeline Status: {status}"

        blocks = [
            {
                "type": "header",
                "text": {
                    "type": "plain_text",
                    "text": f"{emoji} {title}",
                    "emoji": True,
                },
            },
            {
                "type": "section",
                "fields": [
                    {"type": "mrkdwn", "text": f"*Pipeline:*\n{pipeline_name}"},
                    {"type": "mrkdwn", "text": f"*Environment:*\n{ENVIRONMENT}"},
                    {"type": "mrkdwn", "text": f"*Status:*\n{status}"},
                    {
                        "type": "mrkdwn",
                        "text": f"*Time:*\n{datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}",
                    },
                ],
            },
        ]

        if metrics and status == "Succeeded":
            metrics_text = "\n".join(
                [
                    f"• {k}: {v:.4f}" if isinstance(v, float) else f"• {k}: {v}"
                    for k, v in metrics.items()
                ]
            )
            blocks.append(
                {
                    "type": "section",
                    "text": {
                        "type": "mrkdwn",
                        "text": f"*Evaluation Metrics:*\n```{metrics_text}```",
                    },
                }
            )

        if failure_reason and status == "Failed":
            blocks.append(
                {
                    "type": "section",
                    "text": {
                        "type": "mrkdwn",
                        "text": f"*Failure Reason:*\n```{failure_reason[:500]}```",
                    },
                }
            )

        message = {
            "blocks": blocks,
            "attachments": [{"color": color}],
        }

        return self._send_message(message)

    def send_endpoint_alert(
        self,
        endpoint_name: str,
        alert_type: str,
        details: Dict[str, Any],
    ) -> bool:
        """
        Send endpoint health alert.

        Args:
            endpoint_name: Name of the endpoint.
            alert_type: Type of alert (latency, errors, etc.).
            details: Alert details.

        Returns:
            True if sent successfully.
        """
        blocks = [
            {
                "type": "header",
                "text": {
                    "type": "plain_text",
                    "text": f":rotating_light: Endpoint Alert: {alert_type}",
                    "emoji": True,
                },
            },
            {
                "type": "section",
                "fields": [
                    {"type": "mrkdwn", "text": f"*Endpoint:*\n{endpoint_name}"},
                    {"type": "mrkdwn", "text": f"*Environment:*\n{ENVIRONMENT}"},
                    {"type": "mrkdwn", "text": f"*Alert Type:*\n{alert_type}"},
                    {
                        "type": "mrkdwn",
                        "text": f"*Time:*\n{datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}",
                    },
                ],
            },
            {
                "type": "section",
                "text": {
                    "type": "mrkdwn",
                    "text": f"*Details:*\n```{json.dumps(details, indent=2)}```",
                },
            },
        ]

        message = {
            "blocks": blocks,
            "attachments": [{"color": SEVERITY_COLORS["CRITICAL"]}],
        }

        return self._send_message(message)

    def _build_alert_message(self, alert: Dict[str, Any]) -> Dict[str, Any]:
        """Build Slack message from generic alert dictionary."""
        severity = alert.get("severity", "INFO")
        emoji = SEVERITY_EMOJIS.get(severity, ":information_source:")
        color = SEVERITY_COLORS.get(severity, "#17a2b8")

        blocks = [
            {
                "type": "header",
                "text": {
                    "type": "plain_text",
                    "text": f"{emoji} {alert.get('title', 'Alert')}",
                    "emoji": True,
                },
            },
            {
                "type": "section",
                "fields": [
                    {"type": "mrkdwn", "text": f"*Severity:*\n{severity}"},
                    {
                        "type": "mrkdwn",
                        "text": f"*Environment:*\n{alert.get('environment', ENVIRONMENT)}",
                    },
                ],
            },
        ]

        details = alert.get("details", {})
        if details:
            details_text = json.dumps(details, indent=2, default=str)
            blocks.append(
                {
                    "type": "section",
                    "text": {
                        "type": "mrkdwn",
                        "text": f"*Details:*\n```{details_text[:2000]}```",
                    },
                }
            )

        if alert.get("action_required"):
            blocks.append(
                {
                    "type": "section",
                    "text": {
                        "type": "mrkdwn",
                        "text": f"*Action Required:*\n{alert['action_required']}",
                    },
                }
            )

        return {
            "blocks": blocks,
            "attachments": [{"color": color}],
        }

    def _send_message(self, message: Dict[str, Any]) -> bool:
        """Send message to Slack webhook."""
        if not self._webhook_url:
            logger.warning("No Slack webhook URL configured")
            return False

        if self._channel:
            message["channel"] = self._channel

        try:
            data = json.dumps(message).encode("utf-8")
            req = request.Request(
                self._webhook_url,
                data=data,
                headers={"Content-Type": "application/json"},
            )

            with request.urlopen(req, timeout=10) as response:
                if response.status == 200:
                    logger.info("Slack message sent successfully")
                    return True
                else:
                    logger.error("Slack API error: %s", response.status)
                    return False

        except error.URLError as e:
            logger.error("Failed to send Slack message: %s", e)
            return False


def lambda_handler(event: Dict[str, Any], context: Any) -> Dict[str, Any]:
    """
    Lambda handler for Slack notifications.

    Processes SNS messages and forwards to Slack.
    """
    notifier = SlackNotifier()

    for record in event.get("Records", []):
        if record.get("EventSource") == "aws:sns":
            message = record.get("Sns", {}).get("Message", "{}")

            try:
                alert = json.loads(message)
                notifier.send_alert(alert)
            except json.JSONDecodeError:
                notifier.send_alert(
                    {
                        "title": "SNS Alert",
                        "severity": "INFO",
                        "details": {"message": message},
                    }
                )

    return {"statusCode": 200}


if __name__ == "__main__":
    notifier = SlackNotifier(webhook_url="https://hooks.slack.com/services/YOUR/WEBHOOK/URL")

    notifier.send_model_monitor_alert(
        schedule_name="erp-delay-risk-data-quality",
        violations=[
            {
                "feature_name": "historical_lead_time_days",
                "constraint_check_type": "baseline_drift_check",
                "description": "Feature distribution shifted by 2.5 standard deviations",
            },
            {
                "feature_name": "supplier_reliability_score",
                "constraint_check_type": "baseline_drift_check",
                "description": "Mean decreased from 0.82 to 0.71",
            },
        ],
        operational_impact="Lead time features drifting may cause model to underestimate delay risk",
    )
