# CloudWatch alarms and dashboards for ERP delay risk MLOps
# Monitors endpoint latency, errors, pipeline failures, and Model Monitor violations

# SNS topic for alarm notifications
resource "aws_sns_topic" "alerts" {
  count = var.enable_cloudwatch_alarms ? 1 : 0
  name  = "${local.name_prefix}-alerts"
  
  kms_master_key_id = var.enable_kms_encryption ? aws_kms_key.ml_artifacts[0].id : null

  tags = {
    Name = "${local.name_prefix}-alerts"
  }
}

resource "aws_sns_topic_subscription" "email" {
  count     = var.enable_cloudwatch_alarms && var.alarm_email != "" ? 1 : 0
  topic_arn = aws_sns_topic.alerts[0].arn
  protocol  = "email"
  endpoint  = var.alarm_email
}

# Log group for SageMaker pipeline
resource "aws_cloudwatch_log_group" "sagemaker_pipeline" {
  name              = "/aws/sagemaker/pipelines/${local.name_prefix}"
  retention_in_days = 30
  kms_key_id        = var.enable_kms_encryption ? aws_kms_key.ml_artifacts[0].arn : null

  tags = {
    Name = "${local.name_prefix}-pipeline-logs"
  }
}

# Log group for SageMaker endpoint
resource "aws_cloudwatch_log_group" "sagemaker_endpoint" {
  name              = "/aws/sagemaker/Endpoints/${local.name_prefix}-endpoint"
  retention_in_days = 30
  kms_key_id        = var.enable_kms_encryption ? aws_kms_key.ml_artifacts[0].arn : null

  tags = {
    Name = "${local.name_prefix}-endpoint-logs"
  }
}

# Alarm: Endpoint latency P99 > 500ms
resource "aws_cloudwatch_metric_alarm" "endpoint_latency" {
  count               = var.enable_cloudwatch_alarms ? 1 : 0
  alarm_name          = "${local.name_prefix}-endpoint-latency-high"
  comparison_operator = "GreaterThanThreshold"
  evaluation_periods  = 2
  metric_name         = "ModelLatency"
  namespace           = "AWS/SageMaker"
  period              = 300
  extended_statistic  = "p99"
  threshold           = 500000 # 500ms in microseconds
  alarm_description   = "Endpoint latency P99 exceeded 500ms"
  alarm_actions       = [aws_sns_topic.alerts[0].arn]
  ok_actions          = [aws_sns_topic.alerts[0].arn]

  dimensions = {
    EndpointName = "${local.name_prefix}-endpoint"
    VariantName  = "AllTraffic"
  }

  tags = {
    Name = "${local.name_prefix}-endpoint-latency-alarm"
  }
}

# Alarm: Endpoint 5xx error rate > 1%
resource "aws_cloudwatch_metric_alarm" "endpoint_errors" {
  count               = var.enable_cloudwatch_alarms ? 1 : 0
  alarm_name          = "${local.name_prefix}-endpoint-errors-high"
  comparison_operator = "GreaterThanThreshold"
  evaluation_periods  = 2
  threshold           = 1

  metric_query {
    id          = "error_rate"
    expression  = "(errors / invocations) * 100"
    label       = "Error Rate"
    return_data = true
  }

  metric_query {
    id = "errors"
    metric {
      metric_name = "Invocation5XXErrors"
      namespace   = "AWS/SageMaker"
      period      = 300
      stat        = "Sum"
      dimensions = {
        EndpointName = "${local.name_prefix}-endpoint"
        VariantName  = "AllTraffic"
      }
    }
  }

  metric_query {
    id = "invocations"
    metric {
      metric_name = "Invocations"
      namespace   = "AWS/SageMaker"
      period      = 300
      stat        = "Sum"
      dimensions = {
        EndpointName = "${local.name_prefix}-endpoint"
        VariantName  = "AllTraffic"
      }
    }
  }

  alarm_description = "Endpoint 5xx error rate exceeded 1%"
  alarm_actions     = [aws_sns_topic.alerts[0].arn]
  ok_actions        = [aws_sns_topic.alerts[0].arn]

  tags = {
    Name = "${local.name_prefix}-endpoint-errors-alarm"
  }
}

# Alarm: Endpoint invocations dropped to zero
resource "aws_cloudwatch_metric_alarm" "endpoint_no_invocations" {
  count               = var.enable_cloudwatch_alarms ? 1 : 0
  alarm_name          = "${local.name_prefix}-endpoint-no-invocations"
  comparison_operator = "LessThanOrEqualToThreshold"
  evaluation_periods  = 4
  metric_name         = "Invocations"
  namespace           = "AWS/SageMaker"
  period              = 900 # 15 minutes
  statistic           = "Sum"
  threshold           = 0
  alarm_description   = "No endpoint invocations in 1 hour - possible service issue"
  alarm_actions       = [aws_sns_topic.alerts[0].arn]
  treat_missing_data  = "notBreaching"

  dimensions = {
    EndpointName = "${local.name_prefix}-endpoint"
    VariantName  = "AllTraffic"
  }

  tags = {
    Name = "${local.name_prefix}-no-invocations-alarm"
  }
}

# Alarm: Model Monitor constraint violations
resource "aws_cloudwatch_metric_alarm" "model_monitor_violations" {
  count               = var.enable_cloudwatch_alarms ? 1 : 0
  alarm_name          = "${local.name_prefix}-model-monitor-violations"
  comparison_operator = "GreaterThanThreshold"
  evaluation_periods  = 1
  metric_name         = "Violations"
  namespace           = "aws/sagemaker/Endpoints/data-metrics"
  period              = 3600 # 1 hour
  statistic           = "Sum"
  threshold           = 0
  alarm_description   = "Model Monitor detected data quality violations"
  alarm_actions       = [aws_sns_topic.alerts[0].arn]
  treat_missing_data  = "notBreaching"

  dimensions = {
    EndpointName     = "${local.name_prefix}-endpoint"
    MonitoringType   = "DataQuality"
  }

  tags = {
    Name = "${local.name_prefix}-model-monitor-alarm"
  }
}

# CloudWatch Dashboard
resource "aws_cloudwatch_dashboard" "mlops" {
  count          = var.enable_cloudwatch_alarms ? 1 : 0
  dashboard_name = "${local.name_prefix}-mlops"

  dashboard_body = jsonencode({
    widgets = [
      {
        type   = "metric"
        x      = 0
        y      = 0
        width  = 12
        height = 6
        properties = {
          title  = "Endpoint Invocations"
          region = var.aws_region
          metrics = [
            ["AWS/SageMaker", "Invocations", "EndpointName", "${local.name_prefix}-endpoint", "VariantName", "AllTraffic"]
          ]
          stat   = "Sum"
          period = 300
        }
      },
      {
        type   = "metric"
        x      = 12
        y      = 0
        width  = 12
        height = 6
        properties = {
          title  = "Endpoint Latency (P99)"
          region = var.aws_region
          metrics = [
            ["AWS/SageMaker", "ModelLatency", "EndpointName", "${local.name_prefix}-endpoint", "VariantName", "AllTraffic"]
          ]
          stat   = "p99"
          period = 300
        }
      },
      {
        type   = "metric"
        x      = 0
        y      = 6
        width  = 12
        height = 6
        properties = {
          title  = "Endpoint Errors"
          region = var.aws_region
          metrics = [
            ["AWS/SageMaker", "Invocation4XXErrors", "EndpointName", "${local.name_prefix}-endpoint", "VariantName", "AllTraffic"],
            [".", "Invocation5XXErrors", ".", ".", ".", "."]
          ]
          stat   = "Sum"
          period = 300
        }
      },
      {
        type   = "metric"
        x      = 12
        y      = 6
        width  = 12
        height = 6
        properties = {
          title  = "CPU/Memory Utilization"
          region = var.aws_region
          metrics = [
            ["AWS/SageMaker", "CPUUtilization", "EndpointName", "${local.name_prefix}-endpoint", "VariantName", "AllTraffic"],
            [".", "MemoryUtilization", ".", ".", ".", "."]
          ]
          stat   = "Average"
          period = 300
        }
      },
      {
        type   = "text"
        x      = 0
        y      = 12
        width  = 24
        height = 2
        properties = {
          markdown = "## Model Monitor Status\nMonitor data quality and model quality metrics below."
        }
      },
      {
        type   = "alarm"
        x      = 0
        y      = 14
        width  = 24
        height = 4
        properties = {
          title  = "Alarm Status"
          alarms = [
            "arn:aws:cloudwatch:${var.aws_region}:${var.account_id}:alarm:${local.name_prefix}-endpoint-latency-high",
            "arn:aws:cloudwatch:${var.aws_region}:${var.account_id}:alarm:${local.name_prefix}-endpoint-errors-high",
            "arn:aws:cloudwatch:${var.aws_region}:${var.account_id}:alarm:${local.name_prefix}-model-monitor-violations"
          ]
        }
      }
    ]
  })
}

# Outputs
output "sns_topic_arn" {
  description = "SNS topic ARN for alerts"
  value       = var.enable_cloudwatch_alarms ? aws_sns_topic.alerts[0].arn : null
}

output "cloudwatch_dashboard_name" {
  description = "CloudWatch dashboard name"
  value       = var.enable_cloudwatch_alarms ? aws_cloudwatch_dashboard.mlops[0].dashboard_name : null
}

output "pipeline_log_group" {
  description = "CloudWatch log group for pipeline"
  value       = aws_cloudwatch_log_group.sagemaker_pipeline.name
}

output "endpoint_log_group" {
  description = "CloudWatch log group for endpoint"
  value       = aws_cloudwatch_log_group.sagemaker_endpoint.name
}
