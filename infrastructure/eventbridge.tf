# EventBridge rules for MLOps automation
# Triggers pipeline on S3 uploads, schedules batch transforms, handles Model Monitor events

# Event bus for ML events
resource "aws_cloudwatch_event_bus" "mlops" {
  count = var.enable_eventbridge_rules ? 1 : 0
  name  = "${local.name_prefix}-mlops-events"

  tags = {
    Name = "${local.name_prefix}-mlops-events"
  }
}

# Rule: Trigger pipeline on new training data upload
resource "aws_cloudwatch_event_rule" "new_training_data" {
  count       = var.enable_eventbridge_rules ? 1 : 0
  name        = "${local.name_prefix}-new-training-data"
  description = "Trigger ML pipeline when new training data is uploaded"

  event_pattern = jsonencode({
    source      = ["aws.s3"]
    detail-type = ["Object Created"]
    detail = {
      bucket = {
        name = [local.bucket_names.raw_data]
      }
      object = {
        key = [{
          prefix = "raw-data/"
        }]
      }
    }
  })

  tags = {
    Name = "${local.name_prefix}-new-training-data-rule"
  }
}

# Rule: Scheduled batch transform (nightly scoring)
resource "aws_cloudwatch_event_rule" "batch_transform_schedule" {
  count               = var.enable_eventbridge_rules ? 1 : 0
  name                = "${local.name_prefix}-batch-transform-schedule"
  description         = "Nightly batch scoring of open ERP orders"
  schedule_expression = var.batch_transform_schedule

  tags = {
    Name = "${local.name_prefix}-batch-transform-schedule"
  }
}

# Rule: Model Monitor completion events
resource "aws_cloudwatch_event_rule" "model_monitor_complete" {
  count       = var.enable_eventbridge_rules ? 1 : 0
  name        = "${local.name_prefix}-model-monitor-complete"
  description = "Handle Model Monitor execution completion"

  event_pattern = jsonencode({
    source      = ["aws.sagemaker"]
    detail-type = ["SageMaker Model Monitor Execution State Change"]
    detail = {
      MonitoringScheduleName = [{
        prefix = local.name_prefix
      }]
      MonitoringExecutionStatus = ["Completed", "CompletedWithViolations", "Failed"]
    }
  })

  tags = {
    Name = "${local.name_prefix}-model-monitor-complete-rule"
  }
}

# Rule: Pipeline execution state changes
resource "aws_cloudwatch_event_rule" "pipeline_state_change" {
  count       = var.enable_eventbridge_rules ? 1 : 0
  name        = "${local.name_prefix}-pipeline-state-change"
  description = "Handle pipeline execution state changes"

  event_pattern = jsonencode({
    source      = ["aws.sagemaker"]
    detail-type = ["SageMaker Pipeline Execution State Change"]
    detail = {
      pipelineName                   = ["${local.name_prefix}-pipeline"]
      currentPipelineExecutionStatus = ["Succeeded", "Failed", "Stopped"]
    }
  })

  tags = {
    Name = "${local.name_prefix}-pipeline-state-change-rule"
  }
}

# Rule: Model approval status change
resource "aws_cloudwatch_event_rule" "model_approval" {
  count       = var.enable_eventbridge_rules ? 1 : 0
  name        = "${local.name_prefix}-model-approval"
  description = "Handle model package approval status changes"

  event_pattern = jsonencode({
    source      = ["aws.sagemaker"]
    detail-type = ["SageMaker Model Package State Change"]
    detail = {
      ModelPackageGroupName = ["${local.name_prefix}-models"]
      ModelApprovalStatus   = ["Approved", "Rejected"]
    }
  })

  tags = {
    Name = "${local.name_prefix}-model-approval-rule"
  }
}

# Lambda function for event handling
resource "aws_lambda_function" "event_handler" {
  count         = var.enable_eventbridge_rules ? 1 : 0
  function_name = "${local.name_prefix}-event-handler"
  role          = aws_iam_role.lambda_event_handler[0].arn
  handler       = "index.handler"
  runtime       = "python3.11"
  timeout       = 60
  memory_size   = 256

  filename         = data.archive_file.lambda_placeholder[0].output_path
  source_code_hash = data.archive_file.lambda_placeholder[0].output_base64sha256

  environment {
    variables = {
      PROJECT_NAME  = var.project_name
      ENVIRONMENT   = var.environment
      SNS_TOPIC_ARN = var.enable_cloudwatch_alarms ? aws_sns_topic.alerts[0].arn : ""
      PIPELINE_NAME = "${local.name_prefix}-pipeline"
      ENDPOINT_NAME = "${local.name_prefix}-endpoint"
    }
  }

  tags = {
    Name = "${local.name_prefix}-event-handler"
  }
}

# Lambda placeholder code
data "archive_file" "lambda_placeholder" {
  count       = var.enable_eventbridge_rules ? 1 : 0
  type        = "zip"
  output_path = "${path.module}/lambda_placeholder.zip"

  source {
    content  = <<-EOF
      import json
      import os
      import boto3

      def handler(event, context):
          """Handle MLOps events from EventBridge."""
          print(f"Received event: {json.dumps(event)}")
          
          detail_type = event.get('detail-type', '')
          detail = event.get('detail', {})
          
          if 'Model Monitor' in detail_type:
              handle_model_monitor_event(detail)
          elif 'Pipeline' in detail_type:
              handle_pipeline_event(detail)
          elif 'Model Package' in detail_type:
              handle_model_approval_event(detail)
          
          return {'statusCode': 200}

      def handle_model_monitor_event(detail):
          status = detail.get('MonitoringExecutionStatus')
          if status == 'CompletedWithViolations':
              send_alert(f"Model Monitor detected violations: {detail}")

      def handle_pipeline_event(detail):
          status = detail.get('currentPipelineExecutionStatus')
          if status == 'Failed':
              send_alert(f"Pipeline execution failed: {detail}")

      def handle_model_approval_event(detail):
          status = detail.get('ModelApprovalStatus')
          if status == 'Approved':
              print(f"Model approved, triggering deployment...")
              # Add deployment logic here

      def send_alert(message):
          sns_arn = os.environ.get('SNS_TOPIC_ARN')
          if sns_arn:
              sns = boto3.client('sns')
              sns.publish(TopicArn=sns_arn, Message=message)
    EOF
    filename = "index.py"
  }
}

# IAM role for Lambda
resource "aws_iam_role" "lambda_event_handler" {
  count = var.enable_eventbridge_rules ? 1 : 0
  name  = "${local.name_prefix}-lambda-event-handler"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect = "Allow"
      Principal = {
        Service = "lambda.amazonaws.com"
      }
      Action = "sts:AssumeRole"
    }]
  })

  tags = {
    Name = "${local.name_prefix}-lambda-event-handler-role"
  }
}

resource "aws_iam_role_policy" "lambda_event_handler" {
  count = var.enable_eventbridge_rules ? 1 : 0
  name  = "${local.name_prefix}-lambda-event-handler-policy"
  role  = aws_iam_role.lambda_event_handler[0].id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect = "Allow"
        Action = [
          "logs:CreateLogGroup",
          "logs:CreateLogStream",
          "logs:PutLogEvents"
        ]
        Resource = "arn:aws:logs:*:*:*"
      },
      {
        Effect = "Allow"
        Action = [
          "sns:Publish"
        ]
        Resource = var.enable_cloudwatch_alarms ? aws_sns_topic.alerts[0].arn : "*"
      },
      {
        Effect = "Allow"
        Action = [
          "sagemaker:DescribePipeline",
          "sagemaker:DescribePipelineExecution",
          "sagemaker:StartPipelineExecution",
          "sagemaker:DescribeEndpoint",
          "sagemaker:UpdateEndpoint"
        ]
        Resource = "*"
      }
    ]
  })
}

# Lambda permission for EventBridge
resource "aws_lambda_permission" "eventbridge" {
  count         = var.enable_eventbridge_rules ? 1 : 0
  statement_id  = "AllowEventBridgeInvoke"
  action        = "lambda:InvokeFunction"
  function_name = aws_lambda_function.event_handler[0].function_name
  principal     = "events.amazonaws.com"
}

# Event targets
resource "aws_cloudwatch_event_target" "model_monitor_target" {
  count     = var.enable_eventbridge_rules ? 1 : 0
  rule      = aws_cloudwatch_event_rule.model_monitor_complete[0].name
  target_id = "lambda-event-handler"
  arn       = aws_lambda_function.event_handler[0].arn
}

resource "aws_cloudwatch_event_target" "pipeline_target" {
  count     = var.enable_eventbridge_rules ? 1 : 0
  rule      = aws_cloudwatch_event_rule.pipeline_state_change[0].name
  target_id = "lambda-event-handler"
  arn       = aws_lambda_function.event_handler[0].arn
}

resource "aws_cloudwatch_event_target" "model_approval_target" {
  count     = var.enable_eventbridge_rules ? 1 : 0
  rule      = aws_cloudwatch_event_rule.model_approval[0].name
  target_id = "lambda-event-handler"
  arn       = aws_lambda_function.event_handler[0].arn
}

# Outputs
output "event_bus_name" {
  description = "EventBridge event bus name"
  value       = var.enable_eventbridge_rules ? aws_cloudwatch_event_bus.mlops[0].name : null
}

output "lambda_event_handler_arn" {
  description = "Lambda event handler ARN"
  value       = var.enable_eventbridge_rules ? aws_lambda_function.event_handler[0].arn : null
}
