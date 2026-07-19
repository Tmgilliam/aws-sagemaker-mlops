# Consolidated outputs for ERP delay risk MLOps infrastructure

# S3 Buckets
output "s3_buckets" {
  description = "S3 bucket names for MLOps"
  value = {
    raw_data        = aws_s3_bucket.raw_data.bucket
    processed_data  = aws_s3_bucket.processed_data.bucket
    model_artifacts = aws_s3_bucket.model_artifacts.bucket
    monitoring_data = aws_s3_bucket.monitoring_data.bucket
  }
}

# IAM
output "sagemaker_role" {
  description = "SageMaker execution role"
  value = {
    arn  = aws_iam_role.sagemaker_execution.arn
    name = aws_iam_role.sagemaker_execution.name
  }
}

# Network
output "network" {
  description = "Network configuration for SageMaker"
  value = {
    vpc_id             = aws_vpc.main.id
    private_subnet_ids = aws_subnet.private[*].id
    security_group_id  = aws_security_group.sagemaker.id
  }
}

# Encryption
output "encryption" {
  description = "KMS key ARNs for encryption"
  value = var.enable_kms_encryption ? {
    ml_artifacts_key_arn = aws_kms_key.ml_artifacts[0].arn
    secrets_key_arn      = aws_kms_key.secrets[0].arn
  } : null
}

# Monitoring
output "monitoring" {
  description = "Monitoring resources"
  value = var.enable_cloudwatch_alarms ? {
    sns_topic_arn   = aws_sns_topic.alerts[0].arn
    dashboard_name  = aws_cloudwatch_dashboard.mlops[0].dashboard_name
    pipeline_logs   = aws_cloudwatch_log_group.sagemaker_pipeline.name
    endpoint_logs   = aws_cloudwatch_log_group.sagemaker_endpoint.name
  } : null
}

# Automation
output "automation" {
  description = "EventBridge automation resources"
  value = var.enable_eventbridge_rules ? {
    event_bus_name         = aws_cloudwatch_event_bus.mlops[0].name
    event_handler_lambda   = aws_lambda_function.event_handler[0].arn
  } : null
}

# Pipeline configuration
output "pipeline_config" {
  description = "Configuration for SageMaker pipeline"
  value = {
    project_name             = var.project_name
    environment              = var.environment
    pipeline_name            = "${local.name_prefix}-pipeline"
    endpoint_name            = "${local.name_prefix}-endpoint"
    model_package_group      = "${local.name_prefix}-models"
    processing_instance_type = var.processing_instance_type
    training_instance_type   = var.training_instance_type
    inference_instance_type  = var.inference_instance_type
    f1_threshold             = var.f1_threshold
  }
}

# Quick start commands
output "quick_start" {
  description = "Quick start commands for pipeline execution"
  value = <<-EOT
    # Upload training data
    aws s3 cp data/erp_features.csv s3://${aws_s3_bucket.raw_data.bucket}/raw-data/erp_features.csv

    # Upsert and run pipeline
    python pipeline/pipeline_definition.py \
      --role ${aws_iam_role.sagemaker_execution.arn} \
      --bucket ${aws_s3_bucket.model_artifacts.bucket} \
      --region ${var.aws_region}

    # Deploy endpoint
    python inference/endpoint_config.py \
      --model-data s3://${aws_s3_bucket.model_artifacts.bucket}/model-artifacts/model.tar.gz \
      --role ${aws_iam_role.sagemaker_execution.arn} \
      --endpoint-name ${local.name_prefix}-endpoint \
      --region ${var.aws_region}
  EOT
}
