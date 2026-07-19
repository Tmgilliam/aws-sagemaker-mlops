# Centralized variables for ERP delay risk MLOps infrastructure

variable "project_name" {
  description = "Project name used for resource naming"
  type        = string
  default     = "erp-delay-risk"
}

variable "environment" {
  description = "Environment name (dev, staging, prod)"
  type        = string
  default     = "dev"

  validation {
    condition     = contains(["dev", "staging", "prod"], var.environment)
    error_message = "Environment must be dev, staging, or prod."
  }
}

variable "aws_region" {
  description = "AWS region for resources"
  type        = string
  default     = "us-east-1"
}

variable "account_id" {
  description = "AWS account ID"
  type        = string
}

variable "vpc_cidr" {
  description = "CIDR block for VPC"
  type        = string
  default     = "10.0.0.0/16"
}

variable "availability_zones" {
  description = "List of availability zones"
  type        = list(string)
  default     = ["us-east-1a", "us-east-1b", "us-east-1c"]
}

variable "private_subnet_cidrs" {
  description = "CIDR blocks for private subnets"
  type        = list(string)
  default     = ["10.0.1.0/24", "10.0.2.0/24", "10.0.3.0/24"]
}

variable "public_subnet_cidrs" {
  description = "CIDR blocks for public subnets"
  type        = list(string)
  default     = ["10.0.101.0/24", "10.0.102.0/24", "10.0.103.0/24"]
}

variable "enable_nat_gateway" {
  description = "Enable NAT gateway for private subnets"
  type        = bool
  default     = true
}

variable "single_nat_gateway" {
  description = "Use single NAT gateway (cost optimization for non-prod)"
  type        = bool
  default     = true
}

variable "enable_kms_encryption" {
  description = "Enable KMS encryption for S3 and SageMaker"
  type        = bool
  default     = true
}

variable "kms_deletion_window_in_days" {
  description = "KMS key deletion window"
  type        = number
  default     = 30
}

variable "enable_cloudwatch_alarms" {
  description = "Enable CloudWatch alarms for monitoring"
  type        = bool
  default     = true
}

variable "alarm_email" {
  description = "Email for CloudWatch alarm notifications"
  type        = string
  default     = ""
}

variable "enable_eventbridge_rules" {
  description = "Enable EventBridge rules for pipeline automation"
  type        = bool
  default     = true
}

variable "f1_threshold" {
  description = "F1 score threshold for model quality gate"
  type        = number
  default     = 0.75
}

variable "processing_instance_type" {
  description = "Instance type for SageMaker Processing jobs"
  type        = string
  default     = "ml.m5.large"
}

variable "training_instance_type" {
  description = "Instance type for SageMaker Training jobs"
  type        = string
  default     = "ml.m5.large"
}

variable "inference_instance_type" {
  description = "Instance type for SageMaker Endpoints"
  type        = string
  default     = "ml.m5.large"
}

variable "endpoint_auto_scaling_min" {
  description = "Minimum instance count for endpoint auto-scaling"
  type        = number
  default     = 1
}

variable "endpoint_auto_scaling_max" {
  description = "Maximum instance count for endpoint auto-scaling"
  type        = number
  default     = 4
}

variable "monitoring_schedule" {
  description = "Cron expression for Model Monitor schedule"
  type        = string
  default     = "cron(0 * * * ? *)" # Hourly
}

variable "batch_transform_schedule" {
  description = "Cron expression for batch transform schedule"
  type        = string
  default     = "cron(0 2 * * ? *)" # Daily at 2 AM UTC
}

variable "tags" {
  description = "Common tags for all resources"
  type        = map(string)
  default = {
    Project     = "erp-delay-risk"
    ManagedBy   = "terraform"
    Repository  = "aws-sagemaker-mlops"
  }
}

# Computed locals
locals {
  name_prefix = "${var.project_name}-${var.environment}"
  
  common_tags = merge(var.tags, {
    Environment = var.environment
  })
  
  bucket_names = {
    raw_data        = "${var.account_id}-${local.name_prefix}-raw-data"
    processed_data  = "${var.account_id}-${local.name_prefix}-processed-data"
    model_artifacts = "${var.account_id}-${local.name_prefix}-model-artifacts"
    monitoring_data = "${var.account_id}-${local.name_prefix}-monitoring-data"
  }
}
