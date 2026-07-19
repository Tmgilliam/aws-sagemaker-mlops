# KMS encryption keys for ERP delay risk MLOps
# Provides customer-managed keys for S3, SageMaker, and secrets

# Primary KMS key for ML artifacts
resource "aws_kms_key" "ml_artifacts" {
  count                   = var.enable_kms_encryption ? 1 : 0
  description             = "KMS key for ML model artifacts and training data"
  deletion_window_in_days = var.kms_deletion_window_in_days
  enable_key_rotation     = true
  
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid    = "Enable IAM User Permissions"
        Effect = "Allow"
        Principal = {
          AWS = "arn:aws:iam::${var.account_id}:root"
        }
        Action   = "kms:*"
        Resource = "*"
      },
      {
        Sid    = "Allow SageMaker to use the key"
        Effect = "Allow"
        Principal = {
          Service = "sagemaker.amazonaws.com"
        }
        Action = [
          "kms:Encrypt",
          "kms:Decrypt",
          "kms:ReEncrypt*",
          "kms:GenerateDataKey*",
          "kms:DescribeKey"
        ]
        Resource = "*"
        Condition = {
          StringEquals = {
            "aws:SourceAccount" = var.account_id
          }
        }
      },
      {
        Sid    = "Allow S3 to use the key"
        Effect = "Allow"
        Principal = {
          Service = "s3.amazonaws.com"
        }
        Action = [
          "kms:Encrypt",
          "kms:Decrypt",
          "kms:ReEncrypt*",
          "kms:GenerateDataKey*",
          "kms:DescribeKey"
        ]
        Resource = "*"
      },
      {
        Sid    = "Allow CloudWatch Logs to use the key"
        Effect = "Allow"
        Principal = {
          Service = "logs.${var.aws_region}.amazonaws.com"
        }
        Action = [
          "kms:Encrypt",
          "kms:Decrypt",
          "kms:ReEncrypt*",
          "kms:GenerateDataKey*",
          "kms:DescribeKey"
        ]
        Resource = "*"
        Condition = {
          ArnLike = {
            "kms:EncryptionContext:aws:logs:arn" = "arn:aws:logs:${var.aws_region}:${var.account_id}:log-group:*"
          }
        }
      }
    ]
  })

  tags = {
    Name = "${local.name_prefix}-ml-artifacts-key"
  }
}

resource "aws_kms_alias" "ml_artifacts" {
  count         = var.enable_kms_encryption ? 1 : 0
  name          = "alias/${local.name_prefix}-ml-artifacts"
  target_key_id = aws_kms_key.ml_artifacts[0].key_id
}

# Separate key for secrets (API keys, credentials)
resource "aws_kms_key" "secrets" {
  count                   = var.enable_kms_encryption ? 1 : 0
  description             = "KMS key for secrets and credentials"
  deletion_window_in_days = var.kms_deletion_window_in_days
  enable_key_rotation     = true
  
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid    = "Enable IAM User Permissions"
        Effect = "Allow"
        Principal = {
          AWS = "arn:aws:iam::${var.account_id}:root"
        }
        Action   = "kms:*"
        Resource = "*"
      },
      {
        Sid    = "Allow Secrets Manager to use the key"
        Effect = "Allow"
        Principal = {
          Service = "secretsmanager.amazonaws.com"
        }
        Action = [
          "kms:Encrypt",
          "kms:Decrypt",
          "kms:ReEncrypt*",
          "kms:GenerateDataKey*",
          "kms:DescribeKey"
        ]
        Resource = "*"
      },
      {
        Sid    = "Allow SageMaker to decrypt secrets"
        Effect = "Allow"
        Principal = {
          Service = "sagemaker.amazonaws.com"
        }
        Action = [
          "kms:Decrypt",
          "kms:DescribeKey"
        ]
        Resource = "*"
        Condition = {
          StringEquals = {
            "aws:SourceAccount" = var.account_id
          }
        }
      }
    ]
  })

  tags = {
    Name = "${local.name_prefix}-secrets-key"
  }
}

resource "aws_kms_alias" "secrets" {
  count         = var.enable_kms_encryption ? 1 : 0
  name          = "alias/${local.name_prefix}-secrets"
  target_key_id = aws_kms_key.secrets[0].key_id
}

# Outputs
output "ml_artifacts_kms_key_arn" {
  description = "KMS key ARN for ML artifacts"
  value       = var.enable_kms_encryption ? aws_kms_key.ml_artifacts[0].arn : null
}

output "ml_artifacts_kms_key_id" {
  description = "KMS key ID for ML artifacts"
  value       = var.enable_kms_encryption ? aws_kms_key.ml_artifacts[0].key_id : null
}

output "secrets_kms_key_arn" {
  description = "KMS key ARN for secrets"
  value       = var.enable_kms_encryption ? aws_kms_key.secrets[0].arn : null
}
