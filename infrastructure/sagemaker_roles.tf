# IAM roles for SageMaker MLOps — ERP delay risk pipeline
# Variables are defined in variables.tf

resource "aws_iam_role" "sagemaker_execution" {
  name = "${local.name_prefix}-sagemaker-execution"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect = "Allow"
      Principal = {
        Service = "sagemaker.amazonaws.com"
      }
      Action = "sts:AssumeRole"
    }]
  })
}

resource "aws_iam_role_policy_attachment" "sagemaker_full" {
  role       = aws_iam_role.sagemaker_execution.name
  policy_arn = "arn:aws:iam::aws:policy/AmazonSageMakerFullAccess"
}

resource "aws_iam_role_policy" "s3_bucket_access" {
  name = "${local.name_prefix}-s3-access"
  role = aws_iam_role.sagemaker_execution.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect = "Allow"
        Action = [
          "s3:GetObject",
          "s3:PutObject",
          "s3:ListBucket",
          "s3:DeleteObject"
        ]
        Resource = [
          "arn:aws:s3:::${local.bucket_names.raw_data}",
          "arn:aws:s3:::${local.bucket_names.raw_data}/*",
          "arn:aws:s3:::${local.bucket_names.processed_data}",
          "arn:aws:s3:::${local.bucket_names.processed_data}/*",
          "arn:aws:s3:::${local.bucket_names.model_artifacts}",
          "arn:aws:s3:::${local.bucket_names.model_artifacts}/*",
          "arn:aws:s3:::${local.bucket_names.monitoring_data}",
          "arn:aws:s3:::${local.bucket_names.monitoring_data}/*"
        ]
      }
    ]
  })
}

output "sagemaker_execution_role_arn" {
  value = aws_iam_role.sagemaker_execution.arn
}
