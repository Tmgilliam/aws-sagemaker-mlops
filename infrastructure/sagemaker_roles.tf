# IAM roles for SageMaker MLOps — ERP delay risk pipeline

variable "project_name" {
  type    = string
  default = "erp-delay-risk"
}

resource "aws_iam_role" "sagemaker_execution" {
  name = "${var.project_name}-sagemaker-execution"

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
  name = "${var.project_name}-s3-access"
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
          "arn:aws:s3:::${var.project_name}-raw-data",
          "arn:aws:s3:::${var.project_name}-raw-data/*",
          "arn:aws:s3:::${var.project_name}-processed-data",
          "arn:aws:s3:::${var.project_name}-processed-data/*",
          "arn:aws:s3:::${var.project_name}-model-artifacts",
          "arn:aws:s3:::${var.project_name}-model-artifacts/*",
          "arn:aws:s3:::${var.project_name}-monitoring-data",
          "arn:aws:s3:::${var.project_name}-monitoring-data/*"
        ]
      }
    ]
  })
}

output "sagemaker_execution_role_arn" {
  value = aws_iam_role.sagemaker_execution.arn
}
