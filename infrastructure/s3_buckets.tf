# S3 buckets for ERP delay risk MLOps — separation of concerns
# Variables are defined in variables.tf

resource "aws_s3_bucket" "raw_data" {
  bucket = local.bucket_names.raw_data
}

resource "aws_s3_bucket" "processed_data" {
  bucket = local.bucket_names.processed_data
}

resource "aws_s3_bucket" "model_artifacts" {
  bucket = local.bucket_names.model_artifacts
}

resource "aws_s3_bucket" "monitoring_data" {
  bucket = local.bucket_names.monitoring_data
}

resource "aws_s3_bucket_lifecycle_configuration" "raw_data_lifecycle" {
  bucket = aws_s3_bucket.raw_data.id

  rule {
    id     = "archive-training-data"
    status = "Enabled"

    transition {
      days          = 90
      storage_class = "GLACIER"
    }
  }
}

resource "aws_s3_bucket_lifecycle_configuration" "processed_data_lifecycle" {
  bucket = aws_s3_bucket.processed_data.id

  rule {
    id     = "archive-processed-data"
    status = "Enabled"

    transition {
      days          = 90
      storage_class = "GLACIER"
    }
  }
}

resource "aws_s3_bucket_lifecycle_configuration" "monitoring_data_lifecycle" {
  bucket = aws_s3_bucket.monitoring_data.id

  rule {
    id     = "archive-monitoring-reports"
    status = "Enabled"

    transition {
      days          = 365
      storage_class = "GLACIER"
    }
  }
}

output "raw_data_bucket" {
  value = aws_s3_bucket.raw_data.bucket
}

output "processed_data_bucket" {
  value = aws_s3_bucket.processed_data.bucket
}

output "model_artifacts_bucket" {
  value = aws_s3_bucket.model_artifacts.bucket
}

output "monitoring_data_bucket" {
  value = aws_s3_bucket.monitoring_data.bucket
}
