# AWS CodePipeline for SageMaker MLOps CI/CD
# Alternative to GitHub Actions for AWS-native organizations

variable "github_repo" {
  description = "GitHub repository (owner/repo)"
  type        = string
  default     = "Tmgilliam/aws-sagemaker-mlops"
}

variable "github_branch" {
  description = "GitHub branch to track"
  type        = string
  default     = "main"
}

variable "codestar_connection_arn" {
  description = "CodeStar connection ARN for GitHub"
  type        = string
  default     = ""
}

# S3 bucket for CodePipeline artifacts
resource "aws_s3_bucket" "codepipeline_artifacts" {
  bucket = "${var.account_id}-${local.name_prefix}-codepipeline"

  tags = {
    Name = "${local.name_prefix}-codepipeline-artifacts"
  }
}

resource "aws_s3_bucket_versioning" "codepipeline_artifacts" {
  bucket = aws_s3_bucket.codepipeline_artifacts.id
  versioning_configuration {
    status = "Enabled"
  }
}

# IAM role for CodePipeline
resource "aws_iam_role" "codepipeline" {
  name = "${local.name_prefix}-codepipeline"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect = "Allow"
      Principal = {
        Service = "codepipeline.amazonaws.com"
      }
      Action = "sts:AssumeRole"
    }]
  })

  tags = {
    Name = "${local.name_prefix}-codepipeline-role"
  }
}

resource "aws_iam_role_policy" "codepipeline" {
  name = "${local.name_prefix}-codepipeline-policy"
  role = aws_iam_role.codepipeline.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect = "Allow"
        Action = [
          "s3:GetObject",
          "s3:GetObjectVersion",
          "s3:GetBucketVersioning",
          "s3:PutObject",
          "s3:PutObjectAcl"
        ]
        Resource = [
          aws_s3_bucket.codepipeline_artifacts.arn,
          "${aws_s3_bucket.codepipeline_artifacts.arn}/*"
        ]
      },
      {
        Effect = "Allow"
        Action = [
          "codebuild:BatchGetBuilds",
          "codebuild:StartBuild"
        ]
        Resource = "*"
      },
      {
        Effect = "Allow"
        Action = [
          "codestar-connections:UseConnection"
        ]
        Resource = var.codestar_connection_arn != "" ? var.codestar_connection_arn : "*"
      },
      {
        Effect = "Allow"
        Action = [
          "sagemaker:*"
        ]
        Resource = "*"
      }
    ]
  })
}

# IAM role for CodeBuild
resource "aws_iam_role" "codebuild" {
  name = "${local.name_prefix}-codebuild"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect = "Allow"
      Principal = {
        Service = "codebuild.amazonaws.com"
      }
      Action = "sts:AssumeRole"
    }]
  })

  tags = {
    Name = "${local.name_prefix}-codebuild-role"
  }
}

resource "aws_iam_role_policy" "codebuild" {
  name = "${local.name_prefix}-codebuild-policy"
  role = aws_iam_role.codebuild.id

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
        Resource = "*"
      },
      {
        Effect = "Allow"
        Action = [
          "s3:GetObject",
          "s3:GetObjectVersion",
          "s3:PutObject"
        ]
        Resource = [
          "${aws_s3_bucket.codepipeline_artifacts.arn}/*",
          "arn:aws:s3:::${local.bucket_names.raw_data}/*",
          "arn:aws:s3:::${local.bucket_names.processed_data}/*",
          "arn:aws:s3:::${local.bucket_names.model_artifacts}/*"
        ]
      },
      {
        Effect = "Allow"
        Action = [
          "ssm:GetParameter",
          "ssm:GetParameters"
        ]
        Resource = "arn:aws:ssm:${var.aws_region}:${var.account_id}:parameter/erp-delay-risk/*"
      },
      {
        Effect = "Allow"
        Action = [
          "sagemaker:*"
        ]
        Resource = "*"
      },
      {
        Effect = "Allow"
        Action = [
          "iam:PassRole"
        ]
        Resource = aws_iam_role.sagemaker_execution.arn
      }
    ]
  })
}

# CodeBuild project for CI
resource "aws_codebuild_project" "ci" {
  name          = "${local.name_prefix}-ci"
  description   = "CI build for ERP delay risk MLOps"
  build_timeout = 30
  service_role  = aws_iam_role.codebuild.arn

  artifacts {
    type = "CODEPIPELINE"
  }

  environment {
    compute_type                = "BUILD_GENERAL1_MEDIUM"
    image                       = "aws/codebuild/amazonlinux2-x86_64-standard:5.0"
    type                        = "LINUX_CONTAINER"
    image_pull_credentials_type = "CODEBUILD"

    environment_variable {
      name  = "AWS_REGION"
      value = var.aws_region
    }
  }

  source {
    type      = "CODEPIPELINE"
    buildspec = "cicd/buildspec.yml"
  }

  tags = {
    Name = "${local.name_prefix}-ci-build"
  }
}

# CodeBuild project for training
resource "aws_codebuild_project" "train" {
  name          = "${local.name_prefix}-train"
  description   = "Training pipeline execution"
  build_timeout = 120
  service_role  = aws_iam_role.codebuild.arn

  artifacts {
    type = "CODEPIPELINE"
  }

  environment {
    compute_type                = "BUILD_GENERAL1_MEDIUM"
    image                       = "aws/codebuild/amazonlinux2-x86_64-standard:5.0"
    type                        = "LINUX_CONTAINER"
    image_pull_credentials_type = "CODEBUILD"

    environment_variable {
      name  = "AWS_REGION"
      value = var.aws_region
    }

    environment_variable {
      name  = "SAGEMAKER_ROLE_ARN"
      value = aws_iam_role.sagemaker_execution.arn
    }

    environment_variable {
      name  = "S3_BUCKET"
      value = local.bucket_names.model_artifacts
    }
  }

  source {
    type      = "CODEPIPELINE"
    buildspec = <<-EOF
      version: 0.2
      phases:
        install:
          runtime-versions:
            python: 3.10
          commands:
            - pip install -r requirements.txt
        build:
          commands:
            - python pipeline/pipeline_definition.py --role $SAGEMAKER_ROLE_ARN --bucket $S3_BUCKET --region $AWS_REGION
            - |
              python -c "
              import boto3
              sm = boto3.client('sagemaker')
              response = sm.start_pipeline_execution(
                  PipelineName='${local.name_prefix}-pipeline',
                  PipelineExecutionDisplayName='codepipeline-build'
              )
              print(f'Started: {response[\"PipelineExecutionArn\"]}')"
    EOF
  }

  tags = {
    Name = "${local.name_prefix}-train-build"
  }
}

# CodePipeline
resource "aws_codepipeline" "mlops" {
  count    = var.codestar_connection_arn != "" ? 1 : 0
  name     = "${local.name_prefix}-pipeline"
  role_arn = aws_iam_role.codepipeline.arn

  artifact_store {
    location = aws_s3_bucket.codepipeline_artifacts.bucket
    type     = "S3"
  }

  stage {
    name = "Source"

    action {
      name             = "Source"
      category         = "Source"
      owner            = "AWS"
      provider         = "CodeStarSourceConnection"
      version          = "1"
      output_artifacts = ["source_output"]

      configuration = {
        ConnectionArn    = var.codestar_connection_arn
        FullRepositoryId = var.github_repo
        BranchName       = var.github_branch
      }
    }
  }

  stage {
    name = "Build"

    action {
      name             = "Build"
      category         = "Build"
      owner            = "AWS"
      provider         = "CodeBuild"
      input_artifacts  = ["source_output"]
      output_artifacts = ["build_output"]
      version          = "1"

      configuration = {
        ProjectName = aws_codebuild_project.ci.name
      }
    }
  }

  stage {
    name = "Train"

    action {
      name             = "ApproveTraining"
      category         = "Approval"
      owner            = "AWS"
      provider         = "Manual"
      version          = "1"
      run_order        = 1

      configuration = {
        CustomData = "Approve to start SageMaker training pipeline"
      }
    }

    action {
      name            = "Train"
      category        = "Build"
      owner           = "AWS"
      provider        = "CodeBuild"
      input_artifacts = ["build_output"]
      version         = "1"
      run_order       = 2

      configuration = {
        ProjectName = aws_codebuild_project.train.name
      }
    }
  }

  tags = {
    Name = "${local.name_prefix}-codepipeline"
  }
}

# SSM Parameters for CodeBuild
resource "aws_ssm_parameter" "sagemaker_role_arn" {
  name  = "/erp-delay-risk/sagemaker-role-arn"
  type  = "String"
  value = aws_iam_role.sagemaker_execution.arn

  tags = {
    Name = "${local.name_prefix}-sagemaker-role-param"
  }
}

resource "aws_ssm_parameter" "s3_bucket" {
  name  = "/erp-delay-risk/s3-bucket"
  type  = "String"
  value = local.bucket_names.model_artifacts

  tags = {
    Name = "${local.name_prefix}-s3-bucket-param"
  }
}

# Outputs
output "codepipeline_name" {
  description = "CodePipeline name"
  value       = var.codestar_connection_arn != "" ? aws_codepipeline.mlops[0].name : null
}

output "codebuild_ci_project" {
  description = "CodeBuild CI project name"
  value       = aws_codebuild_project.ci.name
}

output "codebuild_train_project" {
  description = "CodeBuild training project name"
  value       = aws_codebuild_project.train.name
}
