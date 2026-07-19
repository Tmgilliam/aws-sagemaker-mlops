# AWS SageMaker MLOps Pipeline

**MTP Portfolio Project** | Dr. Tatianna Gilliam, Cloud & AI Architect (AZ-305 | AI-102 | AZ-104)

> **Public repo:** [github.com/Tmgilliam/aws-sagemaker-mlops](https://github.com/Tmgilliam/aws-sagemaker-mlops)  
> **Monorepo copy:** [MTP-Projects/aws-sagemaker-mlops](https://github.com/Tmgilliam/MTP-Projects/tree/main/aws-sagemaker-mlops)

> **MLS-C01 Path:** Third cert in the AWS track. This project completes the multi-cloud ML platform trilogy alongside Vertex AI (Scalable Simulation Framework) and Azure ML (ERP AI Delay Risk Phase 2).

---

## What This Project Proves

End-to-end SageMaker MLOps for the **ERP AI Delay Risk** use case — the same operational problem already deployed on GCP Cloud Run and documented for Azure migration. Same model family, same features, same governance intent; AWS-native orchestration via SageMaker Pipelines.

| Capability | Implementation |
|------------|----------------|
| Pipeline orchestration | `pipeline/pipeline_definition.py` — Processing, Training, Evaluation, Condition, RegisterModel |
| Model governance | SageMaker Model Registry with `PendingManualApproval` |
| Production monitoring | `monitoring/data_quality_monitor.py` — Model Monitor baselines and drift alerts |
| Feature Store | `features/` — Online and offline feature store integration |
| Infrastructure | `infrastructure/` — Terraform VPC, KMS, CloudWatch, EventBridge |
| CI/CD | `.github/workflows/` — GitHub Actions + CodePipeline |
| Explainability | `explainability/` — SHAP explanations + SageMaker Clarify |
| A/B Testing | `inference/ab_test_config.py` — Multi-model endpoints and traffic splitting |
| Multi-cloud reference | `docs/platform-comparison.md` — capstone SageMaker vs Vertex AI vs Azure ML |

---

## Project Structure

```
aws-sagemaker-mlops/
├── README.md
├── requirements.txt
│
├── pipeline/                          # Core ML Pipeline
│   ├── preprocessing.py               # SageMaker Processing job
│   ├── training.py                    # SageMaker Training job
│   ├── evaluation.py                  # Model evaluation script
│   └── pipeline_definition.py         # SageMaker Pipeline definition
│
├── inference/                         # Model Serving
│   ├── inference.py                   # Real-time scoring script
│   ├── batch_transform.py             # Batch transform job
│   ├── endpoint_config.py             # Endpoint deployment
│   ├── multi_model_endpoint.py        # Multi-model serving
│   ├── ab_test_config.py              # A/B testing configuration
│   └── shadow_deployment.py           # Shadow deployment testing
│
├── monitoring/                        # Production Observability
│   ├── data_quality_monitor.py        # SageMaker Model Monitor
│   ├── model_quality_monitor.py       # Model quality tracking
│   ├── alert_handler.py               # Lambda alert processing
│   ├── slack_notifier.py              # Slack integration
│   └── cloudwatch_dashboard.json      # Dashboard template
│
├── features/                          # Feature Store Integration
│   ├── feature_group.py               # Feature group definition
│   ├── ingest_features.py             # Feature ingestion
│   ├── feature_lookup.py              # Online feature lookup
│   └── offline_query.py               # Athena-based queries
│
├── explainability/                    # Model Explainability
│   ├── shap_explainer.py              # SHAP-based explanations
│   └── clarify_config.py              # SageMaker Clarify setup
│
├── governance/                        # Model Governance
│   └── lineage.py                     # ML lineage tracking
│
├── infrastructure/                    # Terraform IaC
│   ├── variables.tf                   # Centralized variables
│   ├── backend.tf                     # State management
│   ├── vpc.tf                         # VPC and networking
│   ├── kms.tf                         # Encryption keys
│   ├── cloudwatch.tf                  # Alarms and dashboards
│   ├── eventbridge.tf                 # Event-driven automation
│   ├── sagemaker_roles.tf             # IAM roles
│   ├── s3_buckets.tf                  # Data lake buckets
│   ├── outputs.tf                     # Terraform outputs
│   └── codepipeline.tf                # AWS CodePipeline CI/CD
│
├── .github/workflows/                 # GitHub Actions CI/CD
│   ├── ci.yml                         # Lint and test
│   ├── train.yml                      # Training pipeline
│   └── deploy.yml                     # Endpoint deployment
│
├── cicd/                              # AWS CodeBuild/CodePipeline
│   ├── buildspec.yml                  # CodeBuild spec
│   └── codepipeline.tf                # CodePipeline definition
│
├── scripts/                           # Utility Scripts
│   ├── generate_sample_data.py        # Synthetic data generator
│   └── run_local.py                   # Local pipeline execution
│
├── tests/                             # Test Suite
│   ├── conftest.py                    # Pytest configuration
│   ├── test_preprocessing.py          # Preprocessing tests
│   ├── test_training.py               # Training tests
│   ├── test_evaluation.py             # Evaluation tests
│   ├── test_inference.py              # Inference tests
│   └── test_pipeline_integration.py   # Integration tests
│
├── notebooks/                         # Interactive Notebooks
│   ├── 00_exploratory_data_analysis.ipynb
│   ├── 01_pipeline_walkthrough.ipynb
│   ├── 02_model_comparison.ipynb
│   └── 03_drift_analysis.ipynb
│
├── data/                              # Sample Data (generated)
│   └── erp_features.csv               # Generated via scripts/
│
├── docs/                              # Documentation
│   ├── mlops-architecture.md          # Architecture specification
│   ├── platform-comparison.md         # Multi-cloud comparison
│   ├── design-decisions.md            # Architecture Decision Records
│   └── model-card.md                  # ML Model Card
│
└── portfolio/                         # Career Artifacts
    ├── case-study.md
    ├── interview-talk-track.md
    └── resume-bullets.md
```

---

## Quick Start

### Prerequisites

- AWS account with SageMaker access
- SageMaker execution role with S3 and ECR permissions
- Python 3.10+ with dependencies from `requirements.txt`

### 1. Generate Sample Data

```bash
python scripts/generate_sample_data.py --output data/erp_features.csv --rows 5000
```

### 2. Run Local Pipeline (No AWS Required)

```bash
python scripts/run_local.py --input data/erp_features.csv --output-dir local_output
```

### 3. Run Tests

```bash
pytest tests/ -v --cov=pipeline --cov=inference
```

### 4. Deploy to AWS

```bash
# Provision infrastructure
cd infrastructure
terraform init
terraform apply -var="account_id=YOUR_ACCOUNT_ID"

# Upsert pipeline
python pipeline/pipeline_definition.py \
  --role arn:aws:iam::ACCOUNT:role/SageMakerExecutionRole \
  --bucket your-erp-ml-bucket \
  --region us-east-1
```

### 5. Start a Pipeline Run

```python
from pipeline.pipeline_definition import get_pipeline

pipeline = get_pipeline(role="arn:aws:iam::...", default_bucket="your-bucket")
execution = pipeline.start(parameters={"F1Threshold": 0.75})
```

---

## Component Guide

### Pipeline (`pipeline/`)

| File | Purpose |
|------|---------|
| `preprocessing.py` | Data validation, encoding, train/test split |
| `training.py` | RandomForest training with hyperparameters |
| `evaluation.py` | F1, AUC, precision, recall metrics |
| `pipeline_definition.py` | Full SageMaker Pipeline with F1 quality gate |

### Inference (`inference/`)

| File | Purpose |
|------|---------|
| `inference.py` | Real-time scoring with CSV/JSON support |
| `batch_transform.py` | Nightly batch scoring |
| `endpoint_config.py` | Endpoint deployment with data capture |
| `multi_model_endpoint.py` | Serve multiple model versions |
| `ab_test_config.py` | A/B testing with traffic splitting |
| `shadow_deployment.py` | Test new models without affecting production |

### Monitoring (`monitoring/`)

| File | Purpose |
|------|---------|
| `data_quality_monitor.py` | Feature drift detection with operations context |
| `alert_handler.py` | Lambda for processing violations |
| `slack_notifier.py` | Slack webhook integration |
| `cloudwatch_dashboard.json` | Dashboard template |

### Feature Store (`features/`)

| File | Purpose |
|------|---------|
| `feature_group.py` | Feature group definition |
| `ingest_features.py` | Batch and streaming ingestion |
| `feature_lookup.py` | Low-latency online lookup |
| `offline_query.py` | Athena queries for training data |

### Explainability (`explainability/`)

| File | Purpose |
|------|---------|
| `shap_explainer.py` | SHAP-based feature explanations |
| `clarify_config.py` | SageMaker Clarify bias detection |

### Infrastructure (`infrastructure/`)

| File | Purpose |
|------|---------|
| `variables.tf` | Centralized configuration |
| `vpc.tf` | Private subnets, NAT, VPC endpoints |
| `kms.tf` | CMK for S3 and SageMaker |
| `cloudwatch.tf` | Alarms and dashboard |
| `eventbridge.tf` | Event-driven automation |

---

## Multi-Cloud ML Platform Trilogy

| Platform | Project | Status |
|----------|---------|--------|
| Google Cloud | Scalable Simulation Framework + ERP AI Delay Risk Phase 1 | Built and deployed |
| Azure | ERP AI Delay Risk Phase 2–5 | Architected and partially deployed |
| AWS | This project | Built end-to-end |

> "The architecture pattern is the same: data layer, pipeline layer, serving layer, monitoring layer. The service names differ. The design judgment is identical."

---

## Target Roles

- Netflix and AWS-native ML platform teams
- MLS-C01-adjacent ML engineering and architecture roles
- Enterprise AI Architect positions valuing multi-cloud ML fluency

---

## Related Projects

- [erp-ai-delay-risk](https://github.com/Tmgilliam/erp-ai-delay-risk) — GCP deployment + Azure migration architecture
- [scalable-sim-framework](https://github.com/Tmgilliam/scalable-sim-framework) — Vertex AI Pipelines
