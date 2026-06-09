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
| Infrastructure | `infrastructure/` — IAM roles and S3 bucket layout (Terraform) |
| Multi-cloud reference | `docs/platform-comparison.md` — capstone SageMaker vs Vertex AI vs Azure ML |

---

## Project Structure

```
aws-sagemaker-mlops/
├── README.md
├── pipeline/
│   ├── preprocessing.py           # SageMaker Processing job
│   ├── training.py              # SageMaker Training job
│   ├── evaluation.py              # Model evaluation script
│   └── pipeline_definition.py     # SageMaker Pipeline definition
├── inference/
│   ├── inference.py               # Model serving script
│   ├── batch_transform.py         # Batch transform job
│   └── endpoint_config.py         # Real-time endpoint setup
├── monitoring/
│   ├── data_quality_monitor.py    # SageMaker Model Monitor
│   └── model_quality_monitor.py
├── notebooks/
│   └── 01_pipeline_walkthrough.ipynb
├── infrastructure/
│   ├── sagemaker_roles.tf         # IAM roles for SageMaker
│   └── s3_buckets.tf              # S3 data and model buckets
├── docs/
│   ├── mlops-architecture.md
│   ├── platform-comparison.md
│   └── design-decisions.md
└── portfolio/
    ├── case-study.md
    ├── interview-talk-track.md
    └── resume-bullets.md
```

---

## Quick Start

### Prerequisites

- AWS account with SageMaker access
- SageMaker execution role with S3 and ECR permissions
- Python 3.10+ with `sagemaker`, `boto3`, `scikit-learn`, `pandas`

### Upsert Pipeline

```bash
python pipeline/pipeline_definition.py \
  --role arn:aws:iam::ACCOUNT:role/SageMakerExecutionRole \
  --bucket your-erp-ml-bucket \
  --region us-east-1
```

### Start a Pipeline Run

```python
from pipeline.pipeline_definition import get_pipeline

pipeline = get_pipeline(role="arn:aws:iam::...", default_bucket="your-bucket")
execution = pipeline.start(parameters={"F1Threshold": 0.75})
```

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
