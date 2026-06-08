# MLOps Architecture — AWS SageMaker Pipeline for ERP Delay Risk

**Author:** Dr. Tatianna Gilliam, Cloud & AI Architect (AZ-305 | AI-102 | AZ-104)  
**Document Type:** Architecture Specification  
**Version:** 1.0 | June 2026  
**Portfolio Context:** Capstone of the multi-cloud ML platform trilogy — completes project proof on SageMaker alongside Vertex AI (Scalable Simulation Framework) and Azure ML (ERP AI Delay Risk Phase 2 architecture + Forecasting project).

---

## Executive Summary

This document defines the target-state AWS MLOps architecture for the **ERP AI Delay Risk Prediction System** — the same operational use case already deployed on Google Cloud Run and documented for Azure migration. The AWS implementation uses SageMaker Pipelines as the orchestration backbone, SageMaker Model Registry for governance, SageMaker Endpoints for serving, and SageMaker Model Monitor for production drift detection.

The architecture is not a new problem. It is the **third expression of the same ML platform pattern**: data layer, pipeline layer, serving layer, monitoring layer. The service names differ from Vertex AI and Azure ML. The design judgment is identical.

**Operational context:** The system scores open ERP orders for shipment delay risk using domain-informed features — lead time variance, inventory coverage (ATP), supplier reliability, customer backlog, and AR risk signals. These are the same operational drivers managed in healthcare manufacturing environments where inventory accuracy, fill rate, and shipping accuracy are measured business outcomes.

---

## Use Case Alignment

| Dimension | GCP (Phase 1) | Azure (Phase 2 doc) | AWS (this document) |
|-----------|---------------|---------------------|---------------------|
| Inference | Cloud Run (FastAPI) | Azure Container Apps | SageMaker Real-Time Endpoint |
| Batch scoring | API batch endpoint + CLI | Scheduled Azure ML Pipeline | SageMaker Batch Transform |
| Model artifact | Baked in container | Azure Blob Storage | S3 `model-artifacts/` |
| Drift detection | Custom KS-test (`drift_monitor.py`) | Azure Function → custom metric | SageMaker Model Monitor |
| Orchestration | Manual / ad hoc | Azure ML Pipelines (documented) | SageMaker Pipelines |

This project completes the ML platform trilogy. Every ML platform decision is the same problem solved three ways.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           DATA LAYER (S3 + Feature Store)                   │
│  raw-data/  →  processed-data/  →  model-artifacts/  →  monitoring-data/  │
│  SageMaker Feature Store: online + offline ERP operational features         │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                    PIPELINE LAYER (SageMaker Pipelines)                     │
│  Processing → Training → Evaluation → Condition → RegisterModel             │
│  (Manual approval gate) → CreateModel → EndpointConfig → UpdateEndpoint     │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                    ┌─────────────────┴─────────────────┐
                    ▼                                   ▼
┌──────────────────────────────┐    ┌──────────────────────────────────────┐
│   SERVING LAYER              │    │   MONITORING LAYER                   │
│  Real-time Endpoint          │    │  Model Monitor (data + model quality)│
│  Batch Transform             │    │  CloudWatch (latency, errors, pipeline)│
│  Multi-Model Endpoint        │    │  Constraint violation alerts         │
└──────────────────────────────┘    └──────────────────────────────────────┘
```

---

## Data Layer

### S3 Bucket Separation of Concerns

| Bucket | Purpose | Lifecycle Policy |
|--------|---------|------------------|
| `s3://{account}-erp-raw-data/` | ERP extracts, `erp_features.csv` | Transition to Glacier after 90 days |
| `s3://{account}-erp-processed-data/` | Train/test splits from Processing job | Transition to Glacier after 90 days |
| `s3://{account}-erp-model-artifacts/` | `model.tar.gz`, evaluation outputs | **Retain indefinitely** — governance requirement |
| `s3://{account}-erp-monitoring-data/` | Model Monitor baselines, constraint reports | 365-day retention, then Glacier |

**Architect's rationale:** Separating buckets by concern enforces least-privilege IAM (processing jobs cannot write to model registry paths), simplifies audit trails, and mirrors the Blob container separation in the Azure migration architecture.

### S3 Lifecycle

- **Training data** (raw + processed): transition to S3 Glacier after 90 days. Training data is reproducible from ERP extracts; cold storage reduces cost without losing lineage.
- **Model artifacts**: no expiration. Model packages in SageMaker Model Registry reference S3 URIs; deleting artifacts breaks reproducibility and compliance audit.

### SageMaker Feature Store

SageMaker Feature Store provides **online** and **offline** stores for ERP operational features — the AWS equivalent of Vertex AI Feature Store and Azure ML Feature Store.

| Store Type | ERP Use Case | Equivalence |
|------------|--------------|-------------|
| **Offline store** | Training data joins, batch scoring feature retrieval | Vertex AI Feature Store offline / Azure ML offline store |
| **Online store** | Low-latency feature lookup at inference time | Vertex AI online serving / Azure ML online endpoints feature retrieval |

**Feature group: `erp-delay-risk-features`**

| Feature | Type | Operational Meaning |
|---------|------|---------------------|
| `historical_lead_time_days` | float | Lead time variance — primary delay driver |
| `supplier_reliability_score` | float | Supplier on-time delivery history |
| `current_available_qty` | int | ATP / inventory coverage |
| `num_open_orders_customer` | int | Customer backlog pressure |
| `past_due_invoices_flag` | int | AR risk signal |
| `order_priority` | int | Expedite / priority tier |
| `order_qty` | int | Order size |
| `weekday_ordered` | int | Seasonal / operational calendar |
| `month_ordered` | int | Seasonal pattern |

**Design pattern (platform-agnostic):** Register features once, serve to training and inference from the same definition. Prevents training-serving skew — the most common production ML failure mode in ERP scoring systems.

---

## Pipeline Layer — SageMaker Pipelines

Implementation: `pipeline/pipeline_definition.py`

### Step 1: ProcessingStep — Data Preprocessing and Validation

| Property | Value |
|----------|-------|
| Processor | `SKLearnProcessor` (managed scikit-learn container) |
| Script | `pipeline/preprocessing.py` |
| Input | `s3://{raw-bucket}/erp_features.csv` |
| Output | Train/test splits → `s3://{processed-bucket}/train/` and `/test/` |
| Instance | `ml.m5.large` (parameterized) |

**Responsibilities:**
- Validate schema against ERP order payload contract (`OrderPayload` in ERP AI Delay Risk)
- Handle missing values, encode categoricals (`plant`, `customer_id`, `item_id`)
- Compute derived features (days-to-ship window, inventory coverage ratio)
- Split stratified on `late_flag` target
- Emit data quality report (row counts, null rates, class balance)

### Step 2: TrainingStep — Model Training

| Property | Value |
|----------|-------|
| Estimator | `SKLearn` estimator with `entry_point=training.py` |
| Input | Processed train data from Step 1 |
| Output | `model.tar.gz` → `s3://{model-bucket}/` |
| Instance | `ml.m5.large` (parameterized) |
| Hyperparameters | `n_estimators`, `max_depth` (pipeline parameters) |

**Model:** `RandomForestClassifier` — same algorithm family as GCP Phase 1 deployment. Platform portability requires algorithm consistency, not framework lock-in.

### Step 3: EvaluationStep — Model Evaluation

| Property | Value |
|----------|-------|
| Processor | `SKLearnProcessor` |
| Script | `pipeline/evaluation.py` |
| Inputs | Model artifact + test split |
| Output | `evaluation.json` with `f1_score`, `auc`, `precision`, `recall` |

### Step 4: ConditionStep — Quality Gate

```
IF f1_score >= f1_threshold (default 0.75)
  → proceed to RegisterModel
ELSE
  → fail pipeline with message:
    "Model F1 {score} below threshold {threshold}. Review feature drift
     or retrain with updated ERP extract."
```

This gate mirrors the evaluation condition in Vertex AI Pipelines (Scalable Simulation Framework) and the approval workflow documented for Azure ML in ERP AI Delay Risk Phase 2.

### Step 5: RegisterModel — Model Registry

| Property | Value |
|----------|-------|
| Model package group | `erp-delay-risk-models` |
| Approval status | `PendingManualApproval` |
| Metrics | Attached from `evaluation.json` via `ModelMetrics` |

### Step 6: Manual Approval Gate

Human reviewer (ML architect or operations lead) inspects:
- F1, AUC, precision, recall against business SLA
- Feature importance stability vs. prior model version
- Data quality report from Step 1

Approval transitions model package to `Approved` — required before deployment step executes.

### Step 7: Deployment — CreateModel + EndpointConfig + UpdateEndpoint

| Property | Value |
|----------|-------|
| Endpoint name | `erp-delay-risk-endpoint` |
| Instance type | `ml.m5.large` (dev/staging); `ml.m5.xlarge` (production) |
| Strategy | Blue/green via `UpdateEndpoint` with new endpoint config |

---

## Serving Layer

### Real-Time Endpoint

SageMaker Endpoint for API inference — equivalent to:
- **Vertex AI Online Prediction** (Cloud Run wrapper in GCP Phase 1)
- **Azure ML Managed Online Endpoint** (documented in Azure migration architecture)

**Inference contract:** Same `OrderPayload` schema. Response: `late_flag_pred`, `late_probability`.

**Multi-model endpoint (cost optimization):** Serve `v1` and `v2` model versions on a single endpoint with target variant weights. Useful for portfolio/demo environments and A/B testing in production.

### Batch Transform

SageMaker Batch Transform for scheduled scoring — equivalent to:
- **Vertex AI Batch Prediction**
- **Azure ML Batch Endpoint**

**Use case:** Nightly scoring of all open ERP orders. Input: CSV in S3. Output: predictions CSV + summary statistics to `s3://{processed-bucket}/batch-scores/`.

Implementation: `inference/batch_transform.py`

### Endpoint Configuration

Implementation: `inference/endpoint_config.py` — defines instance type, auto-scaling policy, data capture for Model Monitor.

---

## Monitoring Layer

### SageMaker Model Monitor — Data Quality

Monitors feature distribution drift vs. training baseline.

| Monitor Type | What It Detects | ERP Operational Implication |
|--------------|-----------------|------------------------------|
| **Data quality** | Feature distribution shift, missing value rate change | Lead time variance features drifting → model may underestimate risk for new delay category |
| **Model quality** | Prediction distribution shift, accuracy degradation | F1 degradation → escalation rules may fire too late |

Implementation: `monitoring/data_quality_monitor.py`, `monitoring/model_quality_monitor.py`

**ERP context:** If `historical_lead_time_days` or `supplier_reliability_score` drift from their training distribution, the model may underestimate risk for a new category of delays — exactly the operational failure mode this monitoring is designed to catch. This is the SageMaker-native expression of the KS-test drift monitor built in ERP AI Delay Risk Phase 2.

### CloudWatch Integration

| Metric | Source | Alert Threshold |
|--------|--------|-----------------|
| Endpoint latency p99 | SageMaker Endpoint | > 500ms |
| Endpoint 5xx rate | SageMaker Endpoint | > 1% over 5 min |
| Pipeline execution failure | SageMaker Pipelines | Any failure |
| Model Monitor violations | CloudWatch Events | Any constraint breach |

---

## IAM and Infrastructure

Terraform definitions in `infrastructure/`:

- `sagemaker_roles.tf` — SageMaker execution role, pipeline role, Model Monitor role
- `s3_buckets.tf` — Four-bucket layout with lifecycle policies

**Principle:** Least-privilege IAM per pipeline step. Processing jobs read raw/processed buckets only. Training jobs write model artifacts. Model Monitor reads endpoint capture data only.

---

## MLOps Maturity Comparison — Three Platforms

| Capability | SageMaker | Vertex AI | Azure ML |
|---|---|---|---|
| Pipeline orchestration | SageMaker Pipelines | Vertex AI Pipelines (KFP) | Azure ML Pipelines |
| Feature store | SageMaker Feature Store | Vertex AI Feature Store | Azure ML Managed Feature Store |
| Model registry | SageMaker Model Registry | Vertex AI Model Registry | Azure ML Model Registry |
| Online serving | SageMaker Endpoint | Vertex AI Online Endpoint | Azure ML Managed Online Endpoint |
| Batch serving | Batch Transform | Vertex AI Batch Prediction | Azure ML Batch Endpoint |
| Monitoring | Model Monitor | Vertex AI Model Monitoring | Azure ML Data Drift / Responsible AI Dashboard |
| Experiment tracking | SageMaker Experiments | Vertex AI Experiments | Azure ML Experiments |
| AutoML | SageMaker Autopilot | Vertex AI AutoML | Azure ML Automated ML |

---

## Architect's Framing

> "The capabilities are identical across all three platforms. The APIs differ. The managed infrastructure differs. The design patterns — separate training from serving, register before deploying, monitor after deployment — are the same. An ML architect who understands one platform deeply can operate on any of them within days."

This SageMaker implementation is not a greenfield experiment. It is the AWS-native completion of a multi-cloud ML architecture story that began with Vertex AI Pipelines in the Scalable Simulation Framework and continued with Azure ML documentation in ERP AI Delay Risk Phase 2. The ERP delay risk model is the through-line; the platform is the variable.

**Portfolio positioning:** Target roles at Netflix (AWS-native), MLS-C01-adjacent positions, and enterprise AI Architect roles where ML platform knowledge across clouds is valued. Project proof on all three platforms — not claimed, built.

---

## Related Documents

| Document | Location |
|----------|----------|
| Platform comparison (capstone reference) | `docs/platform-comparison.md` |
| Design decisions | `docs/design-decisions.md` |
| Pipeline implementation | `pipeline/pipeline_definition.py` |
| GCP ERP deployment | [erp-ai-delay-risk](https://github.com/Tmgilliam/erp-ai-delay-risk) |
| Vertex AI pipeline | [scalable-sim-framework/vertex](https://github.com/Tmgilliam/scalable-sim-framework) |
| Azure migration architecture | ERP AI Delay Risk `docs/azure-migration-architecture.md` |
