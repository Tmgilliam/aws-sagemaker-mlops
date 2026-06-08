# Platform Comparison — SageMaker vs Vertex AI vs Azure ML

**Author:** Dr. Tatianna Gilliam, Cloud & AI Architect (AZ-305 | AI-102 | AZ-104)  
**Document Type:** Multi-Cloud ML Architecture Reference  
**Version:** 1.0 | June 2026  
**Portfolio Context:** Capstone of the multi-cloud ML platform trilogy. Completes the reference started in the Vertex AI Simulation Framework and the ERP AI Delay Risk Azure migration architecture document.

---

## Purpose

This is the definitive comparison document for architect interviews where the question is not "which platform is best" but "how do you choose, and can you operate on all three."

The answer is grounded in project proof:

| Platform | Portfolio Project | What Was Built |
|----------|-------------------|----------------|
| **Google Cloud** | Scalable Simulation Framework + ERP AI Delay Risk Phase 1 | Vertex AI Pipelines, Cloud Run deployment |
| **Azure** | ERP AI Delay Risk Phase 2 + Forecasting project | Azure ML architecture documented, Responsible AI dashboard, Container Apps deployment |
| **AWS** | This project — SageMaker MLOps Pipeline | SageMaker Pipelines, Model Registry, Model Monitor end-to-end |

Every row in the capability matrix below maps to something already built or documented — not claimed from documentation alone.

---

## Capability Matrix

| Capability | SageMaker | Vertex AI | Azure ML |
|---|---|---|---|
| Pipeline orchestration | SageMaker Pipelines | Vertex AI Pipelines (KFP) | Azure ML Pipelines (v2) |
| Feature store | SageMaker Feature Store | Vertex AI Feature Store | Azure ML Managed Feature Store |
| Model registry | SageMaker Model Registry | Vertex AI Model Registry | Azure ML Model Registry |
| Online serving | SageMaker Endpoint | Vertex AI Online Prediction | Azure ML Managed Online Endpoint |
| Batch serving | Batch Transform | Vertex AI Batch Prediction | Azure ML Batch Endpoint |
| Monitoring | Model Monitor | Vertex AI Model Monitoring | Azure ML Data Drift + Responsible AI Dashboard |
| Experiment tracking | SageMaker Experiments | Vertex AI Experiments | Azure ML Experiments |
| AutoML | SageMaker Autopilot | Vertex AI AutoML | Azure ML Automated ML |

**Architect's observation:** The rows are identical in intent. The column headers are the only thing that changes in a job interview whiteboard.

---

## Decision 1: When Would You Choose SageMaker Over Vertex AI?

### Choose SageMaker when:

**AWS-native organization with existing investment**
- IAM roles, VPC networking, and security groups already standardized on AWS
- Data lake on S3 with established lifecycle policies and cross-account access patterns
- Operations team trained on CloudWatch, AWS Config, and AWS Organizations guardrails

**Netflix-scale data gravity on S3**
- SageMaker's deepest integration is with S3 — training, processing, model artifacts, and Model Monitor reports all flow through S3 URIs
- For organizations where the data plane is S3-first, SageMaker minimizes data movement and cross-service authentication complexity
- Batch Transform and distributed training read directly from S3 prefixes without intermediate staging

**Regulatory and sovereign cloud requirements**
- AWS GovCloud for US government workloads
- Dedicated compliance programs (HIPAA BAA, FedRAMP) with SageMaker in scope
- Organizations where Azure/GCP compliance posture does not match procurement requirements

### Trade-offs to acknowledge:

- SageMaker Pipelines are AWS-proprietary (not KFP-native like Vertex AI)
- Data science UX (Studio vs. Vertex AI Workbench) is functional but less polished for notebook-first teams
- Multi-cloud portability requires abstraction at the pipeline script level, not the orchestration layer

### Portfolio proof:

This project — `pipeline/pipeline_definition.py` implements the full SageMaker Pipelines workflow for ERP delay risk. Same model, same features, same F1 threshold gate — different orchestration API.

---

## Decision 2: When Would You Choose Vertex AI Over SageMaker?

### Choose Vertex AI when:

**GCP-native organization with BigQuery data gravity**
- ERP extracts, analytics marts, and feature engineering already in BigQuery
- Vertex AI Feature Store integrates natively with BigQuery offline store
- Dataflow or Dataproc preprocessing feeds directly into Vertex AI Pipelines

**Google collaboration ecosystem**
- Colab Enterprise for notebook-based data science workflows
- Google Workspace integration for sharing experiment results and pipeline artifacts
- Teams already using Google Cloud's IAM and VPC Service Controls

**Data science team UX preference**
- Vertex AI Workbench provides a cohesive notebook → pipeline → endpoint experience
- Kubeflow Pipelines (KFP) compatibility means pipeline definitions are more portable across environments
- Vertex AI Experiments UI is often preferred for comparing runs and metrics

### Trade-offs to acknowledge:

- Smaller third-party MLOps tooling ecosystem compared to AWS
- Enterprise procurement may favor existing Microsoft or AWS EA agreements
- Vertex AI Model Monitoring is newer than SageMaker Model Monitor in production maturity

### Portfolio proof:

Scalable Simulation Framework — `vertex/pipeline.py` wraps the Monte Carlo engine as a KFP component with Vertex AI Experiments tracking. ERP AI Delay Risk Phase 1 deploys inference on Cloud Run with the same scikit-learn model this SageMaker project trains.

---

## Decision 3: When Would You Choose Azure ML Over Both?

### Choose Azure ML when:

**Microsoft-heavy enterprise environment**
- Azure AD (Entra ID) is the identity provider for all users and service principals
- Office 365, Teams, and Power Platform are the collaboration layer
- Existing Enterprise Agreement (EA) with Azure consumption commitments

**MLOps maturity and responsible AI governance**
- Azure ML Responsible AI Dashboard is the most mature interpretability and fairness tooling of the three platforms
- Built-in data drift detection with visual explanations for executive stakeholders
- MLflow integration for experiment tracking with enterprise SSO

**ERP and business application integration**
- Native integration with Dynamics 365, Power BI, and Azure Synapse for ERP data pipelines
- Azure API Management (APIM) for API governance — documented in ERP AI Delay Risk Phase 5
- Container Apps for scale-to-zero inference with managed identity to Key Vault and Blob Storage

### Trade-offs to acknowledge:

- Azure ML Pipelines v2 syntax differs significantly from KFP and SageMaker Pipelines
- Managed Online Endpoints have had regional availability gaps compared to SageMaker
- Multi-cloud portability requires the same script-level abstraction as AWS

### Portfolio proof:

ERP AI Delay Risk — `docs/azure-migration-architecture.md` defines the full Azure target state. Phase 4 deploys via Bicep IaC. Phase 5 adds Entra ID + APIM readiness. Drift monitoring (`monitoring/drift_monitor.py`) predates this SageMaker Model Monitor implementation — same governance intent, different API.

---

## Decision 4: Multi-Cloud ML — When to Use Each Platform in the Same Enterprise

Not every enterprise picks one cloud. The architect's job is to place workloads by **data gravity**, **team skill**, and **governance requirements** — not by preference.

### Pattern: Platform-per-workload in a multi-cloud enterprise

| Workload | Recommended Platform | Rationale |
|----------|---------------------|-----------|
| ERP delay risk scoring (Dynamics 365 data) | **Azure ML** | Data originates in D365 → Synapse → Azure ML is the shortest path |
| Monte Carlo simulation at scale (BigQuery inputs) | **Vertex AI** | BigQuery → Vertex AI Pipeline fan-out; KFP portability |
| Content recommendation / streaming ML (S3 data lake) | **SageMaker** | S3-native training; Batch Transform for nightly scoring |
| Cross-platform model governance | **Abstract registry interface** | Model metadata in each platform's registry; approval workflow standardized via internal MLOps spec |

### Pattern: Build on one, document portability to others

This is what the portfolio demonstrates:

1. **Build** the ERP model on GCP (Cloud Run) — fastest path to production proof
2. **Document** Azure migration architecture — proves platform-agnostic design thinking
3. **Implement** SageMaker Pipelines — proves AWS-native MLOps fluency

The model does not change. The container does not change. Only the orchestration wrapper and infrastructure substitution change.

### Anti-pattern: Multi-cloud for multi-cloud's sake

Running the same model on three platforms simultaneously in production adds operational cost with no business value. Multi-cloud ML architecture skill means **choosing correctly** and **porting confidently** — not deploying everywhere.

---

## Cross-Platform Design Patterns (Identical Across All Three)

These patterns appear in every platform implementation in this portfolio:

| Pattern | Implementation |
|---------|----------------|
| Separate training from serving | SageMaker Training Job / Vertex AI Custom Training / Azure ML Command Job |
| Register before deploying | Model Registry with manual approval gate |
| Monitor after deployment | Model Monitor / Vertex AI Model Monitoring / Azure ML Data Drift |
| Feature store for training-serving consistency | SageMaker / Vertex AI / Azure ML Feature Store |
| Quality gate in pipeline | ConditionStep (SageMaker) / exit handler (KFP) / if-condition (Azure ML) |
| Externalized model artifacts | S3 / GCS / Azure Blob — never bake model into container in MLOps maturity |

---

## Interview Decision Framework

When an interviewer asks "SageMaker or Vertex AI or Azure ML?", answer in three sentences:

1. **Data gravity:** Where does the training data live? Choose the platform closest to it.
2. **Identity and governance:** Which cloud already has your IAM, compliance, and EA commitment?
3. **Team skill:** Which MLOps toolchain does the data science team already operate?

Then land the capstone:

> "I have project proof on all three ML platforms. The architecture pattern is the same: data layer, pipeline layer, serving layer, monitoring layer. The service names differ. The design judgment is identical. That is what platform-agnostic ML architecture means in practice, not in theory."

---

## Architect's Capstone Statement

> "I have project proof on all three ML platforms. The architecture pattern is the same: data layer, pipeline layer, serving layer, monitoring layer. The service names differ. The design judgment is identical. That is what platform-agnostic ML architecture means in practice, not in theory."

This document completes the trilogy:

- **GCP:** Built and deployed (Vertex AI Pipelines + Cloud Run)
- **Azure:** Architected and partially deployed (Bicep IaC, Entra ID, APIM, drift monitoring)
- **AWS:** Built end-to-end (SageMaker Pipelines, Model Registry, Model Monitor)

The MLS-C01 cert path validates knowledge already proven in project form. The cert is the credential; the portfolio is the evidence.

---

## Related Documents

| Document | Project |
|----------|---------|
| SageMaker MLOps architecture | `docs/mlops-architecture.md` |
| Design decisions | `docs/design-decisions.md` |
| Interview talk tracks | `portfolio/interview-talk-track.md` |
| Vertex AI pipeline | Scalable Simulation Framework `vertex/pipeline.py` |
| Azure migration architecture | ERP AI Delay Risk `docs/azure-migration-architecture.md` |
