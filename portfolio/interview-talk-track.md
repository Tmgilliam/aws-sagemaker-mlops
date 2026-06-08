# Interview Talk Track — AWS SageMaker MLOps Pipeline

How to talk about this project in interviews. Three versions for three interviewer types. The voice is architect-level, operationally grounded, multi-cloud fluent.

This project is the **capstone of the ML platform trilogy** — SageMaker completes project proof alongside Vertex AI (Scalable Simulation Framework) and Azure ML (ERP AI Delay Risk Phase 2).

---

## VERSION 1 — For Netflix Interviewers (AWS-Native)

**Opening question:** "What's your AWS ML experience?"

### 60-second pitch

> "I built an end-to-end SageMaker MLOps pipeline for ERP shipment delay risk
> prediction — the same operational use case I already deployed on GCP Cloud Run
> and documented for Azure migration. The SageMaker implementation uses
> Pipelines for orchestration, Model Registry with manual approval gates, and
> Model Monitor for production drift detection on lead time variance and supplier
> reliability features.
>
> The pipeline has five steps: preprocessing with SKLearnProcessor, training
> with a parameterized RandomForest, evaluation that writes F1 and AUC to
> evaluation.json, a ConditionStep that gates registration at F1 >= 0.75, and
> RegisterModel with PendingManualApproval. Model Monitor catches the exact
> failure mode I've seen in operations — when lead time features drift, the
> model underestimates risk for a new category of delays.
>
> What makes this more than an AWS tutorial is the three-platform comparison
> I've documented. I've built on GCP, architected Azure, and now completed AWS.
> The design patterns are identical; only the APIs differ."

### Architecture deep-dive (5 minutes)

Walk top-down: business problem → data layer → pipeline → serving → monitoring → multi-cloud framing.

**Step 1 — Business problem (30 seconds)**
> "Open ERP orders need delay risk scores before they become stockouts or
> expedite charges. The model uses lead time variance, ATP coverage, supplier
> reliability, and customer backlog — the same drivers I managed in healthcare
> manufacturing operations."

**Step 2 — Data layer (60 seconds)**
> "Four S3 buckets with separation of concerns: raw ERP extracts, processed
> train/test splits, model artifacts with indefinite retention, and monitoring
> data for Model Monitor baselines. SageMaker Feature Store provides online and
> offline stores — same pattern as Vertex AI Feature Store and Azure ML Feature
> Store. The point is training-serving consistency, not which vendor's feature
> store you pick."

**Step 3 — Pipeline layer (90 seconds)**
> "SageMaker Pipelines with real SDK syntax — ProcessingStep, TrainingStep,
> ConditionStep, RegisterModel. The F1 threshold gate is not optional governance;
> it's the same quality gate I'd put in a Vertex AI Pipeline or Azure ML Pipeline.
> Manual approval before deployment is PendingManualApproval in Model Registry.
> I've seen teams skip this step and deploy models that passed offline eval but
> failed on shifted supplier data within two weeks."

**Step 4 — Serving layer (60 seconds)**
> "Real-time endpoint for API inference, Batch Transform for nightly scoring of
> all open orders, and multi-model endpoint for A/B testing model versions on
> the same infrastructure. Direct equivalents to Vertex AI Online and Batch
> Endpoints, and Azure ML Managed Online and Batch Endpoints."

**Step 5 — Monitoring layer (60 seconds)**
> "SageMaker Model Monitor establishes a baseline from training data, schedules
> hourly or daily constraint checks against the live endpoint, and surfaces
> violations in operations language — not just statistics. If
> historical_lead_time_days drifts, I can tell the planning team exactly what
> that means for their expedite decisions. I built the same governance in ERP AI
> Delay Risk Phase 2 with a scipy KS-test; Model Monitor is the managed version."

**Step 6 — Multi-cloud close (30 seconds)**
> "This is the third platform in my ML trilogy. Same use case, same model
> family, same governance intent. Netflix-scale data lives on S3 — that's why
> SageMaker is the right AWS answer. But I can operate on Vertex AI or Azure ML
> within days because the architecture pattern is already in muscle memory."

### Predictable hard questions

**"Why RandomForest and not deep learning?"**
> "Tabular ERP data with interpretable features and a few thousand rows per
> training window. RandomForest gives feature importances the operations team
> can discuss — lead time variance, supplier reliability — without a SHAP
> explainer layer. Same model family across all three platform implementations
> for portability."

**"How does this compare to your GCP deployment?"**
> "GCP Phase 1 is Cloud Run inference with the model baked into the container —
> fast to deploy, not MLOps-mature. This SageMaker project is what Phase 1
> evolves into: externalized artifacts, pipeline orchestration, registry
> governance, production monitoring. The Azure migration doc describes the same
> maturity level for the Microsoft stack."

**"What's your S3 data strategy?"**
> "Separation of concerns across four buckets. Training data transitions to
> Glacier after 90 days — reproducible from ERP extracts. Model artifacts never
> expire — registry references depend on them. Monitoring data has its own
> bucket so Model Monitor IAM is scoped to capture paths only."

---

## VERSION 2 — For Any ML Platform Question

**Opening question:** "Compare SageMaker, Vertex AI, and Azure ML."

### 90-second structured answer

> "All three platforms solve the same MLOps problem with different APIs. I have
> project proof on each one.
>
> **Choose SageMaker** when the organization is AWS-native — existing IAM, VPC,
> S3 data lake. Netflix-scale data on S3 is SageMaker's deepest integration.
> GovCloud for regulated workloads.
>
> **Choose Vertex AI** when the organization is GCP-native — BigQuery data
> gravity, Colab Enterprise for data science teams, KFP pipeline portability.
> I built the Vertex AI Pipeline wrapper in my Scalable Simulation Framework.
>
> **Choose Azure ML** when the enterprise is Microsoft-heavy — Entra ID, Dynamics
> 365 ERP data, EA commitments. Azure ML's Responsible AI Dashboard is the most
> mature governance tooling of the three. I documented the Azure architecture for
> ERP AI Delay Risk and deployed via Bicep IaC.
>
> The decision framework is: data gravity first, identity and governance second,
> team skill third. Not platform preference.
>
> The architecture pattern is identical: data layer, pipeline layer, serving
> layer, monitoring layer. I can draw the same diagram on a whiteboard and just
> change the service names in each column."

### Whiteboard diagram (describe verbally)

```
DATA:        S3 / GCS / Blob  +  Feature Store
PIPELINE:    SageMaker / Vertex AI / Azure ML Pipelines
REGISTRY:    Model Registry (all three) + manual approval
SERVING:     Real-time endpoint + batch scoring
MONITORING:  Model Monitor / Vertex Monitoring / Azure Data Drift
```

### Land the close

> "Choose based on your existing cloud investment and data gravity, not platform
> preference. I have project proof on all three. The design judgment is
> identical."

**Pointer:** Full comparison in `docs/platform-comparison.md` — four decision points with trade-offs and portfolio evidence per platform.

---

## VERSION 3 — For the MLS-C01 Cert Path

**Opening question:** "You're studying for MLS-C01 — what do you already know?"

### 90-second framing

> "Every concept in MLS-C01 maps to something I've already built. The cert
> validates knowledge I have in project form.
>
> **SageMaker Pipelines** — I've coded the full pipeline definition: ProcessingStep,
> TrainingStep, ConditionStep, RegisterModel. Same orchestration pattern as the
> Vertex AI Pipelines I built in the Scalable Simulation Framework, different API.
>
> **Model Monitor** — I've implemented data quality baseline, monitoring schedules,
> and violation interpretation for ERP lead time features. Same governance intent
> as the KS-test drift monitor I built in ERP AI Delay Risk Phase 2.
>
> **Feature engineering and store** — SageMaker Feature Store online/offline stores
> map directly to Vertex AI Feature Store and the feature schema in my ERP model.
>
> **Model deployment** — Real-time endpoints, Batch Transform, multi-model
> endpoints. I've deployed inference on Cloud Run (GCP), documented Azure
> Container Apps, and defined SageMaker endpoint config in this project.
>
> **SageMaker built-in algorithms and Autopilot** — I chose sklearn RandomForest
> for interpretability, but the pipeline structure supports swapping in Autopilot
> or built-in XGBoost without changing the governance layer.
>
> The MLS-C01 is the third cert in my AWS path after AZ-305, AI-102, and AZ-104.
> It's not starting from zero — it's formalizing multi-cloud ML architecture
> fluency I already demonstrate in the portfolio."

### MLS-C01 domain mapping

| MLS-C01 Domain | Portfolio Evidence |
|----------------|-------------------|
| Data Engineering | S3 bucket layout, preprocessing pipeline, Feature Store |
| Exploratory Data Analysis | ERP feature schema, data quality report in preprocessing |
| Modeling | RandomForest training, hyperparameter parameterization |
| Feature Engineering | ERP operational features, categorical encoding |
| SageMaker Fundamentals | Pipelines, Training, Processing, Endpoints |
| Machine Learning Implementation | Full pipeline_definition.py |
| MLOps | Model Registry, Model Monitor, ConditionStep gate |
| Automation | Pipeline upsert, monitoring schedule cron |

### Close

> "The cert is the credential. The portfolio is the evidence. I didn't study
> SageMaker in isolation — I built the same ERP use case on GCP, documented
> Azure, and completed AWS to prove the patterns transfer."

---

## Power Phrases

Use sparingly — one per interview, not all of them.

- *"The capabilities are identical. The APIs differ. The design patterns are the same."*
- *"I didn't model delay risk from the outside — I spent years inside the system that generates it."*
- *"Model Monitor catches the failure mode where lead time features drift and the model stops matching operational reality."*
- *"Register before deploying. Monitor after deployment. That rule doesn't change across clouds."*
- *"This is the third platform in the trilogy — not claimed, built."*

---

## Related Documents

| Document | Purpose |
|----------|---------|
| `docs/platform-comparison.md` | Full four-decision comparison |
| `docs/mlops-architecture.md` | SageMaker architecture spec |
| `portfolio/case-study.md` | Written case study for applications |
| `portfolio/resume-bullets.md` | Resume-ready bullet points |
