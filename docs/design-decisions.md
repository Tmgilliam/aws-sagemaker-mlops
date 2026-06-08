# Design Decisions — AWS SageMaker MLOps Pipeline

**Author:** Dr. Tatianna Gilliam, Cloud & AI Architect  
**Version:** 1.0 | June 2026

Architecture Decision Records for the SageMaker implementation of ERP delay risk. Each decision references the equivalent choice in the GCP and Azure portfolio projects.

---

## ADR-001: SageMaker Pipelines over Step Functions + Lambda

**Decision:** Use SageMaker Pipelines as the orchestration backbone.

**Rationale:** SageMaker Pipelines natively tracks lineage between processing, training, evaluation, and registration steps. Step Functions would require custom glue code for artifact passing and lacks built-in Model Registry integration.

**Multi-cloud equivalence:** Vertex AI Pipelines (Scalable Simulation Framework), Azure ML Pipelines (ERP AI Delay Risk Phase 2 doc).

---

## ADR-002: Four-Bucket S3 Layout

**Decision:** Separate S3 buckets for raw, processed, model artifacts, and monitoring data.

**Rationale:** Least-privilege IAM per pipeline step. Model artifacts retained indefinitely; training data archived to Glacier after 90 days.

**Multi-cloud equivalence:** Azure Blob containers in `azure-migration-architecture.md`; GCS buckets in GCP Phase 1 (implicit).

---

## ADR-003: RandomForest over Deep Learning

**Decision:** scikit-learn RandomForestClassifier via SKLearnProcessor and SKLearn estimator.

**Rationale:** Tabular ERP data with interpretable features. Feature importances map to operations language (lead time variance, supplier reliability). Same algorithm family across all three platform implementations.

---

## ADR-004: F1 Threshold ConditionStep at 0.75

**Decision:** Pipeline fails with `FailStep` if evaluation F1 < threshold (default 0.75).

**Rationale:** Delay risk is a class-imbalance problem where accuracy is misleading. F1 balances precision and recall for the minority "late" class. Threshold is parameterized for environment-specific SLAs.

---

## ADR-005: PendingManualApproval in Model Registry

**Decision:** All registered models start with `PendingManualApproval` status.

**Rationale:** Human review before production deployment. Metrics from `evaluation.json` attached to model package for reviewer context. Same governance pattern documented for Azure ML in ERP AI Delay Risk Phase 2.

---

## ADR-006: SageMaker Model Monitor over Custom Drift Script

**Decision:** Use SageMaker Model Monitor for production drift detection; retain custom KS-test in ERP AI Delay Risk as the portable fallback.

**Rationale:** Model Monitor provides managed baselines, scheduled constraint checks, and CloudWatch integration. Custom drift script remains valuable for non-SageMaker deployments (Cloud Run, Container Apps).

**Operational context:** Lead time variance drift is the primary failure mode — Model Monitor catches it at the feature distribution level before F1 degrades.

---

## ADR-007: Multi-Cloud Trilogy as Portfolio Strategy

**Decision:** Implement the same ERP use case on GCP (deployed), Azure (architected + partially deployed), and AWS (this project).

**Rationale:** Enterprise AI Architect roles value platform-agnostic ML fluency. Building the same problem three ways proves design judgment transfers across APIs — not just documentation literacy.

**Capstone framing:** Data layer, pipeline layer, serving layer, monitoring layer. Service names differ. Design judgment is identical.
