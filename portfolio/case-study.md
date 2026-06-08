# Case Study — AWS SageMaker MLOps Pipeline for ERP Delay Risk

**Dr. Tatianna Gilliam** | Cloud & AI Architect (AZ-305 | AI-102 | AZ-104)  
**Project:** AWS SageMaker MLOps Pipeline  
**Portfolio Series:** Multi-Cloud ML Platform Trilogy (Capstone)

---

## Problem

Manufacturing and distribution operations need to score open ERP orders for shipment delay risk before delays become stockouts, expedite charges, or customer escalations. The prediction must use operational features — lead time variance, inventory coverage, supplier reliability — that operations leaders already track, not abstract model outputs.

## Constraint

The architect must demonstrate ML platform fluency across three clouds for enterprise roles (Netflix/AWS-native, MLS-C01-adjacent, multi-cloud AI Architect). Building three unrelated ML demos does not prove transferability. Building the **same use case three ways** does.

## Solution

An end-to-end SageMaker MLOps pipeline for the ERP delay risk classifier — completing the trilogy started with Vertex AI Pipelines (Scalable Simulation Framework) and Azure ML architecture (ERP AI Delay Risk Phase 2).

### Architecture

1. **Data layer:** Four S3 buckets + SageMaker Feature Store for training-serving consistency
2. **Pipeline layer:** Processing → Training → Evaluation → F1 gate → Model Registry
3. **Serving layer:** Real-time endpoint + Batch Transform for nightly scoring
4. **Monitoring layer:** Model Monitor for lead time and supplier feature drift

### Key Technical Decisions

- F1 threshold ConditionStep prevents substandard models from reaching registry
- `PendingManualApproval` enforces human review before deployment
- Model Monitor interprets violations in operations language, not statistics

## Outcome

- Complete SageMaker Pipelines implementation with real SDK syntax
- Model Monitor setup with ERP-specific drift interpretation
- Definitive three-platform comparison document for architect interviews
- MLS-C01 cert path grounded in project evidence, not theory

## Multi-Cloud Positioning

| Platform | Evidence |
|----------|----------|
| GCP | ERP AI Delay Risk deployed on Cloud Run; Vertex AI Pipelines in Simulation Framework |
| Azure | Migration architecture, Bicep IaC, Entra ID, drift monitoring |
| AWS | This project — SageMaker Pipelines, Registry, Model Monitor |

> "I have project proof on all three ML platforms. The architecture pattern is the same. The service names differ. The design judgment is identical."

## Target Audience

Hiring managers and technical interviewers at AWS-native companies (Netflix), enterprises with multi-cloud ML strategy, and roles adjacent to MLS-C01 certification.
