# Model Card — ERP Delay Risk Prediction

**Model Name:** erp-delay-risk-v1  
**Model Version:** 1.0  
**Author:** Dr. Tatianna Gilliam, Cloud & AI Architect  
**Last Updated:** July 2026  
**Model Type:** Binary Classification (RandomForest)

---

## Model Overview

### Purpose
Predict the probability that an ERP order will experience shipment delay, enabling proactive operations intervention before delays become stockouts, expedite charges, or customer escalations.

### Intended Use
- **Primary Users:** Supply chain planners, operations managers, demand planners
- **Use Cases:** Daily delay risk scoring, expedite decision support, supplier performance monitoring
- **Deployment:** SageMaker real-time endpoint + nightly batch transform

### Out of Scope
- Not intended for fully automated expedite decisions without human review
- Not designed for inventory replenishment optimization
- Not validated for industries outside manufacturing/distribution

---

## Model Architecture

| Component | Specification |
|-----------|---------------|
| Algorithm | RandomForestClassifier (scikit-learn) |
| Estimators | 100 trees |
| Max Depth | 10 |
| Class Weight | Balanced (handles ~25% late rate imbalance) |
| Framework | scikit-learn 1.2+ |

### Why RandomForest?
- **Interpretability:** Feature importances map to operational drivers
- **Robustness:** Handles mixed feature types without extensive preprocessing
- **Portability:** Same algorithm deployed across GCP, Azure, and AWS
- **Operational Alignment:** Decision trees mirror how planners reason about risk

---

## Training Data

### Data Source
- **Origin:** ERP order extracts (synthetic data for this portfolio project)
- **Time Period:** 18 months of historical orders
- **Size:** ~5,000 orders (train/test split: 80/20, stratified)

### Features

| Feature | Type | Description | Operational Meaning |
|---------|------|-------------|---------------------|
| `historical_lead_time_days` | float | Average lead time for item/plant | Primary delay driver |
| `supplier_reliability_score` | float | Supplier on-time delivery rate | Vendor performance signal |
| `current_available_qty` | int | ATP / inventory on hand | Coverage risk indicator |
| `num_open_orders_customer` | int | Open orders for customer | Backlog pressure |
| `past_due_invoices_flag` | int | AR past due indicator | Operational correlation |
| `order_priority` | int | Priority tier (1-5) | Expedite likelihood |
| `order_qty` | int | Order quantity | Size-based risk |
| `weekday_ordered` | int | Day of week (0-6) | Seasonal pattern |
| `month_ordered` | int | Month (1-12) | Seasonal pattern |
| `customer_id` | category | Customer identifier | Customer segment risk |
| `item_id` | category | Item/SKU identifier | Item-level risk |
| `plant` | category | Plant/facility code | Facility-level risk |

### Target Variable
- **Name:** `late_flag`
- **Type:** Binary (0 = On-Time, 1 = Late)
- **Class Balance:** ~25% late rate (class imbalance handled via balanced weighting)

---

## Evaluation Metrics

### Primary Metrics

| Metric | Threshold | Typical Performance |
|--------|-----------|---------------------|
| F1 Score | ≥ 0.75 | 0.78 - 0.82 |
| AUC-ROC | ≥ 0.80 | 0.82 - 0.86 |
| Precision | — | 0.72 - 0.78 |
| Recall | — | 0.80 - 0.88 |

### Why F1?
- **Class Imbalance:** Accuracy is misleading when only 25% of orders are late
- **Operational Balance:** F1 balances false positives (unnecessary expedites) and false negatives (missed delays)
- **Threshold Governance:** Pipeline gates on F1 ≥ 0.75 before model registration

### Confusion Matrix Interpretation

|  | Predicted On-Time | Predicted Late |
|--|-------------------|----------------|
| **Actual On-Time** | True Negative (good) | False Positive (over-expedite) |
| **Actual Late** | False Negative (missed delay) | True Positive (good) |

**Operational Impact:**
- **False Positives:** Unnecessary expedite costs, but low operational risk
- **False Negatives:** Missed delays → stockouts, customer escalations (higher impact)

---

## Feature Importance

Top 5 features by mean |SHAP value| (typical):

1. **historical_lead_time_days** — Primary delay predictor
2. **supplier_reliability_score** — Strong negative correlation with delays
3. **current_available_qty** — Inventory coverage indicator
4. **num_open_orders_customer** — Customer backlog pressure
5. **order_priority** — Priority tier effect

### Interpretation Guidelines
- Lead time variance is the primary operational signal
- Supplier reliability degradation indicates systemic risk
- Low inventory coverage amplifies delay probability
- High customer backlog correlates with fulfillment strain

---

## Ethical Considerations

### Bias Analysis
- **Facets Analyzed:** Plant, customer segment, order priority
- **Mitigation:** Class-balanced training, regular Model Monitor checks
- **No Sensitive Attributes:** Model does not use demographic data

### Fairness Considerations
- Model should not systematically disadvantage specific plants or customers
- Regular bias audits via SageMaker Clarify
- Human review required for all expedite decisions

### Limitations
- Model performance depends on ERP data quality
- Feature drift (e.g., new suppliers) requires monitoring and retraining
- Not validated for extreme demand scenarios (pandemic, supply chain crisis)

---

## Deployment Information

### Infrastructure
- **Endpoint:** SageMaker Real-Time Endpoint (`ml.m5.large`)
- **Batch:** SageMaker Batch Transform (nightly scoring)
- **Model Registry:** `erp-delay-risk-models` with `PendingManualApproval`

### Monitoring
- **Data Quality:** SageMaker Model Monitor (hourly baseline checks)
- **Model Quality:** F1 tracking on labeled ground truth
- **Drift Detection:** KS-test on lead time and supplier features

### Retraining Triggers
1. Model Monitor detects feature distribution drift (PSI > 0.1)
2. F1 score drops below 0.75 on evaluation window
3. Significant ERP system changes (new suppliers, plants)
4. Quarterly scheduled retraining

---

## Version History

| Version | Date | Changes | F1 Score |
|---------|------|---------|----------|
| 1.0 | July 2026 | Initial release | 0.79 |

---

## Contact

**Model Owner:** Dr. Tatianna Gilliam  
**Repository:** [aws-sagemaker-mlops](https://github.com/Tmgilliam/aws-sagemaker-mlops)  
**Related Projects:** ERP AI Delay Risk (GCP), Scalable Simulation Framework (Vertex AI)

---

## References

- [SageMaker Model Cards](https://docs.aws.amazon.com/sagemaker/latest/dg/model-cards.html)
- [SHAP Documentation](https://shap.readthedocs.io/)
- [ML Model Card Paper](https://arxiv.org/abs/1810.03993)
