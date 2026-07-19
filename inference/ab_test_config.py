"""A/B testing configuration for delay risk model endpoints.

Enables controlled traffic splitting between model versions for
production experimentation and gradual rollouts.
"""

from __future__ import annotations

import json
import logging
import random
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

import boto3
import sagemaker
from sagemaker.model import Model

logger = logging.getLogger(__name__)


@dataclass
class ModelVariant:
    """Configuration for a model variant in A/B test."""
    
    name: str
    model_data_url: str
    instance_type: str = "ml.m5.large"
    initial_instance_count: int = 1
    initial_weight: float = 50.0
    
    def to_production_variant(self) -> Dict[str, Any]:
        """Convert to SageMaker production variant format."""
        return {
            "VariantName": self.name,
            "ModelName": f"erp-delay-risk-{self.name}",
            "InstanceType": self.instance_type,
            "InitialInstanceCount": self.initial_instance_count,
            "InitialVariantWeight": self.initial_weight,
        }


@dataclass
class ABTestConfig:
    """Configuration for an A/B test experiment."""
    
    experiment_name: str
    control_variant: ModelVariant
    treatment_variant: ModelVariant
    traffic_split: float = 50.0
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    success_metric: str = "f1_score"
    minimum_sample_size: int = 1000
    
    def __post_init__(self):
        if self.start_time is None:
            self.start_time = datetime.utcnow()
        
        self.control_variant.initial_weight = 100 - self.traffic_split
        self.treatment_variant.initial_weight = self.traffic_split


class ABTestManager:
    """
    Manages A/B testing for delay risk model endpoints.
    
    Features:
    - Traffic splitting between model versions
    - Gradual rollout support
    - Metric collection for comparison
    - Automatic winner selection
    """

    def __init__(
        self,
        endpoint_name: str = "erp-delay-risk-ab-test",
        role_arn: str = None,
        region: Optional[str] = None,
    ) -> None:
        """
        Initialize A/B test manager.
        
        Args:
            endpoint_name: Base endpoint name.
            role_arn: SageMaker execution role ARN.
            region: AWS region.
        """
        self.endpoint_name = endpoint_name
        self.role_arn = role_arn
        self._boto_session = boto3.Session(region_name=region)
        self._sm_session = sagemaker.Session(boto_session=self._boto_session)
        self._sm_client = self._boto_session.client("sagemaker")
        self._cw_client = self._boto_session.client("cloudwatch")
        
        self._active_experiments: Dict[str, ABTestConfig] = {}

    def create_ab_test_endpoint(
        self,
        config: ABTestConfig,
        image_uri: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Create an A/B test endpoint with two model variants.
        
        Args:
            config: A/B test configuration.
            image_uri: Container image URI.
        
        Returns:
            Endpoint creation metadata.
        """
        if image_uri is None:
            image_uri = sagemaker.image_uris.retrieve(
                framework="sklearn",
                region=self._sm_session.boto_region_name,
                version="1.2-1",
                py_version="py3",
                instance_type=config.control_variant.instance_type,
            )
        
        control_model = Model(
            image_uri=image_uri,
            model_data=config.control_variant.model_data_url,
            role=self.role_arn,
            sagemaker_session=self._sm_session,
            name=f"erp-delay-risk-{config.control_variant.name}",
        )
        control_model.create()
        
        treatment_model = Model(
            image_uri=image_uri,
            model_data=config.treatment_variant.model_data_url,
            role=self.role_arn,
            sagemaker_session=self._sm_session,
            name=f"erp-delay-risk-{config.treatment_variant.name}",
        )
        treatment_model.create()
        
        endpoint_config_name = f"{self.endpoint_name}-config"
        
        self._sm_client.create_endpoint_config(
            EndpointConfigName=endpoint_config_name,
            ProductionVariants=[
                config.control_variant.to_production_variant(),
                config.treatment_variant.to_production_variant(),
            ],
        )
        
        self._sm_client.create_endpoint(
            EndpointName=self.endpoint_name,
            EndpointConfigName=endpoint_config_name,
        )
        
        self._active_experiments[config.experiment_name] = config
        
        return {
            "endpoint_name": self.endpoint_name,
            "experiment_name": config.experiment_name,
            "control_variant": config.control_variant.name,
            "treatment_variant": config.treatment_variant.name,
            "traffic_split": f"{100-config.traffic_split}% / {config.traffic_split}%",
        }

    def update_traffic_split(
        self,
        control_weight: float,
        treatment_weight: float,
    ) -> Dict[str, Any]:
        """
        Update traffic split between variants.
        
        Args:
            control_weight: Weight for control variant.
            treatment_weight: Weight for treatment variant.
        
        Returns:
            Update metadata.
        """
        self._sm_client.update_endpoint_weights_and_capacities(
            EndpointName=self.endpoint_name,
            DesiredWeightsAndCapacities=[
                {
                    "VariantName": "control",
                    "DesiredWeight": control_weight,
                },
                {
                    "VariantName": "treatment",
                    "DesiredWeight": treatment_weight,
                },
            ],
        )
        
        return {
            "endpoint_name": self.endpoint_name,
            "new_split": f"{control_weight}% / {treatment_weight}%",
        }

    def gradual_rollout(
        self,
        target_treatment_weight: float,
        steps: int = 5,
        step_duration_minutes: int = 30,
    ) -> Dict[str, Any]:
        """
        Perform gradual rollout to treatment variant.
        
        Args:
            target_treatment_weight: Final treatment weight.
            steps: Number of rollout steps.
            step_duration_minutes: Duration between steps.
        
        Returns:
            Rollout plan.
        """
        current_weight = 0
        weight_increment = target_treatment_weight / steps
        
        rollout_plan = []
        for step in range(1, steps + 1):
            current_weight = min(current_weight + weight_increment, target_treatment_weight)
            rollout_plan.append({
                "step": step,
                "treatment_weight": round(current_weight, 1),
                "control_weight": round(100 - current_weight, 1),
            })
        
        return {
            "total_steps": steps,
            "step_duration_minutes": step_duration_minutes,
            "rollout_plan": rollout_plan,
        }

    def get_variant_metrics(
        self,
        start_time: datetime,
        end_time: datetime,
    ) -> Dict[str, Dict[str, float]]:
        """
        Get metrics for each variant from CloudWatch.
        
        Args:
            start_time: Start of measurement period.
            end_time: End of measurement period.
        
        Returns:
            Metrics by variant.
        """
        metrics = {}
        
        for variant_name in ["control", "treatment"]:
            response = self._cw_client.get_metric_statistics(
                Namespace="AWS/SageMaker",
                MetricName="Invocations",
                Dimensions=[
                    {"Name": "EndpointName", "Value": self.endpoint_name},
                    {"Name": "VariantName", "Value": variant_name},
                ],
                StartTime=start_time,
                EndTime=end_time,
                Period=3600,
                Statistics=["Sum"],
            )
            
            total_invocations = sum(
                dp["Sum"] for dp in response.get("Datapoints", [])
            )
            
            latency_response = self._cw_client.get_metric_statistics(
                Namespace="AWS/SageMaker",
                MetricName="ModelLatency",
                Dimensions=[
                    {"Name": "EndpointName", "Value": self.endpoint_name},
                    {"Name": "VariantName", "Value": variant_name},
                ],
                StartTime=start_time,
                EndTime=end_time,
                Period=3600,
                Statistics=["Average", "p99"],
            )
            
            metrics[variant_name] = {
                "invocations": total_invocations,
                "avg_latency_ms": latency_response.get("Datapoints", [{}])[0].get("Average", 0) / 1000,
            }
        
        return metrics

    def evaluate_experiment(
        self,
        experiment_name: str,
        control_metrics: Dict[str, float],
        treatment_metrics: Dict[str, float],
        alpha: float = 0.05,
    ) -> Dict[str, Any]:
        """
        Evaluate A/B test results.
        
        Args:
            experiment_name: Name of the experiment.
            control_metrics: Metrics from control variant.
            treatment_metrics: Metrics from treatment variant.
            alpha: Significance level.
        
        Returns:
            Experiment evaluation.
        """
        control_f1 = control_metrics.get("f1_score", 0)
        treatment_f1 = treatment_metrics.get("f1_score", 0)
        
        relative_improvement = (treatment_f1 - control_f1) / control_f1 * 100 if control_f1 > 0 else 0
        
        if relative_improvement > 5:
            recommendation = "DEPLOY_TREATMENT"
            rationale = f"Treatment shows {relative_improvement:.1f}% improvement in F1 score"
        elif relative_improvement < -5:
            recommendation = "KEEP_CONTROL"
            rationale = f"Control performs {abs(relative_improvement):.1f}% better than treatment"
        else:
            recommendation = "CONTINUE_TEST"
            rationale = "No significant difference detected, continue testing"
        
        return {
            "experiment_name": experiment_name,
            "control_f1": control_f1,
            "treatment_f1": treatment_f1,
            "relative_improvement_pct": relative_improvement,
            "recommendation": recommendation,
            "rationale": rationale,
        }

    def promote_winner(
        self,
        winner_variant: str,
    ) -> Dict[str, Any]:
        """
        Promote winning variant to 100% traffic.
        
        Args:
            winner_variant: Name of the winning variant.
        
        Returns:
            Promotion metadata.
        """
        if winner_variant == "control":
            control_weight, treatment_weight = 100, 0
        else:
            control_weight, treatment_weight = 0, 100
        
        return self.update_traffic_split(control_weight, treatment_weight)


def ab_test_cli():
    """CLI for A/B test operations."""
    import argparse
    
    parser = argparse.ArgumentParser(description="A/B test management")
    parser.add_argument("--action", choices=["create", "update-split", "metrics", "evaluate"])
    parser.add_argument("--endpoint-name", default="erp-delay-risk-ab-test")
    parser.add_argument("--role", help="SageMaker role ARN")
    parser.add_argument("--control-model", help="Control model S3 URI")
    parser.add_argument("--treatment-model", help="Treatment model S3 URI")
    parser.add_argument("--split", type=float, default=50.0, help="Treatment traffic %")
    parser.add_argument("--region", default=None)
    args = parser.parse_args()
    
    manager = ABTestManager(
        endpoint_name=args.endpoint_name,
        role_arn=args.role,
        region=args.region,
    )
    
    if args.action == "create":
        config = ABTestConfig(
            experiment_name="delay-risk-v2-test",
            control_variant=ModelVariant(name="control", model_data_url=args.control_model),
            treatment_variant=ModelVariant(name="treatment", model_data_url=args.treatment_model),
            traffic_split=args.split,
        )
        result = manager.create_ab_test_endpoint(config)
    elif args.action == "update-split":
        result = manager.update_traffic_split(100 - args.split, args.split)
    else:
        result = {"error": "Unknown action"}
    
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    ab_test_cli()
