"""SageMaker Clarify configuration for bias detection and model explainability.

Configures Clarify processing jobs for:
- Pre-training bias analysis
- Post-training bias analysis  
- SHAP-based feature attributions
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

import boto3
from sagemaker import Session
from sagemaker.clarify import (
    BiasConfig,
    DataConfig,
    ModelConfig,
    ModelPredictedLabelConfig,
    SHAPConfig,
)

logger = logging.getLogger(__name__)


class ClarifyConfiguration:
    """
    SageMaker Clarify configuration for ERP delay risk model.
    
    Provides configurations for:
    - Bias detection in training data and model predictions
    - SHAP-based model explanations
    - Feature attribution analysis
    """

    def __init__(
        self,
        role_arn: str,
        s3_data_input_path: str,
        s3_output_path: str,
        model_name: Optional[str] = None,
        endpoint_name: Optional[str] = None,
        region: Optional[str] = None,
    ) -> None:
        """
        Initialize Clarify configuration.
        
        Args:
            role_arn: SageMaker execution role ARN.
            s3_data_input_path: S3 path to input data CSV.
            s3_output_path: S3 path for Clarify outputs.
            model_name: SageMaker model name (for batch explanations).
            endpoint_name: SageMaker endpoint name (for real-time explanations).
            region: AWS region.
        """
        self.role_arn = role_arn
        self.s3_data_input_path = s3_data_input_path
        self.s3_output_path = s3_output_path
        self.model_name = model_name
        self.endpoint_name = endpoint_name
        
        self._boto_session = boto3.Session(region_name=region)
        self._sm_session = Session(boto_session=self._boto_session)

    def get_data_config(
        self,
        label_column: str = "late_flag",
        headers: Optional[List[str]] = None,
        dataset_type: str = "text/csv",
    ) -> DataConfig:
        """
        Create DataConfig for Clarify processing.
        
        Args:
            label_column: Name of the target/label column.
            headers: Column headers (inferred if None).
            dataset_type: Input data format.
        
        Returns:
            Configured DataConfig object.
        """
        return DataConfig(
            s3_data_input_path=self.s3_data_input_path,
            s3_output_path=self.s3_output_path,
            label=label_column,
            headers=headers,
            dataset_type=dataset_type,
        )

    def get_bias_config(
        self,
        facet_name: str = "plant",
        facet_values_or_threshold: Optional[List[Any]] = None,
        label_values_or_threshold: List[int] = [1],
    ) -> BiasConfig:
        """
        Create BiasConfig for fairness analysis.
        
        For ERP delay risk, we can analyze bias across:
        - Plants (geographic/facility bias)
        - Customer segments
        - Order priority levels
        
        Args:
            facet_name: Column to analyze for bias.
            facet_values_or_threshold: Specific values to compare.
            label_values_or_threshold: Positive label values.
        
        Returns:
            Configured BiasConfig object.
        """
        return BiasConfig(
            label_values_or_threshold=label_values_or_threshold,
            facet_name=facet_name,
            facet_values_or_threshold=facet_values_or_threshold,
        )

    def get_model_config(
        self,
        instance_type: str = "ml.m5.large",
        instance_count: int = 1,
        accept_type: str = "text/csv",
        content_type: str = "text/csv",
    ) -> ModelConfig:
        """
        Create ModelConfig for model inference.
        
        Args:
            instance_type: Instance type for Clarify processing.
            instance_count: Number of instances.
            accept_type: Model output format.
            content_type: Model input format.
        
        Returns:
            Configured ModelConfig object.
        """
        if self.endpoint_name:
            return ModelConfig(
                model_name=self.model_name or self.endpoint_name,
                instance_type=instance_type,
                instance_count=instance_count,
                accept_type=accept_type,
                content_type=content_type,
                endpoint_name_prefix=self.endpoint_name,
            )
        elif self.model_name:
            return ModelConfig(
                model_name=self.model_name,
                instance_type=instance_type,
                instance_count=instance_count,
                accept_type=accept_type,
                content_type=content_type,
            )
        else:
            raise ValueError("Either model_name or endpoint_name required")

    def get_shap_config(
        self,
        baseline: Optional[List[List[float]]] = None,
        num_samples: int = 100,
        agg_method: str = "mean_abs",
        use_logit: bool = False,
        save_local_shap_values: bool = True,
    ) -> SHAPConfig:
        """
        Create SHAPConfig for feature attribution.
        
        Args:
            baseline: Baseline dataset for SHAP (auto-computed if None).
            num_samples: Number of samples for SHAP computation.
            agg_method: Aggregation method (mean_abs, median, mean_sq).
            use_logit: Use logit scale for probabilities.
            save_local_shap_values: Save per-sample SHAP values.
        
        Returns:
            Configured SHAPConfig object.
        """
        return SHAPConfig(
            baseline=baseline,
            num_samples=num_samples,
            agg_method=agg_method,
            use_logit=use_logit,
            save_local_shap_values=save_local_shap_values,
        )

    def get_predicted_label_config(
        self,
        probability_threshold: float = 0.5,
        label_headers: List[str] = ["late_probability"],
    ) -> ModelPredictedLabelConfig:
        """
        Create config for interpreting model predictions.
        
        Args:
            probability_threshold: Threshold for binary classification.
            label_headers: Headers in model output.
        
        Returns:
            Configured ModelPredictedLabelConfig object.
        """
        return ModelPredictedLabelConfig(
            probability_threshold=probability_threshold,
            label_headers=label_headers,
        )

    def get_full_config(
        self,
        facet_name: str = "plant",
        include_shap: bool = True,
    ) -> Dict[str, Any]:
        """
        Get complete Clarify configuration as a dictionary.
        
        Args:
            facet_name: Column for bias analysis.
            include_shap: Include SHAP configuration.
        
        Returns:
            Dictionary with all configuration objects.
        """
        config = {
            "data_config": self.get_data_config(),
            "bias_config": self.get_bias_config(facet_name=facet_name),
            "model_config": self.get_model_config() if self.model_name or self.endpoint_name else None,
            "predicted_label_config": self.get_predicted_label_config(),
        }
        
        if include_shap:
            config["shap_config"] = self.get_shap_config()
        
        return config

    def run_bias_analysis(
        self,
        facet_name: str = "plant",
        pre_training: bool = True,
        post_training: bool = True,
        instance_type: str = "ml.m5.xlarge",
        wait: bool = True,
    ) -> Dict[str, Any]:
        """
        Run Clarify bias analysis job.
        
        Args:
            facet_name: Column to analyze for bias.
            pre_training: Include pre-training bias metrics.
            post_training: Include post-training bias metrics.
            instance_type: Processing instance type.
            wait: Wait for job completion.
        
        Returns:
            Job metadata and results location.
        """
        from sagemaker.clarify import SageMakerClarifyProcessor
        
        clarify_processor = SageMakerClarifyProcessor(
            role=self.role_arn,
            instance_count=1,
            instance_type=instance_type,
            sagemaker_session=self._sm_session,
        )
        
        data_config = self.get_data_config()
        bias_config = self.get_bias_config(facet_name=facet_name)
        
        if post_training and (self.model_name or self.endpoint_name):
            model_config = self.get_model_config()
            predicted_label_config = self.get_predicted_label_config()
            
            clarify_processor.run_bias(
                data_config=data_config,
                bias_config=bias_config,
                model_config=model_config,
                model_predicted_label_config=predicted_label_config,
                pre_training_methods="all" if pre_training else None,
                post_training_methods="all",
                wait=wait,
            )
        else:
            clarify_processor.run_pre_training_bias(
                data_config=data_config,
                data_bias_config=bias_config,
                wait=wait,
            )
        
        return {
            "output_path": self.s3_output_path,
            "facet_analyzed": facet_name,
            "pre_training": pre_training,
            "post_training": post_training,
        }

    def run_explainability(
        self,
        instance_type: str = "ml.m5.xlarge",
        wait: bool = True,
    ) -> Dict[str, Any]:
        """
        Run Clarify SHAP explainability job.
        
        Args:
            instance_type: Processing instance type.
            wait: Wait for job completion.
        
        Returns:
            Job metadata and results location.
        """
        from sagemaker.clarify import SageMakerClarifyProcessor
        
        if not (self.model_name or self.endpoint_name):
            raise ValueError("Model name or endpoint required for explainability")
        
        clarify_processor = SageMakerClarifyProcessor(
            role=self.role_arn,
            instance_count=1,
            instance_type=instance_type,
            sagemaker_session=self._sm_session,
        )
        
        data_config = self.get_data_config()
        model_config = self.get_model_config()
        shap_config = self.get_shap_config()
        
        clarify_processor.run_explainability(
            data_config=data_config,
            model_config=model_config,
            explainability_config=shap_config,
            wait=wait,
        )
        
        return {
            "output_path": self.s3_output_path,
            "shap_baseline": "auto",
        }


def create_clarify_config_cli():
    """CLI for creating Clarify configuration."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Configure SageMaker Clarify")
    parser.add_argument("--role", required=True, help="SageMaker role ARN")
    parser.add_argument("--input-path", required=True, help="S3 input data path")
    parser.add_argument("--output-path", required=True, help="S3 output path")
    parser.add_argument("--model-name", help="SageMaker model name")
    parser.add_argument("--endpoint-name", help="SageMaker endpoint name")
    parser.add_argument("--facet", default="plant", help="Facet column for bias")
    parser.add_argument("--output-file", help="Output config JSON file")
    args = parser.parse_args()
    
    config = ClarifyConfiguration(
        role_arn=args.role,
        s3_data_input_path=args.input_path,
        s3_output_path=args.output_path,
        model_name=args.model_name,
        endpoint_name=args.endpoint_name,
    )
    
    full_config = config.get_full_config(facet_name=args.facet)
    
    config_dict = {
        "data_config": {
            "s3_data_input_path": args.input_path,
            "s3_output_path": args.output_path,
            "label": "late_flag",
        },
        "bias_config": {
            "facet_name": args.facet,
            "label_values_or_threshold": [1],
        },
        "shap_config": {
            "num_samples": 100,
            "agg_method": "mean_abs",
        },
    }
    
    if args.output_file:
        with open(args.output_file, "w") as f:
            json.dump(config_dict, f, indent=2)
        print(f"Config saved to {args.output_file}")
    else:
        print(json.dumps(config_dict, indent=2))


if __name__ == "__main__":
    create_clarify_config_cli()
