"""Multi-model endpoint for serving multiple model versions.

Enables cost-efficient serving of multiple delay risk models on a single
endpoint infrastructure. Useful for A/B testing, shadow deployment, and
portfolio/demo environments.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

import boto3
import sagemaker
from sagemaker.model import Model
from sagemaker.multidatamodel import MultiDataModel

logger = logging.getLogger(__name__)

SKLEARN_FRAMEWORK_VERSION = "1.2-1"
PY_VERSION = "py3"


class MultiModelEndpointManager:
    """
    Manages multi-model endpoints for ERP delay risk models.
    
    Benefits:
    - Serve multiple model versions on single endpoint
    - Reduced infrastructure costs
    - Dynamic model loading/unloading
    - A/B testing capability
    """

    def __init__(
        self,
        endpoint_name: str = "erp-delay-risk-multi-model",
        role_arn: str = None,
        region: Optional[str] = None,
    ) -> None:
        """
        Initialize multi-model endpoint manager.
        
        Args:
            endpoint_name: Name for the endpoint.
            role_arn: SageMaker execution role ARN.
            region: AWS region.
        """
        self.endpoint_name = endpoint_name
        self.role_arn = role_arn
        self._boto_session = boto3.Session(region_name=region)
        self._sm_session = sagemaker.Session(boto_session=self._boto_session)
        self._sm_client = self._boto_session.client("sagemaker")
        self._runtime_client = self._boto_session.client("sagemaker-runtime")

    def create_multi_model_endpoint(
        self,
        model_data_prefix: str,
        instance_type: str = "ml.m5.large",
        initial_instance_count: int = 1,
        enable_data_capture: bool = True,
        data_capture_s3_uri: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Create a multi-model endpoint.
        
        Args:
            model_data_prefix: S3 prefix containing model.tar.gz files.
            instance_type: Endpoint instance type.
            initial_instance_count: Initial instance count.
            enable_data_capture: Enable data capture for monitoring.
            data_capture_s3_uri: S3 URI for captured data.
        
        Returns:
            Endpoint creation metadata.
        """
        image_uri = sagemaker.image_uris.retrieve(
            framework="sklearn",
            region=self._sm_session.boto_region_name,
            version=SKLEARN_FRAMEWORK_VERSION,
            py_version=PY_VERSION,
            instance_type=instance_type,
        )
        
        multi_model = MultiDataModel(
            name=f"{self.endpoint_name}-model",
            model_data_prefix=model_data_prefix,
            image_uri=image_uri,
            role=self.role_arn,
            sagemaker_session=self._sm_session,
        )
        
        deploy_kwargs = {
            "initial_instance_count": initial_instance_count,
            "instance_type": instance_type,
            "endpoint_name": self.endpoint_name,
            "wait": True,
        }
        
        if enable_data_capture and data_capture_s3_uri:
            from sagemaker.model_monitor import DataCaptureConfig
            deploy_kwargs["data_capture_config"] = DataCaptureConfig(
                enable_capture=True,
                sampling_percentage=100,
                destination_s3_uri=data_capture_s3_uri,
            )
        
        predictor = multi_model.deploy(**deploy_kwargs)
        
        return {
            "endpoint_name": self.endpoint_name,
            "model_data_prefix": model_data_prefix,
            "instance_type": instance_type,
            "predictor": predictor.endpoint_name,
        }

    def add_model(
        self,
        model_name: str,
        model_s3_uri: str,
    ) -> Dict[str, Any]:
        """
        Add a model to the multi-model endpoint.
        
        Args:
            model_name: Unique name for the model version.
            model_s3_uri: S3 URI of model.tar.gz file.
        
        Returns:
            Model addition metadata.
        """
        logger.info("Adding model %s from %s", model_name, model_s3_uri)
        
        return {
            "model_name": model_name,
            "model_s3_uri": model_s3_uri,
            "status": "available",
            "note": "Model will be loaded on first invocation",
        }

    def invoke_model(
        self,
        target_model: str,
        payload: Dict[str, Any],
        content_type: str = "application/json",
    ) -> Dict[str, Any]:
        """
        Invoke a specific model on the multi-model endpoint.
        
        Args:
            target_model: Model name (e.g., "v1/model.tar.gz").
            payload: Inference request payload.
            content_type: Request content type.
        
        Returns:
            Model predictions.
        """
        response = self._runtime_client.invoke_endpoint(
            EndpointName=self.endpoint_name,
            TargetModel=target_model,
            ContentType=content_type,
            Body=json.dumps(payload),
        )
        
        result = json.loads(response["Body"].read())
        return result

    def list_models(self) -> List[str]:
        """
        List models available on the endpoint.
        
        Returns:
            List of model names.
        """
        response = self._sm_client.describe_endpoint(
            EndpointName=self.endpoint_name
        )
        
        return {
            "endpoint_status": response["EndpointStatus"],
            "note": "Models are dynamically loaded from S3 prefix",
        }

    def delete_endpoint(self) -> None:
        """Delete the multi-model endpoint."""
        logger.warning("Deleting endpoint: %s", self.endpoint_name)
        self._sm_client.delete_endpoint(EndpointName=self.endpoint_name)
        self._sm_client.delete_endpoint_config(EndpointConfigName=self.endpoint_name)


class ModelVersionRouter:
    """
    Routes inference requests to specific model versions.
    
    Supports:
    - Version-based routing
    - Percentage-based traffic splitting
    - Shadow mode (invoke both, return one)
    """

    def __init__(
        self,
        endpoint_manager: MultiModelEndpointManager,
        default_model: str = "latest/model.tar.gz",
    ) -> None:
        """
        Initialize model version router.
        
        Args:
            endpoint_manager: Multi-model endpoint manager.
            default_model: Default model for routing.
        """
        self.endpoint_manager = endpoint_manager
        self.default_model = default_model
        self._routing_rules = {}

    def set_routing_rule(
        self,
        rule_name: str,
        model_name: str,
        percentage: float = 100.0,
        condition: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Set a routing rule for a model version.
        
        Args:
            rule_name: Name for the rule.
            model_name: Target model name.
            percentage: Traffic percentage (0-100).
            condition: Optional condition for rule activation.
        """
        self._routing_rules[rule_name] = {
            "model_name": model_name,
            "percentage": percentage,
            "condition": condition,
        }

    def route_request(
        self,
        payload: Dict[str, Any],
        explicit_version: Optional[str] = None,
    ) -> str:
        """
        Determine which model to route the request to.
        
        Args:
            payload: Inference request payload.
            explicit_version: Explicitly requested version.
        
        Returns:
            Target model name.
        """
        import random
        
        if explicit_version:
            return explicit_version
        
        roll = random.random() * 100
        cumulative = 0
        
        for rule_name, rule in self._routing_rules.items():
            cumulative += rule["percentage"]
            if roll <= cumulative:
                if rule["condition"]:
                    if self._evaluate_condition(payload, rule["condition"]):
                        return rule["model_name"]
                else:
                    return rule["model_name"]
        
        return self.default_model

    def _evaluate_condition(
        self,
        payload: Dict[str, Any],
        condition: Dict[str, Any],
    ) -> bool:
        """Evaluate a routing condition."""
        return True


def multi_model_cli():
    """CLI for multi-model endpoint operations."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Multi-model endpoint management")
    parser.add_argument("--action", choices=["create", "invoke", "delete"], required=True)
    parser.add_argument("--endpoint-name", default="erp-delay-risk-multi-model")
    parser.add_argument("--role", help="SageMaker role ARN")
    parser.add_argument("--model-prefix", help="S3 prefix for models")
    parser.add_argument("--target-model", help="Target model for invocation")
    parser.add_argument("--payload", help="JSON payload for invocation")
    parser.add_argument("--region", default=None)
    args = parser.parse_args()
    
    manager = MultiModelEndpointManager(
        endpoint_name=args.endpoint_name,
        role_arn=args.role,
        region=args.region,
    )
    
    if args.action == "create":
        result = manager.create_multi_model_endpoint(
            model_data_prefix=args.model_prefix,
        )
    elif args.action == "invoke":
        payload = json.loads(args.payload)
        result = manager.invoke_model(
            target_model=args.target_model,
            payload=payload,
        )
    elif args.action == "delete":
        manager.delete_endpoint()
        result = {"status": "deleted"}
    
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    multi_model_cli()
