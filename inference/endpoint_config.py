"""SageMaker real-time endpoint configuration — ERP delay risk serving."""

from __future__ import annotations

import json
from typing import Optional

import boto3
import sagemaker
from sagemaker.model import Model

from monitoring.data_quality_monitor import DataQualityMonitor

SKLEARN_FRAMEWORK_VERSION = "1.2-1"
PY_VERSION = "py3"


def deploy_endpoint(
    model_data_s3_uri: str,
    role_arn: str,
    endpoint_name: str = "erp-delay-risk-endpoint",
    instance_type: str = "ml.m5.large",
    initial_instance_count: int = 1,
    enable_data_capture: bool = True,
    region: Optional[str] = None,
) -> dict:
    """
    Deploy or update a SageMaker real-time endpoint with optional data capture.

    Data capture feeds SageMaker Model Monitor for drift detection.
    """
    session = sagemaker.Session(boto_session=boto3.Session(region_name=region))
    image_uri = sagemaker.image_uris.retrieve(
        framework="sklearn",
        region=session.boto_region_name,
        version=SKLEARN_FRAMEWORK_VERSION,
        py_version=PY_VERSION,
        instance_type=instance_type,
    )

    model = Model(
        image_uri=image_uri,
        model_data=model_data_s3_uri,
        role=role_arn,
        entry_point="inference/inference.py",
        framework_version=SKLEARN_FRAMEWORK_VERSION,
        py_version=PY_VERSION,
        sagemaker_session=session,
    )

    deploy_kwargs = {
        "instance_type": instance_type,
        "initial_instance_count": initial_instance_count,
        "endpoint_name": endpoint_name,
        "wait": True,
    }

    if enable_data_capture:
        monitor = DataQualityMonitor(role_arn=role_arn, region=region)
        deploy_kwargs["data_capture_config"] = monitor.build_data_capture_config()

    predictor = model.deploy(**deploy_kwargs)
    return {
        "endpoint_name": endpoint_name,
        "instance_type": instance_type,
        "model_data_s3_uri": model_data_s3_uri,
        "data_capture_enabled": enable_data_capture,
        "predictor": predictor.endpoint_name,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Deploy ERP delay risk endpoint")
    parser.add_argument("--model-data", required=True, help="S3 URI to model.tar.gz")
    parser.add_argument("--role", required=True)
    parser.add_argument("--endpoint-name", default="erp-delay-risk-endpoint")
    parser.add_argument("--instance-type", default="ml.m5.large")
    parser.add_argument("--region", default=None)
    args = parser.parse_args()

    result = deploy_endpoint(
        model_data_s3_uri=args.model_data,
        role_arn=args.role,
        endpoint_name=args.endpoint_name,
        instance_type=args.instance_type,
        region=args.region,
    )
    print(json.dumps({k: v for k, v in result.items() if k != "predictor"}, indent=2))
