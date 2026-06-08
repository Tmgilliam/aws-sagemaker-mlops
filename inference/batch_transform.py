"""SageMaker Batch Transform — nightly ERP order scoring."""

from __future__ import annotations

import argparse
import json
from typing import Optional

import boto3
import sagemaker
from sagemaker.transformer import Transformer


def run_batch_transform(
    model_name: str,
    input_s3_uri: str,
    output_s3_uri: str,
    instance_type: str = "ml.m5.large",
    instance_count: int = 1,
    content_type: str = "text/csv",
    accept: str = "application/json",
    region: Optional[str] = None,
) -> dict:
    """
    Launch a Batch Transform job for ERP delay risk scoring.

    Equivalent to Vertex AI Batch Prediction and Azure ML Batch Endpoint.
    """
    session = sagemaker.Session(boto_session=boto3.Session(region_name=region))
    transformer = Transformer(
        model_name=model_name,
        instance_count=instance_count,
        instance_type=instance_type,
        output_path=output_s3_uri,
        strategy="MultiRecord",
        max_payload=6,
        sagemaker_session=session,
    )
    transformer.transform(
        data=input_s3_uri,
        content_type=content_type,
        accept=accept,
        split_type="Line",
        wait=False,
    )
    return {
        "transform_job_name": transformer._transform_job_name,
        "input_s3_uri": input_s3_uri,
        "output_s3_uri": output_s3_uri,
        "model_name": model_name,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run ERP batch scoring")
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--input", required=True, help="S3 URI to open orders CSV")
    parser.add_argument("--output", required=True, help="S3 URI prefix for predictions")
    parser.add_argument("--instance-type", default="ml.m5.large")
    parser.add_argument("--region", default=None)
    args = parser.parse_args()

    result = run_batch_transform(
        model_name=args.model_name,
        input_s3_uri=args.input,
        output_s3_uri=args.output,
        instance_type=args.instance_type,
        region=args.region,
    )
    print(json.dumps(result, indent=2))
