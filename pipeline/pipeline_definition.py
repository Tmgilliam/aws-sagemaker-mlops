"""SageMaker Pipeline definition — ERP delay risk MLOps workflow.

Capstone of the multi-cloud ML platform trilogy. Same use case as
ERP AI Delay Risk (GCP/Azure); AWS-native orchestration via SageMaker Pipelines.
"""

from __future__ import annotations

import json
from typing import Optional

import boto3
import sagemaker
from sagemaker.inputs import TrainingInput
from sagemaker.model import Model
from sagemaker.model_metrics import MetricsSource, ModelMetrics
from sagemaker.processing import ProcessingInput, ProcessingOutput
from sagemaker.sklearn import SKLearn
from sagemaker.sklearn.processing import SKLearnProcessor
from sagemaker.workflow.condition_step import ConditionStep
from sagemaker.workflow.conditions import ConditionGreaterThanOrEqualTo
from sagemaker.workflow.functions import JsonGet
from sagemaker.workflow.parameters import (
    ParameterFloat,
    ParameterInteger,
    ParameterString,
)
from sagemaker.workflow.fail_step import FailStep
from sagemaker.workflow.functions import Join
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.pipeline_context import LocalPipelineSession, PipelineSession
from sagemaker.workflow.properties import PropertyFile
from sagemaker.workflow.step_collections import RegisterModel
from sagemaker.workflow.steps import ProcessingStep, TrainingStep


BASE_DIR = "pipeline"
PREPROCESSING_SCRIPT = f"{BASE_DIR}/preprocessing.py"
TRAINING_SCRIPT = f"{BASE_DIR}/training.py"
EVALUATION_SCRIPT = f"{BASE_DIR}/evaluation.py"

SKLEARN_FRAMEWORK_VERSION = "1.2-1"
PY_VERSION = "py3"
MODEL_PACKAGE_GROUP = "erp-delay-risk-models"


def get_session(region: Optional[str] = None, local: bool = False) -> PipelineSession:
    """Return a SageMaker pipeline session for the target region."""
    boto_session = boto3.Session(region_name=region)
    if local:
        sagemaker_session = LocalPipelineSession(boto_session=boto_session)
    else:
        sagemaker_session = PipelineSession(boto_session=boto_session)
    return sagemaker_session


def get_pipeline(
    role: str,
    default_bucket: str,
    pipeline_name: str = "erp-delay-risk-pipeline",
    region: Optional[str] = None,
    local: bool = False,
) -> Pipeline:
    """
    Instantiate the ERP delay risk SageMaker Pipeline.

    Steps:
        1. ProcessingStep — preprocessing and validation
        2. TrainingStep — RandomForest training
        3. ProcessingStep — evaluation metrics
        4. ConditionStep — F1 threshold gate
        5. RegisterModel — Model Registry with PendingManualApproval
    """
    sagemaker_session = get_session(region=region, local=local)

    processing_instance_type = ParameterString(
        name="ProcessingInstanceType",
        default_value="ml.m5.large",
    )
    training_instance_type = ParameterString(
        name="TrainingInstanceType",
        default_value="ml.m5.large",
    )
    f1_threshold = ParameterFloat(
        name="F1Threshold",
        default_value=0.75,
    )
    n_estimators = ParameterInteger(
        name="NEstimators",
        default_value=100,
    )
    max_depth = ParameterInteger(
        name="MaxDepth",
        default_value=10,
    )

    raw_data_s3 = f"s3://{default_bucket}/raw-data/erp_features.csv"
    processed_prefix = f"s3://{default_bucket}/processed-data"
    model_prefix = f"s3://{default_bucket}/model-artifacts"
    evaluation_prefix = f"s3://{default_bucket}/model-artifacts/evaluation"

    sklearn_processor = SKLearnProcessor(
        framework_version=SKLEARN_FRAMEWORK_VERSION,
        py_version=PY_VERSION,
        instance_type=processing_instance_type,
        instance_count=1,
        base_job_name="erp-delay-risk-preprocess",
        role=role,
        sagemaker_session=sagemaker_session,
    )

    preprocessing_step = ProcessingStep(
        name="PreprocessERPFeatures",
        processor=sklearn_processor,
        code=PREPROCESSING_SCRIPT,
        inputs=[
            ProcessingInput(
                source=raw_data_s3,
                destination="/opt/ml/processing/input/raw",
                input_name="raw-data",
            )
        ],
        outputs=[
            ProcessingOutput(
                output_name="train",
                source="/opt/ml/processing/output/train",
                destination=f"{processed_prefix}/train",
            ),
            ProcessingOutput(
                output_name="test",
                source="/opt/ml/processing/output/test",
                destination=f"{processed_prefix}/test",
            ),
            ProcessingOutput(
                output_name="report",
                source="/opt/ml/processing/output/report",
                destination=f"{processed_prefix}/reports",
            ),
        ],
        job_arguments=[
            "--input-data",
            "/opt/ml/processing/input/raw",
            "--output-train",
            "/opt/ml/processing/output/train",
            "--output-test",
            "/opt/ml/processing/output/test",
            "--output-report",
            "/opt/ml/processing/output/report",
        ],
    )

    sklearn_estimator = SKLearn(
        entry_point=TRAINING_SCRIPT,
        framework_version=SKLEARN_FRAMEWORK_VERSION,
        py_version=PY_VERSION,
        instance_type=training_instance_type,
        instance_count=1,
        output_path=model_prefix,
        base_job_name="erp-delay-risk-train",
        role=role,
        sagemaker_session=sagemaker_session,
        hyperparameters={
            "n-estimators": n_estimators,
            "max-depth": max_depth,
        },
    )

    training_step = TrainingStep(
        name="TrainDelayRiskModel",
        estimator=sklearn_estimator,
        inputs={
            "train": TrainingInput(
                s3_data=preprocessing_step.properties.ProcessingOutputConfig.Outputs[
                    "train"
                ].S3Output.S3Uri,
                content_type="text/csv",
            )
        },
    )

    evaluation_processor = SKLearnProcessor(
        framework_version=SKLEARN_FRAMEWORK_VERSION,
        py_version=PY_VERSION,
        instance_type=processing_instance_type,
        instance_count=1,
        base_job_name="erp-delay-risk-evaluate",
        role=role,
        sagemaker_session=sagemaker_session,
    )

    evaluation_report = PropertyFile(
        name="EvaluationReport",
        output_name="evaluation",
        path="evaluation.json",
    )

    evaluation_step = ProcessingStep(
        name="EvaluateDelayRiskModel",
        processor=evaluation_processor,
        code=EVALUATION_SCRIPT,
        inputs=[
            ProcessingInput(
                source=training_step.properties.ModelArtifacts.S3ModelArtifacts,
                destination="/opt/ml/processing/input/model",
                input_name="model",
            ),
            ProcessingInput(
                source=preprocessing_step.properties.ProcessingOutputConfig.Outputs[
                    "test"
                ].S3Output.S3Uri,
                destination="/opt/ml/processing/input/test",
                input_name="test",
            ),
        ],
        outputs=[
            ProcessingOutput(
                output_name="evaluation",
                source="/opt/ml/processing/output",
                destination=evaluation_prefix,
            ),
        ],
        job_arguments=[
            "--output-dir",
            "/opt/ml/processing/output",
        ],
        property_files=[evaluation_report],
    )

    model_metrics = ModelMetrics(
        model_statistics=MetricsSource(
            s3_uri=Join(
                on="/",
                values=[
                    evaluation_step.properties.ProcessingOutputConfig.Outputs[
                        "evaluation"
                    ].S3Output.S3Uri,
                    "evaluation.json",
                ],
            ),
            content_type="application/json",
        )
    )

    model = Model(
        image_uri=sagemaker.image_uris.retrieve(
            framework="sklearn",
            region=sagemaker_session.boto_region_name,
            version=SKLEARN_FRAMEWORK_VERSION,
            py_version=PY_VERSION,
            instance_type=training_instance_type,
        ),
        model_data=training_step.properties.ModelArtifacts.S3ModelArtifacts,
        role=role,
        sagemaker_session=sagemaker_session,
        entry_point=f"{BASE_DIR}/../inference/inference.py",
        framework_version=SKLEARN_FRAMEWORK_VERSION,
        py_version=PY_VERSION,
    )

    register_step = RegisterModel(
        name="RegisterDelayRiskModel",
        model=model,
        content_types=["text/csv"],
        response_types=["application/json"],
        inference_instances=["ml.m5.large", "ml.m5.xlarge"],
        transform_instances=["ml.m5.large"],
        model_package_group_name=MODEL_PACKAGE_GROUP,
        approval_status="PendingManualApproval",
        model_metrics=model_metrics,
    )

    f1_score = JsonGet(
        step_name=evaluation_step.name,
        property_file=evaluation_report,
        json_path="f1_score",
    )

    f1_condition = ConditionGreaterThanOrEqualTo(
        left=f1_score,
        right=f1_threshold,
    )

    fail_step = FailStep(
        name="FailLowF1Score",
        error_message=Join(
            on=" ",
            values=[
                "Model F1",
                f1_score,
                "below threshold",
                f1_threshold,
                "— review feature drift or retrain with updated ERP extract.",
            ],
        ),
    )

    condition_step = ConditionStep(
        name="CheckF1Threshold",
        conditions=[f1_condition],
        if_steps=[register_step],
        else_steps=[fail_step],
    )

    pipeline = Pipeline(
        name=pipeline_name,
        parameters=[
            processing_instance_type,
            training_instance_type,
            f1_threshold,
            n_estimators,
            max_depth,
        ],
        steps=[
            preprocessing_step,
            training_step,
            evaluation_step,
            condition_step,
        ],
        sagemaker_session=sagemaker_session,
    )

    return pipeline


def upsert_pipeline(
    role: str,
    default_bucket: str,
    region: Optional[str] = None,
    pipeline_name: str = "erp-delay-risk-pipeline",
) -> dict:
    """Create or update the pipeline in SageMaker and return metadata."""
    pipeline = get_pipeline(
        role=role,
        default_bucket=default_bucket,
        pipeline_name=pipeline_name,
        region=region,
    )
    response = pipeline.upsert(role_arn=role)
    return {
        "pipeline_arn": response["PipelineArn"],
        "pipeline_name": pipeline_name,
        "model_package_group": MODEL_PACKAGE_GROUP,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Upsert ERP delay risk pipeline")
    parser.add_argument("--role", required=True, help="SageMaker execution role ARN")
    parser.add_argument("--bucket", required=True, help="Default S3 bucket name")
    parser.add_argument("--region", default=None, help="AWS region")
    parser.add_argument("--pipeline-name", default="erp-delay-risk-pipeline")
    args = parser.parse_args()

    result = upsert_pipeline(
        role=args.role,
        default_bucket=args.bucket,
        region=args.region,
        pipeline_name=args.pipeline_name,
    )
    print(json.dumps(result, indent=2))
