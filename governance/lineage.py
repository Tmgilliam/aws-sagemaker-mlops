"""Model lineage tracking for ERP delay risk MLOps.

Tracks the complete lineage from data sources through training to deployment,
enabling reproducibility and audit compliance.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import Any, Dict, List, Optional

import boto3

logger = logging.getLogger(__name__)


class ModelLineageTracker:
    """
    Tracks model lineage using SageMaker ML Lineage.
    
    Records:
    - Data sources and transformations
    - Training job parameters and metrics
    - Model artifacts and versions
    - Deployment endpoints
    """

    def __init__(
        self,
        project_name: str = "erp-delay-risk",
        region: Optional[str] = None,
    ) -> None:
        """
        Initialize lineage tracker.
        
        Args:
            project_name: Project name for lineage context.
            region: AWS region.
        """
        self.project_name = project_name
        self._boto_session = boto3.Session(region_name=region)
        self._sm_client = self._boto_session.client("sagemaker")

    def register_data_source(
        self,
        source_name: str,
        s3_uri: str,
        source_type: str = "S3",
        properties: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """
        Register a data source artifact.
        
        Args:
            source_name: Name for the data source.
            s3_uri: S3 URI of the data.
            source_type: Type of source (S3, Feature Store, etc.).
            properties: Additional properties.
        
        Returns:
            Created artifact metadata.
        """
        artifact_name = f"{self.project_name}-data-{source_name}"
        
        props = properties or {}
        props.update({
            "source_type": source_type,
            "registered_at": datetime.utcnow().isoformat(),
        })
        
        try:
            response = self._sm_client.create_artifact(
                ArtifactName=artifact_name,
                Source={
                    "SourceUri": s3_uri,
                    "SourceTypes": [{"SourceIdType": "S3ETag"}],
                },
                ArtifactType="DataSet",
                Properties={k: str(v) for k, v in props.items()},
            )
            
            logger.info("Registered data source: %s", artifact_name)
            return {
                "artifact_arn": response["ArtifactArn"],
                "artifact_name": artifact_name,
                "s3_uri": s3_uri,
            }
        except self._sm_client.exceptions.ResourceInUse:
            logger.info("Data source already registered: %s", artifact_name)
            return {"artifact_name": artifact_name, "s3_uri": s3_uri, "status": "exists"}

    def register_model_artifact(
        self,
        model_name: str,
        s3_uri: str,
        training_job_arn: Optional[str] = None,
        metrics: Optional[Dict[str, float]] = None,
        hyperparameters: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Register a model artifact.
        
        Args:
            model_name: Name for the model.
            s3_uri: S3 URI of model artifacts.
            training_job_arn: ARN of training job that created model.
            metrics: Model evaluation metrics.
            hyperparameters: Training hyperparameters.
        
        Returns:
            Created artifact metadata.
        """
        artifact_name = f"{self.project_name}-model-{model_name}"
        
        props = {
            "registered_at": datetime.utcnow().isoformat(),
        }
        
        if training_job_arn:
            props["training_job_arn"] = training_job_arn
        
        if metrics:
            for k, v in metrics.items():
                props[f"metric_{k}"] = str(v)
        
        if hyperparameters:
            for k, v in hyperparameters.items():
                props[f"hp_{k}"] = str(v)
        
        try:
            response = self._sm_client.create_artifact(
                ArtifactName=artifact_name,
                Source={
                    "SourceUri": s3_uri,
                    "SourceTypes": [{"SourceIdType": "S3ETag"}],
                },
                ArtifactType="Model",
                Properties={k: str(v)[:256] for k, v in props.items()},
            )
            
            logger.info("Registered model artifact: %s", artifact_name)
            return {
                "artifact_arn": response["ArtifactArn"],
                "artifact_name": artifact_name,
                "s3_uri": s3_uri,
            }
        except self._sm_client.exceptions.ResourceInUse:
            logger.info("Model artifact already registered: %s", artifact_name)
            return {"artifact_name": artifact_name, "s3_uri": s3_uri, "status": "exists"}

    def create_lineage_association(
        self,
        source_arn: str,
        destination_arn: str,
        association_type: str = "ContributedTo",
    ) -> Dict[str, Any]:
        """
        Create association between lineage entities.
        
        Args:
            source_arn: ARN of source artifact/context.
            destination_arn: ARN of destination artifact/context.
            association_type: Type of association.
        
        Returns:
            Association metadata.
        """
        try:
            response = self._sm_client.add_association(
                SourceArn=source_arn,
                DestinationArn=destination_arn,
                AssociationType=association_type,
            )
            
            logger.info("Created association: %s -> %s", source_arn, destination_arn)
            return {
                "source_arn": response["SourceArn"],
                "destination_arn": response["DestinationArn"],
                "association_type": association_type,
            }
        except Exception as e:
            logger.error("Failed to create association: %s", e)
            return {"error": str(e)}

    def get_model_lineage(
        self,
        model_artifact_arn: str,
        direction: str = "Ascendants",
        max_depth: int = 10,
    ) -> Dict[str, Any]:
        """
        Query lineage for a model artifact.
        
        Args:
            model_artifact_arn: ARN of the model artifact.
            direction: Query direction (Ascendants or Descendants).
            max_depth: Maximum depth to traverse.
        
        Returns:
            Lineage graph information.
        """
        try:
            response = self._sm_client.query_lineage(
                StartArns=[model_artifact_arn],
                Direction=direction,
                MaxDepth=max_depth,
                IncludeEdges=True,
            )
            
            vertices = response.get("Vertices", [])
            edges = response.get("Edges", [])
            
            return {
                "model_artifact_arn": model_artifact_arn,
                "vertices": [
                    {
                        "arn": v["Arn"],
                        "type": v.get("Type"),
                        "lineage_type": v.get("LineageType"),
                    }
                    for v in vertices
                ],
                "edges": [
                    {
                        "source_arn": e["SourceArn"],
                        "destination_arn": e["DestinationArn"],
                        "association_type": e.get("AssociationType"),
                    }
                    for e in edges
                ],
                "total_vertices": len(vertices),
                "total_edges": len(edges),
            }
        except Exception as e:
            logger.error("Failed to query lineage: %s", e)
            return {"error": str(e)}

    def get_training_job_lineage(
        self,
        training_job_name: str,
    ) -> Dict[str, Any]:
        """
        Get lineage context for a training job.
        
        Args:
            training_job_name: Name of the training job.
        
        Returns:
            Training job lineage information.
        """
        try:
            response = self._sm_client.describe_training_job(
                TrainingJobName=training_job_name
            )
            
            return {
                "training_job_name": training_job_name,
                "training_job_arn": response["TrainingJobArn"],
                "model_artifacts": response.get("ModelArtifacts", {}).get("S3ModelArtifacts"),
                "input_data_config": [
                    {
                        "channel_name": c["ChannelName"],
                        "s3_uri": c["DataSource"]["S3DataSource"]["S3Uri"],
                    }
                    for c in response.get("InputDataConfig", [])
                ],
                "hyperparameters": response.get("HyperParameters", {}),
                "final_metrics": [
                    {"name": m["MetricName"], "value": m["Value"]}
                    for m in response.get("FinalMetricDataList", [])
                ],
                "training_start_time": response.get("TrainingStartTime"),
                "training_end_time": response.get("TrainingEndTime"),
            }
        except Exception as e:
            logger.error("Failed to get training job lineage: %s", e)
            return {"error": str(e)}

    def get_pipeline_lineage(
        self,
        pipeline_execution_arn: str,
    ) -> Dict[str, Any]:
        """
        Get lineage for a pipeline execution.
        
        Args:
            pipeline_execution_arn: ARN of the pipeline execution.
        
        Returns:
            Pipeline execution lineage information.
        """
        try:
            response = self._sm_client.describe_pipeline_execution(
                PipelineExecutionArn=pipeline_execution_arn
            )
            
            steps_response = self._sm_client.list_pipeline_execution_steps(
                PipelineExecutionArn=pipeline_execution_arn
            )
            
            steps = []
            for step in steps_response.get("PipelineExecutionSteps", []):
                step_info = {
                    "step_name": step["StepName"],
                    "step_type": step.get("StepType"),
                    "step_status": step.get("StepStatus"),
                    "start_time": step.get("StartTime"),
                    "end_time": step.get("EndTime"),
                }
                
                if "Metadata" in step:
                    if "TrainingJob" in step["Metadata"]:
                        step_info["training_job_arn"] = step["Metadata"]["TrainingJob"]["Arn"]
                    if "ProcessingJob" in step["Metadata"]:
                        step_info["processing_job_arn"] = step["Metadata"]["ProcessingJob"]["Arn"]
                    if "Model" in step["Metadata"]:
                        step_info["model_arn"] = step["Metadata"]["Model"]["Arn"]
                
                steps.append(step_info)
            
            return {
                "pipeline_execution_arn": pipeline_execution_arn,
                "pipeline_name": response.get("PipelineArn", "").split("/")[-1],
                "execution_status": response.get("PipelineExecutionStatus"),
                "creation_time": response.get("CreationTime"),
                "steps": steps,
            }
        except Exception as e:
            logger.error("Failed to get pipeline lineage: %s", e)
            return {"error": str(e)}

    def generate_lineage_report(
        self,
        model_package_arn: str,
    ) -> Dict[str, Any]:
        """
        Generate a comprehensive lineage report for a model package.
        
        Args:
            model_package_arn: ARN of the model package.
        
        Returns:
            Complete lineage report.
        """
        try:
            mp_response = self._sm_client.describe_model_package(
                ModelPackageName=model_package_arn
            )
            
            report = {
                "report_generated_at": datetime.utcnow().isoformat(),
                "model_package": {
                    "arn": model_package_arn,
                    "model_package_group": mp_response.get("ModelPackageGroupName"),
                    "version": mp_response.get("ModelPackageVersion"),
                    "approval_status": mp_response.get("ModelApprovalStatus"),
                    "creation_time": mp_response.get("CreationTime"),
                },
                "model_artifacts": [],
                "training_data": [],
                "metrics": {},
            }
            
            containers = mp_response.get("InferenceSpecification", {}).get("Containers", [])
            for container in containers:
                report["model_artifacts"].append({
                    "image": container.get("Image"),
                    "model_data_url": container.get("ModelDataUrl"),
                })
            
            metrics = mp_response.get("ModelMetrics", {})
            if metrics:
                model_stats = metrics.get("ModelQuality", {}).get("Statistics", {})
                if model_stats:
                    report["metrics"]["model_quality"] = model_stats.get("S3Uri")
            
            return report
            
        except Exception as e:
            logger.error("Failed to generate lineage report: %s", e)
            return {"error": str(e)}


def lineage_cli():
    """CLI for lineage operations."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Model lineage tracking")
    parser.add_argument("--action", choices=["register-data", "register-model", "query", "report"])
    parser.add_argument("--name", help="Resource name")
    parser.add_argument("--s3-uri", help="S3 URI")
    parser.add_argument("--arn", help="Resource ARN for queries")
    parser.add_argument("--region", default=None)
    args = parser.parse_args()
    
    tracker = ModelLineageTracker(region=args.region)
    
    if args.action == "register-data":
        result = tracker.register_data_source(args.name, args.s3_uri)
    elif args.action == "register-model":
        result = tracker.register_model_artifact(args.name, args.s3_uri)
    elif args.action == "query":
        result = tracker.get_model_lineage(args.arn)
    elif args.action == "report":
        result = tracker.generate_lineage_report(args.arn)
    else:
        result = {"error": "Unknown action"}
    
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    lineage_cli()
