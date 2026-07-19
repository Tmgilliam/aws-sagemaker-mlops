"""SageMaker Feature Group definition for ERP delay risk features.

Defines the feature schema and creates the Feature Group in SageMaker Feature Store.
Provides both online (low-latency lookup) and offline (training data) stores.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

import boto3
from sagemaker.feature_store.feature_definition import (
    FeatureDefinition,
    FeatureTypeEnum,
)
from sagemaker.feature_store.feature_group import FeatureGroup
from sagemaker.session import Session

logger = logging.getLogger(__name__)

ERP_FEATURE_DEFINITIONS = [
    {"name": "order_id", "type": FeatureTypeEnum.STRING},
    {"name": "record_id", "type": FeatureTypeEnum.STRING},
    {"name": "event_time", "type": FeatureTypeEnum.FRACTIONAL},
    {"name": "order_priority", "type": FeatureTypeEnum.INTEGRAL},
    {"name": "order_qty", "type": FeatureTypeEnum.INTEGRAL},
    {"name": "current_available_qty", "type": FeatureTypeEnum.INTEGRAL},
    {"name": "historical_lead_time_days", "type": FeatureTypeEnum.FRACTIONAL},
    {"name": "supplier_reliability_score", "type": FeatureTypeEnum.FRACTIONAL},
    {"name": "num_open_orders_customer", "type": FeatureTypeEnum.INTEGRAL},
    {"name": "past_due_invoices_flag", "type": FeatureTypeEnum.INTEGRAL},
    {"name": "weekday_ordered", "type": FeatureTypeEnum.INTEGRAL},
    {"name": "month_ordered", "type": FeatureTypeEnum.INTEGRAL},
    {"name": "customer_id_encoded", "type": FeatureTypeEnum.INTEGRAL},
    {"name": "item_id_encoded", "type": FeatureTypeEnum.INTEGRAL},
    {"name": "plant_encoded", "type": FeatureTypeEnum.INTEGRAL},
    {"name": "late_flag", "type": FeatureTypeEnum.INTEGRAL},
]

RECORD_IDENTIFIER = "record_id"
EVENT_TIME_FEATURE = "event_time"


class ERPFeatureGroup:
    """
    Manages SageMaker Feature Group for ERP delay risk features.
    
    Creates and configures both online and offline stores for training-serving
    consistency. The online store provides low-latency feature lookup for
    real-time inference; the offline store provides historical features for
    training via Athena queries.
    """

    def __init__(
        self,
        feature_group_name: str = "erp-delay-risk-features",
        role_arn: str = None,
        s3_uri: str = None,
        region: Optional[str] = None,
        enable_online_store: bool = True,
        enable_offline_store: bool = True,
    ) -> None:
        """
        Initialize Feature Group manager.
        
        Args:
            feature_group_name: Name for the Feature Group.
            role_arn: SageMaker execution role ARN.
            s3_uri: S3 URI for offline store data.
            region: AWS region.
            enable_online_store: Enable online store for real-time lookup.
            enable_offline_store: Enable offline store for training.
        """
        self.feature_group_name = feature_group_name
        self.role_arn = role_arn
        self.s3_uri = s3_uri
        self.enable_online_store = enable_online_store
        self.enable_offline_store = enable_offline_store
        
        self._boto_session = boto3.Session(region_name=region)
        self._sm_session = Session(boto_session=self._boto_session)
        self._sm_client = self._boto_session.client("sagemaker")
        
        self._feature_group = None

    def create_feature_group(
        self,
        description: str = "ERP order features for delay risk prediction",
        tags: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        """
        Create the Feature Group in SageMaker Feature Store.
        
        Args:
            description: Description for the Feature Group.
            tags: Optional tags for the Feature Group.
        
        Returns:
            Feature Group creation response metadata.
        """
        logger.info("Creating Feature Group: %s", self.feature_group_name)
        
        feature_definitions = [
            FeatureDefinition(feature_name=fd["name"], feature_type=fd["type"])
            for fd in ERP_FEATURE_DEFINITIONS
        ]
        
        self._feature_group = FeatureGroup(
            name=self.feature_group_name,
            sagemaker_session=self._sm_session,
            feature_definitions=feature_definitions,
        )
        
        create_kwargs = {
            "s3_uri": self.s3_uri,
            "record_identifier_name": RECORD_IDENTIFIER,
            "event_time_feature_name": EVENT_TIME_FEATURE,
            "role_arn": self.role_arn,
            "enable_online_store": self.enable_online_store,
            "description": description,
        }
        
        if not self.enable_offline_store:
            create_kwargs["disable_glue_table_creation"] = True
        
        if tags:
            create_kwargs["tags"] = tags
        
        response = self._feature_group.create(**create_kwargs)
        
        logger.info("Feature Group created: %s", response)
        return {
            "feature_group_name": self.feature_group_name,
            "feature_group_arn": response,
            "online_store_enabled": self.enable_online_store,
            "offline_store_enabled": self.enable_offline_store,
            "s3_uri": self.s3_uri,
        }

    def wait_for_feature_group_creation(self, timeout: int = 600) -> str:
        """
        Wait for Feature Group to be created.
        
        Args:
            timeout: Maximum seconds to wait.
        
        Returns:
            Feature Group status.
        """
        import time
        
        start_time = time.time()
        while time.time() - start_time < timeout:
            status = self.describe_feature_group()["FeatureGroupStatus"]
            logger.info("Feature Group status: %s", status)
            
            if status == "Created":
                return status
            elif status == "CreateFailed":
                raise RuntimeError(f"Feature Group creation failed: {status}")
            
            time.sleep(10)
        
        raise TimeoutError(f"Feature Group creation timed out after {timeout}s")

    def describe_feature_group(self) -> Dict[str, Any]:
        """Get Feature Group details."""
        return self._sm_client.describe_feature_group(
            FeatureGroupName=self.feature_group_name
        )

    def delete_feature_group(self) -> None:
        """Delete the Feature Group."""
        logger.warning("Deleting Feature Group: %s", self.feature_group_name)
        self._sm_client.delete_feature_group(
            FeatureGroupName=self.feature_group_name
        )

    def get_feature_definitions(self) -> List[Dict[str, str]]:
        """Return feature definitions as a list of dicts."""
        return [
            {"name": fd["name"], "type": fd["type"].value}
            for fd in ERP_FEATURE_DEFINITIONS
        ]

    def get_athena_table_name(self) -> str:
        """Get the Athena table name for offline store queries."""
        response = self.describe_feature_group()
        offline_config = response.get("OfflineStoreConfig", {})
        data_catalog = offline_config.get("DataCatalogConfig", {})
        return data_catalog.get("TableName", f"{self.feature_group_name}")

    def get_athena_database(self) -> str:
        """Get the Athena database name for offline store queries."""
        response = self.describe_feature_group()
        offline_config = response.get("OfflineStoreConfig", {})
        data_catalog = offline_config.get("DataCatalogConfig", {})
        return data_catalog.get("Database", "sagemaker_featurestore")

    @staticmethod
    def get_feature_names(include_metadata: bool = False) -> List[str]:
        """
        Get list of feature names.
        
        Args:
            include_metadata: Include record_id and event_time.
        
        Returns:
            List of feature names.
        """
        names = [fd["name"] for fd in ERP_FEATURE_DEFINITIONS]
        if not include_metadata:
            names = [n for n in names if n not in [RECORD_IDENTIFIER, EVENT_TIME_FEATURE]]
        return names

    @staticmethod
    def get_model_feature_names() -> List[str]:
        """Get feature names used for model training (excludes target and IDs)."""
        excluded = {"order_id", "record_id", "event_time", "late_flag"}
        return [
            fd["name"] for fd in ERP_FEATURE_DEFINITIONS
            if fd["name"] not in excluded
        ]


def create_feature_group_cli():
    """CLI entry point for Feature Group creation."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Create ERP Feature Group")
    parser.add_argument("--name", default="erp-delay-risk-features")
    parser.add_argument("--role", required=True, help="SageMaker execution role ARN")
    parser.add_argument("--s3-uri", required=True, help="S3 URI for offline store")
    parser.add_argument("--region", default=None)
    parser.add_argument("--no-online", action="store_true", help="Disable online store")
    parser.add_argument("--no-offline", action="store_true", help="Disable offline store")
    args = parser.parse_args()
    
    fg = ERPFeatureGroup(
        feature_group_name=args.name,
        role_arn=args.role,
        s3_uri=args.s3_uri,
        region=args.region,
        enable_online_store=not args.no_online,
        enable_offline_store=not args.no_offline,
    )
    
    result = fg.create_feature_group()
    print(json.dumps(result, indent=2))
    
    print("Waiting for Feature Group creation...")
    status = fg.wait_for_feature_group_creation()
    print(f"Feature Group status: {status}")


if __name__ == "__main__":
    create_feature_group_cli()
