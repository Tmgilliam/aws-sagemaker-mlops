"""Online feature lookup from SageMaker Feature Store.

Provides low-latency feature retrieval for real-time inference,
fetching features from the online store by record ID.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional, Union

import boto3
import pandas as pd

from features.feature_group import ERPFeatureGroup, RECORD_IDENTIFIER

logger = logging.getLogger(__name__)


class OnlineFeatureLookup:
    """
    Low-latency feature lookup from SageMaker Feature Store online store.
    
    Used at inference time to retrieve the latest feature values for
    orders being scored. Typical latency: single-digit milliseconds.
    """

    def __init__(
        self,
        feature_group_name: str = "erp-delay-risk-features",
        region: Optional[str] = None,
    ) -> None:
        """
        Initialize online feature lookup client.
        
        Args:
            feature_group_name: Name of the Feature Group.
            region: AWS region.
        """
        self.feature_group_name = feature_group_name
        self._boto_session = boto3.Session(region_name=region)
        self._featurestore_runtime = self._boto_session.client(
            "sagemaker-featurestore-runtime"
        )
        self._model_features = ERPFeatureGroup.get_model_feature_names()

    def get_record(
        self,
        record_id: str,
        feature_names: Optional[List[str]] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Get a single record from the online store.
        
        Args:
            record_id: The record identifier.
            feature_names: Specific features to retrieve (all if None).
        
        Returns:
            Feature record as a dictionary, or None if not found.
        """
        try:
            kwargs = {
                "FeatureGroupName": self.feature_group_name,
                "RecordIdentifierValueAsString": record_id,
            }
            
            if feature_names:
                kwargs["FeatureNames"] = feature_names
            
            response = self._featurestore_runtime.get_record(**kwargs)
            
            record = {}
            for feature in response.get("Record", []):
                name = feature["FeatureName"]
                value = feature["ValueAsString"]
                record[name] = self._parse_value(name, value)
            
            return record
            
        except self._featurestore_runtime.exceptions.ResourceNotFound:
            logger.warning("Record not found: %s", record_id)
            return None

    def batch_get_records(
        self,
        record_ids: List[str],
        feature_names: Optional[List[str]] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """
        Get multiple records from the online store in a single call.
        
        Args:
            record_ids: List of record identifiers.
            feature_names: Specific features to retrieve.
        
        Returns:
            Dictionary mapping record_id to feature values.
        """
        if not record_ids:
            return {}
        
        identifiers = [
            {
                "FeatureGroupName": self.feature_group_name,
                "RecordIdentifiersValueAsString": record_ids,
            }
        ]
        
        if feature_names:
            identifiers[0]["FeatureNames"] = feature_names
        
        response = self._featurestore_runtime.batch_get_record(
            Identifiers=identifiers
        )
        
        results = {}
        for record_response in response.get("Records", []):
            record = {}
            record_id = None
            
            for feature in record_response.get("Record", []):
                name = feature["FeatureName"]
                value = feature["ValueAsString"]
                record[name] = self._parse_value(name, value)
                
                if name == RECORD_IDENTIFIER:
                    record_id = value
            
            if record_id:
                results[record_id] = record
        
        errors = response.get("Errors", [])
        if errors:
            logger.warning("Batch get errors: %s", errors)
        
        return results

    def get_features_for_inference(
        self,
        record_ids: Union[str, List[str]],
    ) -> pd.DataFrame:
        """
        Get model features for inference, formatted as a DataFrame.
        
        Args:
            record_ids: Single record ID or list of record IDs.
        
        Returns:
            DataFrame with features in model-expected order.
        """
        if isinstance(record_ids, str):
            record_ids = [record_ids]
        
        records = self.batch_get_records(
            record_ids=record_ids,
            feature_names=self._model_features,
        )
        
        if not records:
            logger.warning("No records found for inference")
            return pd.DataFrame(columns=self._model_features)
        
        rows = []
        for record_id in record_ids:
            if record_id in records:
                rows.append(records[record_id])
            else:
                logger.warning("Missing record in batch: %s", record_id)
        
        df = pd.DataFrame(rows)
        
        for col in self._model_features:
            if col not in df.columns:
                df[col] = 0
        
        return df[self._model_features]

    def enrich_order_payload(
        self,
        order_payload: Dict[str, Any],
        record_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Enrich an order payload with features from the store.
        
        Useful when the incoming inference request has partial data
        and needs to be enriched with historical features.
        
        Args:
            order_payload: Incoming order data.
            record_id: Optional record ID (derived from order_id if not provided).
        
        Returns:
            Enriched order payload with all features.
        """
        if record_id is None:
            order_id = order_payload.get("order_id", "")
            from features.ingest_features import FeatureIngestion
            record_id = FeatureIngestion._generate_record_id({"order_id": order_id})
        
        stored_features = self.get_record(record_id)
        
        if stored_features:
            enriched = stored_features.copy()
            enriched.update(order_payload)
            return enriched
        
        return order_payload

    def _parse_value(self, feature_name: str, value_string: str) -> Any:
        """Parse string value to appropriate type based on feature definition."""
        from features.feature_group import ERP_FEATURE_DEFINITIONS
        
        feature_def = next(
            (fd for fd in ERP_FEATURE_DEFINITIONS if fd["name"] == feature_name),
            None
        )
        
        if feature_def is None:
            return value_string
        
        feature_type = feature_def["type"].value
        
        try:
            if feature_type == "Integral":
                return int(float(value_string))
            elif feature_type == "Fractional":
                return float(value_string)
            else:
                return value_string
        except (ValueError, TypeError):
            return value_string

    def check_online_store_health(self) -> Dict[str, Any]:
        """
        Check if the online store is accessible and responding.
        
        Returns:
            Health check result.
        """
        try:
            self._featurestore_runtime.get_record(
                FeatureGroupName=self.feature_group_name,
                RecordIdentifierValueAsString="health-check-probe",
            )
            return {"status": "healthy", "feature_group": self.feature_group_name}
        except self._featurestore_runtime.exceptions.ResourceNotFound:
            return {"status": "healthy", "feature_group": self.feature_group_name}
        except Exception as e:
            return {
                "status": "unhealthy",
                "feature_group": self.feature_group_name,
                "error": str(e),
            }


def feature_lookup_cli():
    """CLI entry point for feature lookup."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Look up features from online store")
    parser.add_argument("--record-id", required=True, help="Record ID to look up")
    parser.add_argument("--feature-group", default="erp-delay-risk-features")
    parser.add_argument("--region", default=None)
    parser.add_argument("--features", nargs="+", help="Specific features to retrieve")
    args = parser.parse_args()
    
    lookup = OnlineFeatureLookup(
        feature_group_name=args.feature_group,
        region=args.region,
    )
    
    record = lookup.get_record(
        record_id=args.record_id,
        feature_names=args.features,
    )
    
    if record:
        print(json.dumps(record, indent=2, default=str))
    else:
        print(f"Record not found: {args.record_id}")


if __name__ == "__main__":
    feature_lookup_cli()
