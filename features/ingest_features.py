"""Feature ingestion into SageMaker Feature Store.

Ingests ERP order features from CSV/DataFrame into the Feature Store,
supporting both batch and streaming ingestion patterns.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Union

import boto3
import pandas as pd
from sagemaker.feature_store.feature_group import FeatureGroup
from sagemaker.session import Session

from features.feature_group import (
    ERP_FEATURE_DEFINITIONS,
    EVENT_TIME_FEATURE,
    RECORD_IDENTIFIER,
)

logger = logging.getLogger(__name__)


class FeatureIngestion:
    """
    Ingests ERP features into SageMaker Feature Store.
    
    Supports:
    - Batch ingestion from CSV/DataFrame
    - Single record ingestion for real-time updates
    - Automatic record ID generation
    - Event time handling
    """

    def __init__(
        self,
        feature_group_name: str = "erp-delay-risk-features",
        region: Optional[str] = None,
    ) -> None:
        """
        Initialize Feature Ingestion client.
        
        Args:
            feature_group_name: Name of the target Feature Group.
            region: AWS region.
        """
        self.feature_group_name = feature_group_name
        self._boto_session = boto3.Session(region_name=region)
        self._sm_session = Session(boto_session=self._boto_session)
        self._feature_group = FeatureGroup(
            name=feature_group_name,
            sagemaker_session=self._sm_session,
        )
        self._featurestore_runtime = self._boto_session.client(
            "sagemaker-featurestore-runtime"
        )

    def ingest_dataframe(
        self,
        df: pd.DataFrame,
        max_workers: int = 4,
        wait: bool = True,
    ) -> Dict[str, Any]:
        """
        Ingest a DataFrame into the Feature Store.
        
        Args:
            df: DataFrame with ERP features.
            max_workers: Number of parallel workers for ingestion.
            wait: Wait for ingestion to complete.
        
        Returns:
            Ingestion result metadata.
        """
        logger.info("Preparing %d records for ingestion", len(df))
        
        prepared_df = self._prepare_dataframe(df)
        
        logger.info("Starting batch ingestion with %d workers", max_workers)
        ingestion_manager = self._feature_group.ingest(
            data_frame=prepared_df,
            max_workers=max_workers,
            wait=wait,
        )
        
        if wait:
            failed_rows = ingestion_manager.failed_rows
            if failed_rows:
                logger.warning("Failed to ingest %d rows", len(failed_rows))
            
            return {
                "total_records": len(prepared_df),
                "failed_records": len(failed_rows),
                "success_rate": 1 - (len(failed_rows) / len(prepared_df)),
                "feature_group": self.feature_group_name,
            }
        
        return {
            "total_records": len(prepared_df),
            "status": "ingestion_started",
            "feature_group": self.feature_group_name,
        }

    def ingest_csv(
        self,
        csv_path: str,
        max_workers: int = 4,
        wait: bool = True,
    ) -> Dict[str, Any]:
        """
        Ingest features from a CSV file.
        
        Args:
            csv_path: Path to CSV file.
            max_workers: Number of parallel workers.
            wait: Wait for ingestion to complete.
        
        Returns:
            Ingestion result metadata.
        """
        logger.info("Loading CSV from %s", csv_path)
        df = pd.read_csv(csv_path)
        return self.ingest_dataframe(df, max_workers=max_workers, wait=wait)

    def put_record(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """
        Ingest a single record into the Feature Store.
        
        Used for real-time feature updates (e.g., when new ERP data arrives).
        
        Args:
            record: Feature record as a dictionary.
        
        Returns:
            PutRecord response.
        """
        prepared_record = self._prepare_record(record)
        
        feature_record = [
            {"FeatureName": k, "ValueAsString": str(v)}
            for k, v in prepared_record.items()
        ]
        
        response = self._featurestore_runtime.put_record(
            FeatureGroupName=self.feature_group_name,
            Record=feature_record,
        )
        
        return {
            "record_id": prepared_record[RECORD_IDENTIFIER],
            "response_metadata": response.get("ResponseMetadata", {}),
        }

    def _prepare_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Prepare DataFrame for Feature Store ingestion."""
        prepared = df.copy()
        
        if RECORD_IDENTIFIER not in prepared.columns:
            prepared[RECORD_IDENTIFIER] = prepared.apply(
                lambda row: self._generate_record_id(row), axis=1
            )
        
        if EVENT_TIME_FEATURE not in prepared.columns:
            prepared[EVENT_TIME_FEATURE] = time.time()
        
        prepared = self._encode_categoricals(prepared)
        
        expected_features = {fd["name"] for fd in ERP_FEATURE_DEFINITIONS}
        for feature in expected_features:
            if feature not in prepared.columns:
                logger.warning("Missing feature: %s, filling with 0", feature)
                prepared[feature] = 0
        
        prepared = prepared[[fd["name"] for fd in ERP_FEATURE_DEFINITIONS]]
        
        for fd in ERP_FEATURE_DEFINITIONS:
            col = fd["name"]
            if fd["type"].value == "Integral":
                prepared[col] = prepared[col].fillna(0).astype(int)
            elif fd["type"].value == "Fractional":
                prepared[col] = prepared[col].fillna(0.0).astype(float)
            else:
                prepared[col] = prepared[col].fillna("").astype(str)
        
        return prepared

    def _prepare_record(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """Prepare a single record for ingestion."""
        prepared = record.copy()
        
        if RECORD_IDENTIFIER not in prepared:
            prepared[RECORD_IDENTIFIER] = self._generate_record_id(prepared)
        
        if EVENT_TIME_FEATURE not in prepared:
            prepared[EVENT_TIME_FEATURE] = time.time()
        
        for cat_col in ["customer_id", "item_id", "plant"]:
            if cat_col in prepared:
                encoded_col = f"{cat_col}_encoded"
                if encoded_col not in prepared:
                    prepared[encoded_col] = hash(str(prepared[cat_col])) % 100000
        
        return prepared

    def _encode_categoricals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Encode categorical columns for Feature Store."""
        encoded = df.copy()
        
        categorical_mappings = [
            ("customer_id", "customer_id_encoded"),
            ("item_id", "item_id_encoded"),
            ("plant", "plant_encoded"),
        ]
        
        for source_col, target_col in categorical_mappings:
            if source_col in encoded.columns:
                if target_col not in encoded.columns:
                    encoded[target_col] = encoded[source_col].apply(
                        lambda x: hash(str(x)) % 100000
                    )
        
        return encoded

    @staticmethod
    def _generate_record_id(record: Union[Dict, pd.Series]) -> str:
        """Generate a unique record ID based on order_id and timestamp."""
        if isinstance(record, pd.Series):
            record = record.to_dict()
        
        order_id = record.get("order_id", "unknown")
        timestamp = record.get("order_date", datetime.now().isoformat())
        
        unique_string = f"{order_id}_{timestamp}"
        return hashlib.md5(unique_string.encode()).hexdigest()[:16]


def ingest_features_cli():
    """CLI entry point for feature ingestion."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Ingest features into Feature Store")
    parser.add_argument("--csv", required=True, help="Path to CSV file")
    parser.add_argument("--feature-group", default="erp-delay-risk-features")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--region", default=None)
    args = parser.parse_args()
    
    ingestion = FeatureIngestion(
        feature_group_name=args.feature_group,
        region=args.region,
    )
    
    result = ingestion.ingest_csv(
        csv_path=args.csv,
        max_workers=args.workers,
        wait=True,
    )
    
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    ingest_features_cli()
