"""Offline feature queries from SageMaker Feature Store.

Provides Athena-based queries for historical feature data, used for
training data generation, feature analysis, and point-in-time joins.
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

import boto3
import pandas as pd

from features.feature_group import ERPFeatureGroup

logger = logging.getLogger(__name__)


class OfflineFeatureQuery:
    """
    Query historical features from SageMaker Feature Store offline store.
    
    Uses Athena to query the Glue Data Catalog table backing the offline
    store. Supports point-in-time joins for training data generation.
    """

    def __init__(
        self,
        feature_group_name: str = "erp-delay-risk-features",
        region: Optional[str] = None,
        athena_output_location: Optional[str] = None,
    ) -> None:
        """
        Initialize offline query client.
        
        Args:
            feature_group_name: Name of the Feature Group.
            region: AWS region.
            athena_output_location: S3 location for Athena query results.
        """
        self.feature_group_name = feature_group_name
        self._boto_session = boto3.Session(region_name=region)
        self._athena_client = self._boto_session.client("athena")
        self._s3_client = self._boto_session.client("s3")
        
        self.athena_output_location = athena_output_location
        
        self._feature_group = ERPFeatureGroup(
            feature_group_name=feature_group_name,
            region=region,
        )

    def query(
        self,
        sql: str,
        timeout_seconds: int = 300,
    ) -> pd.DataFrame:
        """
        Execute an Athena query and return results as DataFrame.
        
        Args:
            sql: SQL query string.
            timeout_seconds: Query timeout.
        
        Returns:
            Query results as a DataFrame.
        """
        logger.info("Executing Athena query...")
        
        response = self._athena_client.start_query_execution(
            QueryString=sql,
            QueryExecutionContext={
                "Database": self._feature_group.get_athena_database(),
            },
            ResultConfiguration={
                "OutputLocation": self.athena_output_location,
            },
        )
        
        query_execution_id = response["QueryExecutionId"]
        
        status = self._wait_for_query(query_execution_id, timeout_seconds)
        
        if status != "SUCCEEDED":
            raise RuntimeError(f"Query failed with status: {status}")
        
        return self._get_query_results(query_execution_id)

    def get_training_data(
        self,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        sample_fraction: float = 1.0,
        exclude_columns: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """
        Get training data from the offline store.
        
        Args:
            start_time: Start of time range filter.
            end_time: End of time range filter.
            sample_fraction: Fraction of data to sample (0-1).
            exclude_columns: Columns to exclude from results.
        
        Returns:
            Training data as a DataFrame.
        """
        table_name = self._feature_group.get_athena_table_name()
        
        columns = ERPFeatureGroup.get_feature_names(include_metadata=False)
        if exclude_columns:
            columns = [c for c in columns if c not in exclude_columns]
        
        column_list = ", ".join(columns)
        
        sql = f"""
        SELECT {column_list}
        FROM "{table_name}"
        WHERE is_deleted = false
        """
        
        if start_time:
            start_ts = start_time.timestamp()
            sql += f" AND event_time >= {start_ts}"
        
        if end_time:
            end_ts = end_time.timestamp()
            sql += f" AND event_time <= {end_ts}"
        
        if sample_fraction < 1.0:
            sql += f" AND rand() < {sample_fraction}"
        
        return self.query(sql)

    def get_latest_features(
        self,
        record_ids: Optional[List[str]] = None,
        limit: int = 10000,
    ) -> pd.DataFrame:
        """
        Get the latest version of features for each record.
        
        Uses a window function to get the most recent feature values.
        
        Args:
            record_ids: Optional list of specific record IDs.
            limit: Maximum number of records to return.
        
        Returns:
            DataFrame with latest features per record.
        """
        table_name = self._feature_group.get_athena_table_name()
        columns = ERPFeatureGroup.get_feature_names(include_metadata=True)
        column_list = ", ".join(columns)
        
        sql = f"""
        WITH ranked AS (
            SELECT {column_list},
                   ROW_NUMBER() OVER (
                       PARTITION BY record_id 
                       ORDER BY event_time DESC
                   ) as rn
            FROM "{table_name}"
            WHERE is_deleted = false
        """
        
        if record_ids:
            id_list = ", ".join(f"'{rid}'" for rid in record_ids)
            sql += f" AND record_id IN ({id_list})"
        
        sql += f"""
        )
        SELECT {column_list}
        FROM ranked
        WHERE rn = 1
        LIMIT {limit}
        """
        
        return self.query(sql)

    def point_in_time_join(
        self,
        entity_df: pd.DataFrame,
        entity_id_column: str = "order_id",
        timestamp_column: str = "event_timestamp",
        features: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """
        Perform a point-in-time join with entity data.
        
        For each entity row, retrieves the latest feature values
        as of that entity's timestamp. Prevents data leakage in training.
        
        Args:
            entity_df: DataFrame with entity IDs and timestamps.
            entity_id_column: Column containing entity identifiers.
            timestamp_column: Column containing event timestamps.
            features: Specific features to retrieve.
        
        Returns:
            Entity DataFrame joined with point-in-time features.
        """
        if features is None:
            features = ERPFeatureGroup.get_model_feature_names()
        
        results = []
        
        for _, row in entity_df.iterrows():
            entity_id = row[entity_id_column]
            event_time = row[timestamp_column]
            
            if isinstance(event_time, datetime):
                event_ts = event_time.timestamp()
            else:
                event_ts = float(event_time)
            
            feature_row = self._get_features_as_of(
                entity_id=entity_id,
                as_of_timestamp=event_ts,
                features=features,
            )
            
            if feature_row:
                merged_row = row.to_dict()
                merged_row.update(feature_row)
                results.append(merged_row)
        
        return pd.DataFrame(results)

    def _get_features_as_of(
        self,
        entity_id: str,
        as_of_timestamp: float,
        features: List[str],
    ) -> Optional[Dict[str, Any]]:
        """Get features as of a specific timestamp."""
        table_name = self._feature_group.get_athena_table_name()
        feature_list = ", ".join(features)
        
        sql = f"""
        SELECT {feature_list}
        FROM "{table_name}"
        WHERE order_id = '{entity_id}'
          AND event_time <= {as_of_timestamp}
          AND is_deleted = false
        ORDER BY event_time DESC
        LIMIT 1
        """
        
        result = self.query(sql)
        
        if len(result) > 0:
            return result.iloc[0].to_dict()
        return None

    def get_feature_statistics(self) -> pd.DataFrame:
        """
        Get summary statistics for all features.
        
        Returns:
            DataFrame with min, max, mean, stddev for numeric features.
        """
        table_name = self._feature_group.get_athena_table_name()
        
        numeric_features = [
            "order_priority", "order_qty", "current_available_qty",
            "historical_lead_time_days", "supplier_reliability_score",
            "num_open_orders_customer", "past_due_invoices_flag",
            "weekday_ordered", "month_ordered", "late_flag",
        ]
        
        stats_expressions = []
        for feature in numeric_features:
            stats_expressions.extend([
                f"MIN({feature}) as {feature}_min",
                f"MAX({feature}) as {feature}_max",
                f"AVG({feature}) as {feature}_mean",
                f"STDDEV({feature}) as {feature}_stddev",
                f"COUNT({feature}) as {feature}_count",
            ])
        
        stats_sql = ", ".join(stats_expressions)
        
        sql = f"""
        SELECT {stats_sql}
        FROM "{table_name}"
        WHERE is_deleted = false
        """
        
        return self.query(sql)

    def _wait_for_query(
        self,
        query_execution_id: str,
        timeout_seconds: int,
    ) -> str:
        """Wait for Athena query to complete."""
        start_time = time.time()
        
        while time.time() - start_time < timeout_seconds:
            response = self._athena_client.get_query_execution(
                QueryExecutionId=query_execution_id
            )
            status = response["QueryExecution"]["Status"]["State"]
            
            if status in ["SUCCEEDED", "FAILED", "CANCELLED"]:
                return status
            
            time.sleep(2)
        
        raise TimeoutError(f"Query timed out after {timeout_seconds}s")

    def _get_query_results(self, query_execution_id: str) -> pd.DataFrame:
        """Retrieve query results from Athena."""
        paginator = self._athena_client.get_paginator("get_query_results")
        
        rows = []
        columns = None
        
        for page in paginator.paginate(QueryExecutionId=query_execution_id):
            result_set = page["ResultSet"]
            
            if columns is None:
                columns = [
                    col["Label"] for col in result_set["ResultSetMetadata"]["ColumnInfo"]
                ]
            
            for row in result_set["Rows"][1 if len(rows) == 0 else 0:]:
                row_data = [field.get("VarCharValue", "") for field in row["Data"]]
                rows.append(row_data)
        
        return pd.DataFrame(rows, columns=columns)


def offline_query_cli():
    """CLI entry point for offline queries."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Query offline Feature Store")
    parser.add_argument("--feature-group", default="erp-delay-risk-features")
    parser.add_argument("--output-location", required=True, help="S3 URI for results")
    parser.add_argument("--region", default=None)
    parser.add_argument("--query", help="Custom SQL query")
    parser.add_argument("--training-data", action="store_true", help="Get training data")
    parser.add_argument("--limit", type=int, default=1000)
    args = parser.parse_args()
    
    query_client = OfflineFeatureQuery(
        feature_group_name=args.feature_group,
        region=args.region,
        athena_output_location=args.output_location,
    )
    
    if args.query:
        df = query_client.query(args.query)
    elif args.training_data:
        df = query_client.get_training_data()
    else:
        df = query_client.get_latest_features(limit=args.limit)
    
    print(f"Retrieved {len(df)} rows")
    print(df.head())


if __name__ == "__main__":
    offline_query_cli()
