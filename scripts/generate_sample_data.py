"""Generate synthetic ERP order data for pipeline testing and demos.

Creates realistic manufacturing/distribution ERP features for delay risk
prediction. Data characteristics match real-world ERP systems while ensuring
no proprietary information is included.
"""

from __future__ import annotations

import argparse
import random
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


PLANTS = ["P001", "P002", "P003", "P004", "P005"]
CUSTOMERS = [f"CUST{i:04d}" for i in range(1, 201)]
ITEMS = [f"ITEM{i:05d}" for i in range(1, 501)]

SUPPLIER_RELIABILITY_PROFILES = {
    "high": (0.85, 0.10),
    "medium": (0.70, 0.15),
    "low": (0.50, 0.20),
}

LEAD_TIME_PROFILES = {
    "fast": (5, 2),
    "standard": (14, 5),
    "slow": (30, 10),
}


def generate_order_id(index: int, date: datetime) -> str:
    """Generate ERP-style order ID."""
    return f"SO{date.strftime('%Y%m%d')}{index:06d}"


def assign_supplier_profile(item_id: str) -> str:
    """Assign supplier reliability profile based on item hash."""
    hash_val = hash(item_id) % 100
    if hash_val < 20:
        return "low"
    elif hash_val < 50:
        return "medium"
    return "high"


def assign_lead_time_profile(item_id: str, plant: str) -> str:
    """Assign lead time profile based on item and plant."""
    combined_hash = hash(f"{item_id}{plant}") % 100
    if combined_hash < 25:
        return "slow"
    elif combined_hash < 60:
        return "standard"
    return "fast"


def compute_late_flag(
    order_priority: int,
    order_qty: int,
    current_available_qty: int,
    historical_lead_time_days: float,
    supplier_reliability_score: float,
    num_open_orders_customer: int,
    past_due_invoices_flag: int,
    noise_factor: float = 0.15,
) -> int:
    """
    Compute delay risk label using domain logic.
    
    The logic mirrors real ERP delay risk drivers:
    - Low inventory coverage increases risk
    - Poor supplier reliability increases risk
    - High customer backlog increases risk
    - AR issues correlate with operational issues
    - Long lead times increase variance
    """
    risk_score = 0.0
    
    coverage_ratio = current_available_qty / max(order_qty, 1)
    if coverage_ratio < 0.5:
        risk_score += 0.3
    elif coverage_ratio < 1.0:
        risk_score += 0.15
    
    if supplier_reliability_score < 0.6:
        risk_score += 0.25
    elif supplier_reliability_score < 0.75:
        risk_score += 0.1
    
    if num_open_orders_customer > 10:
        risk_score += 0.15
    elif num_open_orders_customer > 5:
        risk_score += 0.05
    
    if past_due_invoices_flag == 1:
        risk_score += 0.1
    
    if historical_lead_time_days > 20:
        risk_score += 0.1
    
    if order_priority >= 3:
        risk_score -= 0.1
    
    noise = np.random.normal(0, noise_factor)
    final_score = risk_score + noise
    
    return 1 if final_score > 0.35 else 0


def generate_erp_features(
    n_rows: int = 5000,
    start_date: Optional[datetime] = None,
    end_date: Optional[datetime] = None,
    late_rate_target: float = 0.25,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate synthetic ERP order features for delay risk modeling.
    
    Args:
        n_rows: Number of orders to generate.
        start_date: Start of order date range.
        end_date: End of order date range.
        late_rate_target: Approximate target late rate (will vary with noise).
        seed: Random seed for reproducibility.
    
    Returns:
        DataFrame with ERP features and late_flag target.
    """
    np.random.seed(seed)
    random.seed(seed)
    
    if start_date is None:
        start_date = datetime(2025, 1, 1)
    if end_date is None:
        end_date = datetime(2026, 6, 30)
    
    date_range = (end_date - start_date).days
    
    records = []
    for i in range(n_rows):
        order_date = start_date + timedelta(days=random.randint(0, date_range))
        
        plant = random.choice(PLANTS)
        customer_id = random.choice(CUSTOMERS)
        item_id = random.choice(ITEMS)
        
        supplier_profile = assign_supplier_profile(item_id)
        lead_time_profile = assign_lead_time_profile(item_id, plant)
        
        rel_mean, rel_std = SUPPLIER_RELIABILITY_PROFILES[supplier_profile]
        supplier_reliability_score = np.clip(
            np.random.normal(rel_mean, rel_std), 0.1, 1.0
        )
        
        lt_mean, lt_std = LEAD_TIME_PROFILES[lead_time_profile]
        historical_lead_time_days = max(1, np.random.normal(lt_mean, lt_std))
        
        order_qty = max(1, int(np.random.lognormal(mean=3.5, sigma=1.0)))
        
        coverage_factor = np.random.beta(2, 3)
        current_available_qty = int(order_qty * coverage_factor * 1.5)
        
        num_open_orders_customer = max(0, int(np.random.exponential(scale=4)))
        
        past_due_invoices_flag = 1 if random.random() < 0.15 else 0
        
        order_priority = random.choices([1, 2, 3, 4, 5], weights=[0.3, 0.35, 0.2, 0.1, 0.05])[0]
        
        weekday_ordered = order_date.weekday()
        month_ordered = order_date.month
        
        late_flag = compute_late_flag(
            order_priority=order_priority,
            order_qty=order_qty,
            current_available_qty=current_available_qty,
            historical_lead_time_days=historical_lead_time_days,
            supplier_reliability_score=supplier_reliability_score,
            num_open_orders_customer=num_open_orders_customer,
            past_due_invoices_flag=past_due_invoices_flag,
        )
        
        records.append({
            "order_id": generate_order_id(i, order_date),
            "order_date": order_date.strftime("%Y-%m-%d"),
            "plant": plant,
            "customer_id": customer_id,
            "item_id": item_id,
            "order_priority": order_priority,
            "order_qty": order_qty,
            "current_available_qty": current_available_qty,
            "historical_lead_time_days": round(historical_lead_time_days, 1),
            "supplier_reliability_score": round(supplier_reliability_score, 3),
            "num_open_orders_customer": num_open_orders_customer,
            "past_due_invoices_flag": past_due_invoices_flag,
            "weekday_ordered": weekday_ordered,
            "month_ordered": month_ordered,
            "late_flag": late_flag,
        })
    
    df = pd.DataFrame(records)
    
    actual_late_rate = df["late_flag"].mean()
    print(f"Generated {n_rows} orders with {actual_late_rate:.1%} late rate")
    
    return df


def generate_drift_data(
    n_rows: int = 1000,
    drift_type: str = "lead_time",
    seed: int = 99,
) -> pd.DataFrame:
    """
    Generate data with intentional drift for monitoring demos.
    
    Args:
        n_rows: Number of orders to generate.
        drift_type: Type of drift to simulate (lead_time, supplier, inventory).
        seed: Random seed.
    
    Returns:
        DataFrame with drifted features.
    """
    np.random.seed(seed)
    random.seed(seed)
    
    base_df = generate_erp_features(n_rows=n_rows, seed=seed)
    
    if drift_type == "lead_time":
        base_df["historical_lead_time_days"] = base_df["historical_lead_time_days"] * 1.8 + 10
        print("Applied lead time drift: +80% increase + 10 day shift")
    
    elif drift_type == "supplier":
        base_df["supplier_reliability_score"] = base_df["supplier_reliability_score"] * 0.7
        print("Applied supplier reliability drift: -30% decrease")
    
    elif drift_type == "inventory":
        base_df["current_available_qty"] = (base_df["current_available_qty"] * 0.4).astype(int)
        print("Applied inventory drift: -60% decrease in coverage")
    
    elif drift_type == "combined":
        base_df["historical_lead_time_days"] = base_df["historical_lead_time_days"] * 1.5
        base_df["supplier_reliability_score"] = base_df["supplier_reliability_score"] * 0.8
        print("Applied combined drift: lead time +50%, supplier -20%")
    
    return base_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic ERP data")
    parser.add_argument("--output", type=str, default="data/erp_features.csv")
    parser.add_argument("--rows", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--drift",
        type=str,
        choices=["none", "lead_time", "supplier", "inventory", "combined"],
        default="none",
        help="Type of drift to apply for monitoring demos",
    )
    parser.add_argument("--drift-output", type=str, default="data/erp_features_drift.csv")
    args = parser.parse_args()
    
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    df = generate_erp_features(n_rows=args.rows, seed=args.seed)
    df.to_csv(output_path, index=False)
    print(f"Saved {len(df)} rows to {output_path}")
    
    if args.drift != "none":
        drift_df = generate_drift_data(
            n_rows=args.rows // 5,
            drift_type=args.drift,
            seed=args.seed + 1000,
        )
        drift_path = Path(args.drift_output)
        drift_df.to_csv(drift_path, index=False)
        print(f"Saved {len(drift_df)} drift rows to {drift_path}")


if __name__ == "__main__":
    main()
