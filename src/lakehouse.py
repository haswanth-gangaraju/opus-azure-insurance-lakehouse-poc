"""
lakehouse.py — Azure Data Lakehouse (Bronze/Silver/Gold) architecture for insurance data.

Demonstrates:
- Medallion architecture (Bronze → Silver → Gold)
- ETL pipeline with ADF-style watermark incremental loading
- Data quality validation (Great Expectations style)
- Synapse Analytics DDL patterns (simulated)
- Insurance domain: policies, claims, premiums
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------

class LayerType(Enum):
    BRONZE = "bronze"
    SILVER = "silver"
    GOLD = "gold"


class IngestStatus(Enum):
    SUCCESS = "success"
    PARTIAL = "partial"
    FAILED = "failed"


class DataQualityRule(Enum):
    NOT_NULL = "not_null"
    UNIQUE = "unique"
    RANGE = "range"
    REGEX = "regex"
    REFERENTIAL = "referential"


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Record:
    record_id: str
    source: str
    payload: Dict[str, Any]
    ingested_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    checksum: str = field(default="")

    def __post_init__(self) -> None:
        if not self.record_id:
            raise ValueError("record_id must be non-empty")
        if not self.source:
            raise ValueError("source must be non-empty")
        if self.checksum == "":
            self.checksum = self._compute_checksum()

    def _compute_checksum(self) -> str:
        content = str(sorted(self.payload.items()))
        return hashlib.md5(content.encode()).hexdigest()


@dataclass
class WatermarkState:
    table_name: str
    last_watermark: str  # ISO datetime string
    records_processed: int = 0

    def update(self, new_watermark: str, count: int) -> None:
        self.last_watermark = new_watermark
        self.records_processed += count


@dataclass
class DQResult:
    rule: DataQualityRule
    column: str
    passed: bool
    failed_count: int
    total_count: int
    message: str

    def pass_rate(self) -> float:
        if self.total_count == 0:
            return 1.0
        return (self.total_count - self.failed_count) / self.total_count


# ---------------------------------------------------------------------------
# Bronze Layer — raw ingestion
# ---------------------------------------------------------------------------

class BronzeLayer:
    """Raw ingestion layer: append-only, schema-on-read."""

    def __init__(self) -> None:
        self._records: List[Record] = []
        self._watermarks: Dict[str, WatermarkState] = {}

    def ingest(self, source: str, records: List[Dict[str, Any]], watermark_col: str = "updated_at") -> Tuple[int, str]:
        """Ingest raw records. Returns (count_ingested, new_watermark)."""
        if not records:
            return 0, ""

        ingested = 0
        latest_wm = ""
        wm_state = self._watermarks.get(source)
        last_wm = wm_state.last_watermark if wm_state else ""

        for raw in records:
            wm_val = str(raw.get(watermark_col, ""))
            if last_wm and wm_val <= last_wm:
                continue  # already ingested
            rec = Record(
                record_id=str(raw.get("id", hashlib.md5(str(raw).encode()).hexdigest()[:8])),
                source=source,
                payload=raw,
            )
            self._records.append(rec)
            ingested += 1
            if wm_val > latest_wm:
                latest_wm = wm_val

        if ingested:
            if source not in self._watermarks:
                self._watermarks[source] = WatermarkState(table_name=source, last_watermark=latest_wm, records_processed=ingested)
            else:
                self._watermarks[source].update(latest_wm, ingested)

        return ingested, latest_wm

    def get_records(self, source: Optional[str] = None) -> List[Record]:
        if source:
            return [r for r in self._records if r.source == source]
        return list(self._records)

    def get_watermark(self, source: str) -> Optional[WatermarkState]:
        return self._watermarks.get(source)

    def count(self) -> int:
        return len(self._records)


# ---------------------------------------------------------------------------
# Data Quality Engine
# ---------------------------------------------------------------------------

def _check_not_null(records: List[Dict], column: str) -> DQResult:
    failed = sum(1 for r in records if r.get(column) is None or r.get(column) == "")
    return DQResult(
        rule=DataQualityRule.NOT_NULL,
        column=column,
        passed=failed == 0,
        failed_count=failed,
        total_count=len(records),
        message=f"{failed}/{len(records)} records have null {column}",
    )


def _check_unique(records: List[Dict], column: str) -> DQResult:
    values = [r.get(column) for r in records if r.get(column) is not None]
    duplicates = len(values) - len(set(str(v) for v in values))
    return DQResult(
        rule=DataQualityRule.UNIQUE,
        column=column,
        passed=duplicates == 0,
        failed_count=duplicates,
        total_count=len(records),
        message=f"{duplicates} duplicate values in {column}",
    )


def _check_range(records: List[Dict], column: str, min_val: float, max_val: float) -> DQResult:
    failed = 0
    for r in records:
        v = r.get(column)
        if v is not None:
            try:
                if not (min_val <= float(v) <= max_val):
                    failed += 1
            except (TypeError, ValueError):
                failed += 1
    return DQResult(
        rule=DataQualityRule.RANGE,
        column=column,
        passed=failed == 0,
        failed_count=failed,
        total_count=len(records),
        message=f"{failed}/{len(records)} records out of range [{min_val}, {max_val}] for {column}",
    )


def _check_regex(records: List[Dict], column: str, pattern: str) -> DQResult:
    compiled = re.compile(pattern)
    failed = sum(1 for r in records if r.get(column) is not None and not compiled.match(str(r[column])))
    return DQResult(
        rule=DataQualityRule.REGEX,
        column=column,
        passed=failed == 0,
        failed_count=failed,
        total_count=len(records),
        message=f"{failed}/{len(records)} records fail pattern {pattern} for {column}",
    )


class DataQualityEngine:
    """Run Great Expectations-style validation checks on tabular records."""

    def __init__(self) -> None:
        self._results: List[DQResult] = []

    def validate(
        self,
        records: List[Dict[str, Any]],
        checks: List[Dict[str, Any]],
    ) -> List[DQResult]:
        """
        checks format:
          [{"rule": "not_null", "column": "policy_id"},
           {"rule": "range", "column": "premium", "min": 0, "max": 1000000},
           {"rule": "regex", "column": "policy_ref", "pattern": "POL-\\\\d{6}"}]
        """
        results: List[DQResult] = []
        for check in checks:
            rule = check["rule"]
            col = check["column"]
            if rule == "not_null":
                results.append(_check_not_null(records, col))
            elif rule == "unique":
                results.append(_check_unique(records, col))
            elif rule == "range":
                results.append(_check_range(records, col, check.get("min", 0), check.get("max", float("inf"))))
            elif rule == "regex":
                results.append(_check_regex(records, col, check.get("pattern", ".*")))
        self._results = results
        return results

    def all_passed(self) -> bool:
        return all(r.passed for r in self._results)

    def summary(self) -> Dict[str, Any]:
        return {
            "total_checks": len(self._results),
            "passed": sum(1 for r in self._results if r.passed),
            "failed": sum(1 for r in self._results if not r.passed),
            "all_passed": self.all_passed(),
        }


# ---------------------------------------------------------------------------
# Silver Layer — cleansed and conformed
# ---------------------------------------------------------------------------

@dataclass
class SilverRecord:
    record_id: str
    source_table: str
    data: Dict[str, Any]
    dq_passed: bool
    transformed_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class SilverLayer:
    """Cleansed layer: type-cast, deduplicated, DQ-validated records."""

    def __init__(self, dq_engine: Optional[DataQualityEngine] = None) -> None:
        self._records: Dict[str, SilverRecord] = {}  # keyed by record_id
        self._dq = dq_engine or DataQualityEngine()

    def transform(
        self,
        bronze_records: List[Record],
        dq_checks: List[Dict[str, Any]],
        type_casts: Optional[Dict[str, type]] = None,
    ) -> Tuple[int, int]:
        """Transform bronze records → silver. Returns (passed_count, failed_count)."""
        payloads = [r.payload for r in bronze_records]
        dq_results = self._dq.validate(payloads, dq_checks)

        # Build a set of record_ids that fail at least one not_null / unique check
        failed_ids: set = set()
        for result in dq_results:
            if not result.passed and result.rule in (DataQualityRule.NOT_NULL, DataQualityRule.UNIQUE):
                # Mark records with problematic values
                for rec in bronze_records:
                    val = rec.payload.get(result.column)
                    if val is None or val == "":
                        failed_ids.add(rec.record_id)

        passed = 0
        failed = 0
        for rec in bronze_records:
            data = dict(rec.payload)
            if type_casts:
                for col, cast_fn in type_casts.items():
                    if col in data and data[col] is not None:
                        try:
                            data[col] = cast_fn(data[col])
                        except (ValueError, TypeError):
                            pass

            dq_ok = rec.record_id not in failed_ids
            silver = SilverRecord(
                record_id=rec.record_id,
                source_table=rec.source,
                data=data,
                dq_passed=dq_ok,
            )
            # MERGE pattern: upsert by record_id
            self._records[rec.record_id] = silver
            if dq_ok:
                passed += 1
            else:
                failed += 1

        return passed, failed

    def get_clean_records(self, source: Optional[str] = None) -> List[SilverRecord]:
        recs = [r for r in self._records.values() if r.dq_passed]
        if source:
            recs = [r for r in recs if r.source_table == source]
        return recs

    def count(self) -> int:
        return len(self._records)

    def dq_summary(self) -> Dict[str, Any]:
        return self._dq.summary()


# ---------------------------------------------------------------------------
# Gold Layer — aggregated analytical models (Synapse star schema patterns)
# ---------------------------------------------------------------------------

@dataclass
class DimPolicy:
    policy_sk: int  # surrogate key
    policy_id: str
    policy_ref: str
    product_type: str
    effective_date: str
    expiry_date: str
    is_current: bool = True


@dataclass
class DimCustomer:
    customer_sk: int
    customer_id: str
    customer_name: str
    segment: str
    region: str


@dataclass
class FactClaim:
    claim_sk: int
    policy_sk: int
    customer_sk: int
    claim_date: str
    claim_amount: float
    reserve_amount: float
    status: str
    loss_ratio: float = 0.0

    def __post_init__(self) -> None:
        if self.claim_amount < 0:
            raise ValueError("claim_amount cannot be negative")


class GoldLayer:
    """Dimensional model layer: fact tables + dimensions for analytics/reporting."""

    def __init__(self) -> None:
        self._dim_policies: List[DimPolicy] = []
        self._dim_customers: List[DimCustomer] = []
        self._fact_claims: List[FactClaim] = []
        self._policy_sk_seq = 1
        self._customer_sk_seq = 1
        self._claim_sk_seq = 1

    def upsert_policy(self, policy_id: str, policy_ref: str, product_type: str, effective_date: str, expiry_date: str) -> DimPolicy:
        """SCD Type 1 upsert for dimension."""
        existing = next((p for p in self._dim_policies if p.policy_id == policy_id), None)
        if existing:
            existing.policy_ref = policy_ref
            existing.product_type = product_type
            existing.effective_date = effective_date
            existing.expiry_date = expiry_date
            return existing
        dim = DimPolicy(
            policy_sk=self._policy_sk_seq,
            policy_id=policy_id,
            policy_ref=policy_ref,
            product_type=product_type,
            effective_date=effective_date,
            expiry_date=expiry_date,
        )
        self._dim_policies.append(dim)
        self._policy_sk_seq += 1
        return dim

    def upsert_customer(self, customer_id: str, customer_name: str, segment: str, region: str) -> DimCustomer:
        existing = next((c for c in self._dim_customers if c.customer_id == customer_id), None)
        if existing:
            existing.customer_name = customer_name
            existing.segment = segment
            existing.region = region
            return existing
        dim = DimCustomer(
            customer_sk=self._customer_sk_seq,
            customer_id=customer_id,
            customer_name=customer_name,
            segment=segment,
            region=region,
        )
        self._dim_customers.append(dim)
        self._customer_sk_seq += 1
        return dim

    def add_claim(self, policy_sk: int, customer_sk: int, claim_date: str, claim_amount: float, reserve_amount: float, status: str) -> FactClaim:
        # Validate FKs exist
        if not any(p.policy_sk == policy_sk for p in self._dim_policies):
            raise ValueError(f"policy_sk {policy_sk} not found in dim_policies")
        if not any(c.customer_sk == customer_sk for c in self._dim_customers):
            raise ValueError(f"customer_sk {customer_sk} not found in dim_customers")

        # Calculate loss ratio (claim / reserve if reserve > 0)
        loss_ratio = round(claim_amount / reserve_amount, 4) if reserve_amount > 0 else 0.0

        fact = FactClaim(
            claim_sk=self._claim_sk_seq,
            policy_sk=policy_sk,
            customer_sk=customer_sk,
            claim_date=claim_date,
            claim_amount=claim_amount,
            reserve_amount=reserve_amount,
            status=status,
            loss_ratio=loss_ratio,
        )
        self._fact_claims.append(fact)
        self._claim_sk_seq += 1
        return fact

    def aggregate_by_region(self) -> List[Dict[str, Any]]:
        """KPI: total claims and average loss ratio by customer region."""
        region_data: Dict[str, Dict[str, Any]] = {}
        customer_region = {c.customer_sk: c.region for c in self._dim_customers}
        for fact in self._fact_claims:
            region = customer_region.get(fact.customer_sk, "Unknown")
            if region not in region_data:
                region_data[region] = {"region": region, "total_claims": 0.0, "claim_count": 0, "total_loss_ratio": 0.0}
            region_data[region]["total_claims"] += fact.claim_amount
            region_data[region]["claim_count"] += 1
            region_data[region]["total_loss_ratio"] += fact.loss_ratio
        results = []
        for rd in region_data.values():
            avg_lr = round(rd["total_loss_ratio"] / rd["claim_count"], 4) if rd["claim_count"] > 0 else 0.0
            results.append({
                "region": rd["region"],
                "total_claims": rd["total_claims"],
                "claim_count": rd["claim_count"],
                "avg_loss_ratio": avg_lr,
            })
        return sorted(results, key=lambda x: x["total_claims"], reverse=True)

    def aggregate_by_product(self) -> List[Dict[str, Any]]:
        """KPI: claim volumes by insurance product type."""
        policy_product = {p.policy_sk: p.product_type for p in self._dim_policies}
        product_data: Dict[str, Dict[str, Any]] = {}
        for fact in self._fact_claims:
            product = policy_product.get(fact.policy_sk, "Unknown")
            if product not in product_data:
                product_data[product] = {"product_type": product, "total_claims": 0.0, "claim_count": 0}
            product_data[product]["total_claims"] += fact.claim_amount
            product_data[product]["claim_count"] += 1
        return sorted(product_data.values(), key=lambda x: x["total_claims"], reverse=True)

    def dim_policy_count(self) -> int:
        return len(self._dim_policies)

    def dim_customer_count(self) -> int:
        return len(self._dim_customers)

    def fact_claim_count(self) -> int:
        return len(self._fact_claims)


# ---------------------------------------------------------------------------
# ETL Orchestrator — ADF-style pipeline simulation
# ---------------------------------------------------------------------------

@dataclass
class PipelineRun:
    pipeline_id: str
    source: str
    status: IngestStatus
    records_ingested: int
    records_passed_dq: int
    records_failed_dq: int
    watermark: str
    duration_ms: int = 0
    errors: List[str] = field(default_factory=list)


class ETLOrchestrator:
    """
    ADF-style ETL orchestrator: Bronze ingest → Silver cleanse → Gold aggregate.
    Supports watermark-based incremental loading.
    """

    def __init__(self) -> None:
        self.bronze = BronzeLayer()
        self.silver = SilverLayer()
        self.gold = GoldLayer()
        self._pipeline_runs: List[PipelineRun] = []

    def run_pipeline(
        self,
        source: str,
        raw_records: List[Dict[str, Any]],
        dq_checks: List[Dict[str, Any]],
        watermark_col: str = "updated_at",
        type_casts: Optional[Dict[str, type]] = None,
    ) -> PipelineRun:
        """Execute full Bronze → Silver pipeline for a source table."""
        errors: List[str] = []

        # Bronze: watermark-based ingest
        ingested, new_wm = self.bronze.ingest(source, raw_records, watermark_col)

        # Silver: DQ + transform
        bronze_recs = self.bronze.get_records(source)
        passed, failed = self.silver.transform(bronze_recs, dq_checks, type_casts)

        status = IngestStatus.SUCCESS
        if failed > 0 and passed == 0:
            status = IngestStatus.FAILED
        elif failed > 0:
            status = IngestStatus.PARTIAL
            errors.append(f"{failed} records failed DQ checks")

        run = PipelineRun(
            pipeline_id=f"{source}_{new_wm or 'initial'}",
            source=source,
            status=status,
            records_ingested=ingested,
            records_passed_dq=passed,
            records_failed_dq=failed,
            watermark=new_wm,
            errors=errors,
        )
        self._pipeline_runs.append(run)
        return run

    def pipeline_history(self) -> List[PipelineRun]:
        return list(self._pipeline_runs)

    def last_run(self, source: str) -> Optional[PipelineRun]:
        runs = [r for r in self._pipeline_runs if r.source == source]
        return runs[-1] if runs else None
