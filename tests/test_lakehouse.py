"""
Tests for the Azure Insurance Data Lakehouse ETL pipeline.
"""

import pytest
from src.lakehouse import (
    BronzeLayer, SilverLayer, GoldLayer, ETLOrchestrator,
    DataQualityEngine, DataQualityRule, DQResult,
    Record, WatermarkState, PipelineRun,
    IngestStatus, LayerType,
    _check_not_null, _check_unique, _check_range, _check_regex,
)


# ===========================================================================
# Record tests
# ===========================================================================

class TestRecord:
    def test_record_creates_checksum(self):
        r = Record(record_id="r1", source="policies", payload={"policy_id": "P001", "premium": 500})
        assert len(r.checksum) == 32  # md5 hex

    def test_record_checksum_deterministic(self):
        r1 = Record(record_id="r1", source="policies", payload={"policy_id": "P001"})
        r2 = Record(record_id="r2", source="policies", payload={"policy_id": "P001"})
        assert r1.checksum == r2.checksum

    def test_record_rejects_empty_id(self):
        with pytest.raises(ValueError, match="record_id"):
            Record(record_id="", source="policies", payload={})

    def test_record_rejects_empty_source(self):
        with pytest.raises(ValueError, match="source"):
            Record(record_id="r1", source="", payload={})


# ===========================================================================
# Bronze Layer tests
# ===========================================================================

SAMPLE_POLICIES = [
    {"id": "P001", "policy_ref": "POL-000001", "premium": 1200, "updated_at": "2026-01-10"},
    {"id": "P002", "policy_ref": "POL-000002", "premium": 850, "updated_at": "2026-01-11"},
    {"id": "P003", "policy_ref": "POL-000003", "premium": 3000, "updated_at": "2026-01-12"},
]

SAMPLE_CLAIMS = [
    {"id": "C001", "policy_id": "P001", "amount": 500, "updated_at": "2026-02-01"},
    {"id": "C002", "policy_id": "P002", "amount": 1200, "updated_at": "2026-02-03"},
]


class TestBronzeLayer:
    def test_ingest_returns_count_and_watermark(self):
        bronze = BronzeLayer()
        count, wm = bronze.ingest("policies", SAMPLE_POLICIES)
        assert count == 3
        assert wm == "2026-01-12"

    def test_ingest_respects_watermark(self):
        bronze = BronzeLayer()
        bronze.ingest("policies", SAMPLE_POLICIES)
        # Only new records (after watermark)
        new_records = [{"id": "P004", "policy_ref": "POL-000004", "premium": 600, "updated_at": "2026-01-13"}]
        count, wm = bronze.ingest("policies", new_records)
        assert count == 1
        assert wm == "2026-01-13"

    def test_duplicate_records_skipped(self):
        bronze = BronzeLayer()
        bronze.ingest("policies", SAMPLE_POLICIES)
        # Re-ingest same records
        count, wm = bronze.ingest("policies", SAMPLE_POLICIES)
        assert count == 0

    def test_get_records_by_source(self):
        bronze = BronzeLayer()
        bronze.ingest("policies", SAMPLE_POLICIES)
        bronze.ingest("claims", SAMPLE_CLAIMS)
        assert len(bronze.get_records("policies")) == 3
        assert len(bronze.get_records("claims")) == 2

    def test_get_all_records(self):
        bronze = BronzeLayer()
        bronze.ingest("policies", SAMPLE_POLICIES)
        bronze.ingest("claims", SAMPLE_CLAIMS)
        assert bronze.count() == 5

    def test_watermark_state_updated(self):
        bronze = BronzeLayer()
        bronze.ingest("policies", SAMPLE_POLICIES)
        wm = bronze.get_watermark("policies")
        assert wm is not None
        assert wm.last_watermark == "2026-01-12"
        assert wm.records_processed == 3

    def test_empty_ingest_returns_zero(self):
        bronze = BronzeLayer()
        count, wm = bronze.ingest("policies", [])
        assert count == 0
        assert wm == ""

    def test_ingest_without_watermark_col(self):
        bronze = BronzeLayer()
        records = [{"id": "X1", "value": 100}]
        count, _ = bronze.ingest("misc", records, watermark_col="missing_col")
        assert count == 1  # no watermark filtering since col absent


# ===========================================================================
# Data Quality Engine tests
# ===========================================================================

class TestDQChecks:
    def test_not_null_pass(self):
        records = [{"policy_id": "P001"}, {"policy_id": "P002"}]
        result = _check_not_null(records, "policy_id")
        assert result.passed
        assert result.failed_count == 0

    def test_not_null_fail(self):
        records = [{"policy_id": "P001"}, {"policy_id": None}, {"policy_id": ""}]
        result = _check_not_null(records, "policy_id")
        assert not result.passed
        assert result.failed_count == 2

    def test_unique_pass(self):
        records = [{"policy_id": "P001"}, {"policy_id": "P002"}]
        result = _check_unique(records, "policy_id")
        assert result.passed

    def test_unique_fail(self):
        records = [{"policy_id": "P001"}, {"policy_id": "P001"}]
        result = _check_unique(records, "policy_id")
        assert not result.passed
        assert result.failed_count == 1

    def test_range_pass(self):
        records = [{"premium": 100}, {"premium": 500}, {"premium": 999}]
        result = _check_range(records, "premium", 0, 1000)
        assert result.passed

    def test_range_fail(self):
        records = [{"premium": -50}, {"premium": 500}, {"premium": 20000}]
        result = _check_range(records, "premium", 0, 10000)
        assert not result.passed
        assert result.failed_count == 2  # -50 and 20000 are both out of range

    def test_regex_pass(self):
        records = [{"ref": "POL-000001"}, {"ref": "POL-999999"}]
        result = _check_regex(records, "ref", r"POL-\d{6}")
        assert result.passed

    def test_regex_fail(self):
        records = [{"ref": "POL-000001"}, {"ref": "INVALID-001"}]
        result = _check_regex(records, "ref", r"POL-\d{6}")
        assert not result.passed
        assert result.failed_count == 1

    def test_dq_result_pass_rate(self):
        r = DQResult(rule=DataQualityRule.NOT_NULL, column="x", passed=False, failed_count=1, total_count=4, message="")
        assert r.pass_rate() == pytest.approx(0.75)

    def test_dq_result_pass_rate_zero_total(self):
        r = DQResult(rule=DataQualityRule.NOT_NULL, column="x", passed=True, failed_count=0, total_count=0, message="")
        assert r.pass_rate() == 1.0


class TestDataQualityEngine:
    def test_validate_all_pass(self):
        dq = DataQualityEngine()
        records = [{"policy_id": "P001", "premium": 500}, {"policy_id": "P002", "premium": 800}]
        checks = [
            {"rule": "not_null", "column": "policy_id"},
            {"rule": "range", "column": "premium", "min": 0, "max": 10000},
        ]
        results = dq.validate(records, checks)
        assert all(r.passed for r in results)
        assert dq.all_passed()

    def test_validate_with_failure(self):
        dq = DataQualityEngine()
        records = [{"policy_id": None, "premium": 500}]
        checks = [{"rule": "not_null", "column": "policy_id"}]
        dq.validate(records, checks)
        assert not dq.all_passed()

    def test_summary_structure(self):
        dq = DataQualityEngine()
        dq.validate([], [{"rule": "not_null", "column": "x"}])
        s = dq.summary()
        assert "total_checks" in s
        assert "passed" in s
        assert "failed" in s
        assert "all_passed" in s

    def test_unknown_rule_ignored(self):
        dq = DataQualityEngine()
        records = [{"x": 1}]
        # Unknown rule — should not crash, produces 0 results
        results = dq.validate(records, [{"rule": "unknown_rule", "column": "x"}])
        assert results == []


# ===========================================================================
# Silver Layer tests
# ===========================================================================

class TestSilverLayer:
    def _make_bronze_records(self):
        bronze = BronzeLayer()
        bronze.ingest("policies", [
            {"id": "P001", "policy_ref": "POL-000001", "premium": "1200", "updated_at": "2026-01-10"},
            {"id": "P002", "policy_ref": "POL-000002", "premium": "850", "updated_at": "2026-01-11"},
            {"id": "P003", "policy_ref": None, "premium": "0", "updated_at": "2026-01-12"},  # null ref
        ])
        return bronze.get_records("policies")

    def test_transform_passes_clean_records(self):
        silver = SilverLayer()
        recs = self._make_bronze_records()
        checks = [{"rule": "not_null", "column": "policy_ref"}]
        passed, failed = silver.transform(recs, checks)
        assert passed == 2
        assert failed == 1

    def test_transform_type_cast(self):
        bronze = BronzeLayer()
        bronze.ingest("claims", [{"id": "C001", "amount": "500.50", "updated_at": "2026-02-01"}])
        silver = SilverLayer()
        silver.transform(bronze.get_records("claims"), [], type_casts={"amount": float})
        clean = silver.get_clean_records("claims")
        assert len(clean) == 1
        assert isinstance(clean[0].data["amount"], float)

    def test_get_clean_records_filters_failed(self):
        silver = SilverLayer()
        bronze = BronzeLayer()
        bronze.ingest("policies", [
            {"id": "P001", "policy_ref": "POL-000001", "updated_at": "2026-01-10"},
            {"id": "P002", "policy_ref": None, "updated_at": "2026-01-11"},
        ])
        silver.transform(bronze.get_records("policies"), [{"rule": "not_null", "column": "policy_ref"}])
        clean = silver.get_clean_records()
        assert len(clean) == 1
        assert clean[0].dq_passed is True

    def test_upsert_behaviour(self):
        silver = SilverLayer()
        bronze = BronzeLayer()
        bronze.ingest("policies", [{"id": "P001", "policy_ref": "POL-000001", "updated_at": "2026-01-10"}])
        silver.transform(bronze.get_records("policies"), [])
        # Re-transform same ID with updated data
        bronze2 = BronzeLayer()
        bronze2.ingest("policies", [{"id": "P001", "policy_ref": "POL-000001-UPDATED", "updated_at": "2026-01-15"}])
        silver.transform(bronze2.get_records("policies"), [])
        assert silver.count() == 1  # deduped by record_id

    def test_dq_summary_accessible(self):
        silver = SilverLayer()
        bronze = BronzeLayer()
        bronze.ingest("x", [{"id": "1", "val": "ok", "updated_at": "2026-01-01"}])
        silver.transform(bronze.get_records("x"), [{"rule": "not_null", "column": "val"}])
        summary = silver.dq_summary()
        assert "all_passed" in summary


# ===========================================================================
# Gold Layer tests
# ===========================================================================

class TestGoldLayer:
    def _populated_gold(self):
        gold = GoldLayer()
        p1 = gold.upsert_policy("P001", "POL-000001", "Motor", "2025-01-01", "2026-01-01")
        p2 = gold.upsert_policy("P002", "POL-000002", "Home", "2025-06-01", "2026-06-01")
        c1 = gold.upsert_customer("C001", "Alice Smith", "Commercial", "London")
        c2 = gold.upsert_customer("C002", "Bob Jones", "Personal", "Manchester")
        gold.add_claim(p1.policy_sk, c1.customer_sk, "2025-03-01", 5000.0, 10000.0, "open")
        gold.add_claim(p2.policy_sk, c2.customer_sk, "2025-04-01", 1500.0, 5000.0, "closed")
        gold.add_claim(p1.policy_sk, c1.customer_sk, "2025-07-01", 2000.0, 8000.0, "open")
        return gold

    def test_upsert_policy_creates(self):
        gold = GoldLayer()
        p = gold.upsert_policy("P001", "POL-000001", "Motor", "2025-01-01", "2026-01-01")
        assert p.policy_sk == 1
        assert gold.dim_policy_count() == 1

    def test_upsert_policy_updates_existing(self):
        gold = GoldLayer()
        gold.upsert_policy("P001", "POL-000001", "Motor", "2025-01-01", "2026-01-01")
        gold.upsert_policy("P001", "POL-000001-NEW", "Motor", "2025-01-01", "2027-01-01")
        assert gold.dim_policy_count() == 1  # SCD Type 1 — overwrite

    def test_upsert_customer_creates(self):
        gold = GoldLayer()
        c = gold.upsert_customer("C001", "Alice Smith", "Commercial", "London")
        assert c.customer_sk == 1

    def test_upsert_customer_updates(self):
        gold = GoldLayer()
        gold.upsert_customer("C001", "Alice Smith", "Commercial", "London")
        gold.upsert_customer("C001", "Alice Brown", "Personal", "Birmingham")
        assert gold.dim_customer_count() == 1

    def test_add_claim_valid(self):
        gold = GoldLayer()
        p = gold.upsert_policy("P001", "POL-000001", "Motor", "2025-01-01", "2026-01-01")
        c = gold.upsert_customer("C001", "Alice", "Commercial", "London")
        fact = gold.add_claim(p.policy_sk, c.customer_sk, "2025-03-01", 5000.0, 10000.0, "open")
        assert fact.loss_ratio == pytest.approx(0.5)
        assert gold.fact_claim_count() == 1

    def test_add_claim_invalid_policy_sk(self):
        gold = GoldLayer()
        gold.upsert_customer("C001", "Alice", "Commercial", "London")
        with pytest.raises(ValueError, match="policy_sk"):
            gold.add_claim(999, 1, "2025-03-01", 1000.0, 2000.0, "open")

    def test_add_claim_invalid_customer_sk(self):
        gold = GoldLayer()
        p = gold.upsert_policy("P001", "POL-000001", "Motor", "2025-01-01", "2026-01-01")
        with pytest.raises(ValueError, match="customer_sk"):
            gold.add_claim(p.policy_sk, 999, "2025-03-01", 1000.0, 2000.0, "open")

    def test_add_claim_negative_amount(self):
        gold = GoldLayer()
        p = gold.upsert_policy("P001", "POL-000001", "Motor", "2025-01-01", "2026-01-01")
        c = gold.upsert_customer("C001", "Alice", "Commercial", "London")
        with pytest.raises(ValueError, match="negative"):
            gold.add_claim(p.policy_sk, c.customer_sk, "2025-03-01", -100.0, 1000.0, "open")

    def test_aggregate_by_region(self):
        gold = self._populated_gold()
        agg = gold.aggregate_by_region()
        assert len(agg) == 2
        regions = {r["region"] for r in agg}
        assert "London" in regions
        assert "Manchester" in regions

    def test_aggregate_by_region_sorted_by_claims(self):
        gold = self._populated_gold()
        agg = gold.aggregate_by_region()
        # London has 2 claims (5000+2000), Manchester has 1 (1500)
        assert agg[0]["region"] == "London"

    def test_aggregate_by_product(self):
        gold = self._populated_gold()
        agg = gold.aggregate_by_product()
        assert len(agg) == 2
        products = {r["product_type"] for r in agg}
        assert "Motor" in products

    def test_aggregate_by_product_sorted(self):
        gold = self._populated_gold()
        agg = gold.aggregate_by_product()
        # Motor has higher total claims
        assert agg[0]["product_type"] == "Motor"

    def test_zero_reserve_loss_ratio(self):
        gold = GoldLayer()
        p = gold.upsert_policy("P001", "POL-000001", "Motor", "2025-01-01", "2026-01-01")
        c = gold.upsert_customer("C001", "Alice", "Commercial", "London")
        fact = gold.add_claim(p.policy_sk, c.customer_sk, "2025-03-01", 500.0, 0.0, "open")
        assert fact.loss_ratio == 0.0


# ===========================================================================
# ETL Orchestrator tests
# ===========================================================================

class TestETLOrchestrator:
    def _make_policy_records(self, n: int = 3):
        return [
            {"id": f"P{i:03d}", "policy_ref": f"POL-{i:06d}", "premium": i * 100, "updated_at": f"2026-01-{i:02d}"}
            for i in range(1, n + 1)
        ]

    def test_run_pipeline_success(self):
        orch = ETLOrchestrator()
        records = self._make_policy_records(3)
        run = orch.run_pipeline(
            source="policies",
            raw_records=records,
            dq_checks=[{"rule": "not_null", "column": "policy_ref"}],
        )
        assert run.status == IngestStatus.SUCCESS
        assert run.records_ingested == 3
        assert run.records_passed_dq == 3

    def test_run_pipeline_partial_dq(self):
        orch = ETLOrchestrator()
        records = [
            {"id": "P001", "policy_ref": "POL-000001", "premium": 100, "updated_at": "2026-01-01"},
            {"id": "P002", "policy_ref": None, "premium": 200, "updated_at": "2026-01-02"},
        ]
        run = orch.run_pipeline(
            source="policies",
            raw_records=records,
            dq_checks=[{"rule": "not_null", "column": "policy_ref"}],
        )
        assert run.status == IngestStatus.PARTIAL
        assert run.records_passed_dq == 1
        assert run.records_failed_dq == 1

    def test_run_pipeline_watermark_incremental(self):
        orch = ETLOrchestrator()
        initial = self._make_policy_records(3)
        orch.run_pipeline("policies", initial, [])
        new_records = [{"id": "P004", "policy_ref": "POL-000004", "premium": 400, "updated_at": "2026-01-05"}]
        run2 = orch.run_pipeline("policies", new_records, [])
        assert run2.records_ingested == 1

    def test_pipeline_history(self):
        orch = ETLOrchestrator()
        orch.run_pipeline("policies", self._make_policy_records(2), [])
        orch.run_pipeline("claims", SAMPLE_CLAIMS, [])
        assert len(orch.pipeline_history()) == 2

    def test_last_run(self):
        orch = ETLOrchestrator()
        orch.run_pipeline("policies", self._make_policy_records(2), [])
        run = orch.last_run("policies")
        assert run is not None
        assert run.source == "policies"

    def test_last_run_none_for_unknown(self):
        orch = ETLOrchestrator()
        assert orch.last_run("unknown") is None

    def test_type_cast_applied(self):
        orch = ETLOrchestrator()
        records = [{"id": "P001", "premium": "1500", "updated_at": "2026-01-01"}]
        orch.run_pipeline("policies", records, [], type_casts={"premium": float})
        clean = orch.silver.get_clean_records("policies")
        assert len(clean) == 1
        assert isinstance(clean[0].data["premium"], float)

    def test_run_empty_source(self):
        orch = ETLOrchestrator()
        run = orch.run_pipeline("policies", [], [])
        assert run.records_ingested == 0
        assert run.status == IngestStatus.SUCCESS

    def test_ingest_status_failed_when_all_fail(self):
        orch = ETLOrchestrator()
        records = [{"id": "P001", "policy_ref": None, "updated_at": "2026-01-01"}]
        run = orch.run_pipeline("policies", records, [{"rule": "not_null", "column": "policy_ref"}])
        assert run.status == IngestStatus.FAILED
