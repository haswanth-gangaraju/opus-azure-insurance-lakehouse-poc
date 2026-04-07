# Azure Insurance Data Lakehouse POC

A proof-of-concept implementation of a Bronze/Silver/Gold medallion Data Lakehouse architecture for a global insurance organisation, demonstrating Azure-style ETL pipeline patterns using Python.

## Architecture

```
Raw Sources → [Bronze Layer] → [Silver Layer] → [Gold Layer] → Analytics
                (Ingest)        (Cleanse/DQ)     (Dimensional)
```

### Bronze Layer
- Watermark-based incremental ingestion
- MD5 checksum deduplication
- Source-tagged records with ingestion timestamps

### Silver Layer
- Data Quality validation (NOT_NULL, UNIQUE, RANGE, REGEX)
- Type casting (string → int/float/date)
- Quarantine of failed DQ records

### Gold Layer
- Star schema: DimPolicy, DimCustomer, FactClaim
- SCD Type 1 upserts for dimensions
- KPI aggregations: loss ratio by region and product type

## Tech Stack

- **Azure Synapse Analytics** — analytical engine (modelled here in Python)
- **Azure Data Factory** — pipeline orchestration patterns (ETLOrchestrator class)
- **Data Lakehouse** — Bronze/Silver/Gold medallion architecture
- **Python** — pipeline implementation
- **SQL / Data Modelling** — star schema dimensional model

## Running Tests

```bash
pip install -r requirements.txt
pytest tests/ -v
```

## Key Insurance Domain KPIs

- **Loss Ratio** = Claim Amount / Premium → target < 1.0 (profitable)
- **Reserve Ratio** = Reserve Amount / Claim Amount
- Regional aggregations for underwriting performance
- Product-type claims distribution

## Project Structure

```
opus-azure-insurance-lakehouse-poc/
├── src/
│   └── lakehouse.py          # Core ETL pipeline implementation
├── tests/
│   └── test_lakehouse.py     # 53 unit tests
├── conftest.py
├── pytest.ini
├── requirements.txt
└── README.md
```
