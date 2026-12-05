"""Unit tests for src/data/loader.py against the real synthetic sample data
committed in data/raw/. These exercise the actual DatasetManager against the
files described in configs/dataset.yaml, so they double as a smoke test that
the config and sample data stay in sync.
"""

from src.data.loader import DatasetManager
from src.utils.config import DatasetConfig


def get_manager():
    return DatasetManager(DatasetConfig())


def test_detect_available_files_reports_all_present():
    manager = get_manager()
    availability = manager.detect_available_files()
    assert availability["Corona2.json"] is True
    assert availability["medicine.csv"] is True
    assert availability["generic.csv"] is True
    assert availability["dosage_form.csv"] is True
    # Optional files are present in the synthetic sample too.
    assert availability["drug_class.csv"] is True
    assert availability["indication.csv"] is True
    assert availability["manufacturer.csv"] is True


def test_load_annotated_dataset_returns_records():
    manager = get_manager()
    records = manager.load_annotated_dataset()
    assert len(records) == 10
    assert all("text" in r and "entities" in r for r in records)


def test_load_reference_datasets_returns_dataframes():
    manager = get_manager()
    tables, missing = manager.load_reference_datasets()
    assert missing == []
    assert "medicine" in tables
    assert "generic" in tables
    assert "dosage_form" in tables
    assert "brand_name" in tables["medicine"].columns


def test_load_all_returns_container():
    manager = get_manager()
    loaded = manager.load_all()
    assert len(loaded.annotated_records) == 10
    assert set(loaded.reference_tables.keys()) >= {"medicine", "generic", "dosage_form"}
    assert loaded.missing_optional == []


def test_schema_report_includes_columns_and_counts():
    manager = get_manager()
    report = manager.schema_report()
    assert report["annotated_dataset"]["num_records"] == 10
    assert report["annotated_dataset"]["labels_seen"] == ["DOSAGE", "DRUG"]
    assert "medicine" in report["reference_datasets"]
    assert report["reference_datasets"]["medicine"]["num_rows"] == 10
