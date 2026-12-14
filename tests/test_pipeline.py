"""
Tests. 5 run offline in seconds; 4 use the real LLM (shared batch, ~3 min).
Run:  pytest -v
"""
import csv

import pytest

from src.loaders import (DocumentLoadError, load_document, split_complaint_records)
from src.pipeline import normalize_extraction
from src.reporting import REPORT_COLUMNS, write_outputs
from src.schemas import ComplaintExtraction


def _extraction(**changes) -> ComplaintExtraction:
    """A valid extraction; pass keyword arguments to change fields."""
    data = dict(customer_name="Test User", email="test@example.com",
                complaint_category="Billing", issue_description="Charged twice",
                is_complaint=True, escalation_required=False,
                supporting_document_available=False, case_status="Open")
    data.update(changes)
    return ComplaintExtraction(**data)


def _by_name(results, name):
    return next(r for r in results if r.source_file == name)


# ---------- no LLM needed ----------

def test_business_rule_escalates_open_case():
    assert normalize_extraction(_extraction(escalation_required=True)).case_status == "Escalated"
    assert normalize_extraction(
        _extraction(escalation_required=True, case_status="In Progress")).case_status == "Escalated"
    # Resolved cases, and cases without escalation, stay as they are
    assert normalize_extraction(
        _extraction(escalation_required=True, case_status="Resolved")).case_status == "Resolved"
    assert normalize_extraction(_extraction()).case_status == "Open"


def test_loads_all_three_formats(sample_dir):
    for name in ("complaint_001_broadband.pdf", "complaint_003_blender.txt",
                 "complaint_004_late_delivery.docx"):
        assert "Customer Name:" in load_document(sample_dir / name)
    # DOCX table rows are read as "a | b | c"
    assert "ORD-7781 | Office chair" in load_document(sample_dir / "complaint_004_late_delivery.docx")


def test_empty_and_unsupported_files_raise(tmp_path):
    empty = tmp_path / "empty.txt"
    empty.write_text("   ", encoding="utf-8")
    unsupported = tmp_path / "data.csv"
    unsupported.write_text("a,b", encoding="utf-8")

    with pytest.raises(DocumentLoadError):
        load_document(empty)
    with pytest.raises(DocumentLoadError):
        load_document(unsupported)


def test_split_txt_with_headings():
    records = split_complaint_records("Complaint 1\nLate delivery\n\nComplaint 2\nWrong bill")
    assert len(records) == 2
    assert records[1].startswith("Complaint 2")


def test_split_txt_without_headings():
    text = "Customer Name: A\nOnly one complaint here"
    assert split_complaint_records(text) == [text]


# ---------- real LLM (shared batch) ----------
# Assert stable facts (name, email, status), not exact LLM wording

def test_valid_extraction(batch_results):
    ext = _by_name(batch_results, "complaint_001_broadband.pdf").extraction
    assert isinstance(ext, ComplaintExtraction)
    assert ext.customer_name == "Priya Sharma"
    assert ext.email == "priya.sharma@example.com"
    assert ext.is_complaint is True


def test_compliment_is_skipped(batch_results):
    result = _by_name(batch_results, "complaint_005_compliment.pdf")
    assert result.status == "skipped"
    assert result.email is None and result.summary is None


def test_bad_file_does_not_stop_batch(batch_results):
    statuses = {r.source_file: r.status for r in batch_results}
    assert len(batch_results) == 6
    assert statuses["broken.pdf"] == "failed"
    assert sum(s == "success" for s in statuses.values()) == 4


def test_csv_and_json_counts(batch_results, tmp_path):
    write_outputs(batch_results, tmp_path)

    with (tmp_path / "final_report.csv").open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    assert reader.fieldnames == REPORT_COLUMNS
    assert len(rows) == 6                     # every file gets a row, even the broken one
    assert {row["is_complaint"] for row in rows} <= {"Yes", "No", ""}
    assert len(list((tmp_path / "structured_data").glob("*.json"))) == 5
    assert len(list((tmp_path / "customer_emails").glob("*.txt"))) == 4
    assert len(list((tmp_path / "case_summaries").glob("*.txt"))) == 4