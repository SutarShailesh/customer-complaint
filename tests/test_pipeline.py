"""
Tests. 8 run offline in under a second; 4 use the real LLM (shared batch, ~3 min).
Run all:          pytest -v
Run fast only:    pytest -v -m "not llm"
"""
import csv

import pytest

from src.loaders import DocumentLoadError, load_document, split_complaint_records
from src.pipeline import (STATUS_MESSAGES, check_email, ground_extraction,
                          normalize_extraction, safe_template_email)
from src.reporting import REPORT_COLUMNS, write_outputs
from src.schemas import ComplaintExtraction, CustomerEmail


def _extraction(**changes) -> ComplaintExtraction:
    """A valid extraction; pass keyword arguments to change fields."""
    data = dict(customer_name="Test User", email="test@example.com",
                complaint_category="Billing", issue_description="Charged twice",
                is_complaint=True, escalation_required=False,
                supporting_document_available=False, case_status="Open")
    data.update(changes)
    return ComplaintExtraction(**data)


def _email(body: str) -> CustomerEmail:
    return CustomerEmail(subject="Test", body=body)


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


def test_grounding_checks_values_against_document():
    doc = "Email: rahul.verma@example.com\nPhone: +91 99300 45678\nAttachments: invoice"

    # LLM typo in the email -> replaced by the one email really in the document
    fixed = ground_extraction(_extraction(email="rahl.verma@example.com"), doc)
    assert fixed.email == "rahul.verma@example.com"

    # Phone not in the document -> removed; phone in the document -> kept
    assert ground_extraction(_extraction(phone="+91 11111 22222"), doc).phone is None
    assert ground_extraction(_extraction(phone="+91 99300 45678"), doc).phone == "+91 99300 45678"

    # Attachment claim: removed if the text never mentions one, kept if it does, never invented
    claimed = _extraction(supporting_document_available=True)
    assert ground_extraction(claimed, "My order was late.").supporting_document_available is False
    assert ground_extraction(claimed, doc).supporting_document_available is True
    assert ground_extraction(_extraction(), doc).supporting_document_available is False


def test_email_guardrail_catches_rule_breaks():
    good = _email("Dear Test User,\nWe are reviewing your case.\n\nCustomer Support Team")
    assert check_email(good, _extraction()) == []

    problems = check_email(
        _email("Dear Test User,\nThe case_status is now resolved. A refund is on its way."),
        _extraction())  # status Open, no refund given
    assert len(problems) == 4  # false "resolved", refund, internal label, missing sign-off

    # "resolved" is fine when the case really is Resolved
    resolved = _email("Dear Test User,\nYour issue has been resolved.\n\nCustomer Support Team")
    assert check_email(resolved, _extraction(case_status="Resolved")) == []

    # Pasting the customer's own sentence back is caught; a real reply is not
    doc = "Description: My card was charged Rs 799 twice for the November plan on 1 November."
    copied = _email("Dear Test User,\nMy card was charged Rs 799 twice for the November plan "
                    "on 1 November.\n\nCustomer Support Team")
    assert check_email(copied, _extraction(), doc) == [
        "copies the customer's own sentences instead of replying"]
    assert check_email(good, _extraction(), doc) == []


def test_safe_template_email_passes_guardrail():
    for status in STATUS_MESSAGES:
        extraction = _extraction(case_status=status, customer_name=None)
        email = safe_template_email(extraction)
        assert email.body.startswith("Dear Customer,")  # name missing -> safe greeting
        assert check_email(email, extraction) == []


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

@pytest.mark.llm
def test_valid_extraction(batch_results):
    ext = _by_name(batch_results, "complaint_001_broadband.pdf").extraction
    assert isinstance(ext, ComplaintExtraction)
    assert ext.customer_name == "Priya Sharma"
    assert ext.email == "priya.sharma@example.com"
    assert ext.is_complaint is True


@pytest.mark.llm
def test_compliment_is_skipped(batch_results):
    result = _by_name(batch_results, "complaint_005_compliment.pdf")
    assert result.status == "skipped"
    assert result.email is None and result.summary is None


@pytest.mark.llm
def test_bad_file_does_not_stop_batch(batch_results):
    statuses = {r.source_file: r.status for r in batch_results}
    assert len(batch_results) == 6
    assert statuses["broken.pdf"] == "failed"
    assert sum(s == "success" for s in statuses.values()) == 4


@pytest.mark.llm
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
