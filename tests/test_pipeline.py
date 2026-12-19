"""
Tests. 16 run offline; 5 use the real LLM (shared batch, ~3 min).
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
    assert result.email is None and result.summary is not None
    assert "fixed" in result.summary.action_taken.lower()
    assert result.summary.current_status == "Closed"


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
    assert len(list((tmp_path / "case_summaries").glob("*.txt"))) == 5


# ---------- regression tests for the final evaluation corrections ----------

def test_requested_refund_is_preserved_and_not_booked_as_resolution(sample_dir):
    doc = load_document(sample_dir / "complaint_004_late_delivery.docx")
    ext = ground_extraction(_extraction(issue_description="Extra charge not provided",
                                       resolution_provided="Refund approved"), doc)
    assert "paid extra for express delivery" in ext.issue_description
    assert "Rs 499 express delivery charge" in ext.issue_description
    assert ext.resolution_provided is None
    assert not check_email(_email("We acknowledge your refund request of Rs 499.\nCustomer Support Team"), ext, doc)
    assert check_email(_email("Your refund request is approved.\nCustomer Support Team"), ext, doc)
    assert check_email(_email("We acknowledge your refund request of Rs 999.\nCustomer Support Team"), ext, doc)
    assert not check_email(safe_template_email(ext), ext, doc)


def test_confirmed_refund_keeps_actual_action(sample_dir):
    doc = load_document(sample_dir / "complaint_002_double_charge.pdf")
    ext = ground_extraction(_extraction(case_status="Resolved", resolution_provided="Refund pending"), doc)
    assert "refunded Rs 799 on 5 November" in ext.resolution_provided
    assert "received the refund" in ext.resolution_provided
    assert not check_email(_email("The duplicate charge of Rs 799 was refunded on 5 November.\nCustomer Support Team"), ext, doc)
    assert check_email(_email("Your issue has been resolved.\nCustomer Support Team"), ext, doc)
    assert check_email(_email("The duplicate charge of Rs 799 was refunded.\nCustomer Support Team"), ext, doc)


def test_praise_is_not_resolution(sample_dir):
    doc = load_document(sample_dir / "complaint_005_compliment.pdf")
    ext = _extraction(is_complaint=False, case_status="Closed",
                      resolution_provided="Great service, keep it up!")
    assert ground_extraction(ext, doc).resolution_provided == "fixed my account login issue within ten minutes"
    ext = ext.model_copy(update={"resolution_provided": "fixed my account login issue within ten minutes"})
    assert ground_extraction(ext, doc).resolution_provided == ext.resolution_provided


def test_process_noncomplaint_summary_only(sample_dir, tmp_path):
    from src.pipeline import process_document
    from src.schemas import CaseSummary

    class Stub:
        def __init__(self, result):
            self.result = result
        def invoke(self, inputs):
            return self.result

    ext = _extraction(is_complaint=False, case_status="Closed",
                      resolution_provided="fixed my account login issue within ten minutes")
    summary = CaseSummary(case_overview="Positive feedback", key_issue="Login issue fixed",
                          action_taken="Wrong", current_status="Wrong",
                          recommended_next_action="Record positive feedback")
    result = process_document(sample_dir / "complaint_005_compliment.pdf",
                              {"extraction": Stub(ext), "summary": Stub(summary)})
    assert result.status == "skipped"
    assert result.email is None
    assert result.summary.action_taken == ext.resolution_provided
    assert result.summary.current_status == "Closed"
    write_outputs([result], tmp_path)
    assert (tmp_path / "case_summaries/complaint_005_compliment.txt").exists()
    assert not (tmp_path / "customer_emails").exists()


def test_open_case_retry_then_fallback(sample_dir):
    from src.pipeline import process_document
    from src.schemas import CaseSummary

    class Stub:
        def __init__(self, result):
            self.result = result
            self.calls = 0
        def invoke(self, inputs):
            self.calls += 1
            return self.result

    ext = _extraction(complaint_category="Delivery", issue_description="Late delivery")
    summary = CaseSummary(case_overview="Late delivery", key_issue="Late",
                          action_taken="Refund approved", current_status="Resolved",
                          recommended_next_action="Review request")
    wrong = _email("A refund is approved.\nCustomer Support Team")
    retry = Stub(wrong)
    result = process_document(sample_dir / "complaint_004_late_delivery.docx",
                              {"extraction": Stub(ext),
                               "generation": Stub({"email": wrong, "summary": summary}),
                               "email_retry": retry})
    assert result.status == "success"
    assert retry.calls == 1
    assert "Template email used" in result.error
    assert result.summary.action_taken == "None"
    assert result.summary.current_status == "Open"
    assert "refund request" in result.email.body
    assert not check_email(result.email, result.extraction,
                           load_document(sample_dir / "complaint_004_late_delivery.docx"))



def test_delivery_refund_category_is_not_billing(sample_dir):
    doc = load_document(sample_dir / "complaint_004_late_delivery.docx")
    assert ground_extraction(_extraction(complaint_category="Billing"), doc).complaint_category == "Delivery"
    # A genuine duplicate charge must keep its Billing category.
    billing = load_document(sample_dir / "complaint_002_double_charge.pdf")
    assert ground_extraction(_extraction(complaint_category="Billing"), billing).complaint_category == "Billing"
    ambiguous = "Subject: Incorrect charge for late delivery"
    assert ground_extraction(_extraction(complaint_category="Billing"), ambiguous).complaint_category == "Billing"


def test_refund_templates_use_source_amount_and_date(sample_dir):
    for filename, status, expected in [
        ("complaint_002_double_charge.pdf", "Resolved", "A refund of Rs 799 was issued on 5 November."),
        ("complaint_004_late_delivery.docx", "Open", "We acknowledge your refund request of Rs 499."),
    ]:
        doc = load_document(sample_dir / filename)
        ext = ground_extraction(_extraction(case_status=status), doc)
        email = safe_template_email(ext, doc)
        assert expected in email.body
        assert not check_email(email, ext, doc)
    assert "delivery delay" in email.body
    assert "refund was issued" not in email.body.lower()


def test_escalation_template_does_not_claim_assignment(sample_dir):
    doc = load_document(sample_dir / "complaint_003_blender.txt")
    ext = normalize_extraction(_extraction(complaint_category="Product Defect", escalation_required=True))
    email = safe_template_email(ext, doc)
    assert "requires senior review" in email.body
    assert "reported safety concern" in email.body
    assert "passed to" not in email.body
    assert not check_email(email, ext, doc)
    assert check_email(_email("Your case has been passed to a senior team member for review.\nCustomer Support Team"), ext, doc)


@pytest.mark.llm
def test_live_delivery_and_refund_details(batch_results):
    delivery = _by_name(batch_results, "complaint_004_late_delivery.docx")
    assert delivery.extraction.complaint_category == "Delivery"
    assert delivery.extraction.resolution_provided is None
    assert "499" in delivery.email.body and "refund" in delivery.email.body.lower()
    resolved = _by_name(batch_results, "complaint_002_double_charge.pdf")
    assert resolved.extraction.complaint_category == "Billing"
    assert "799" in resolved.email.body and "5 november" in resolved.email.body.lower()
