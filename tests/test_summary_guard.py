"""Regression tests for summary hallucination, email grounding and parse fallback."""
from src.loaders import load_document
from src.pipeline import check_email, ground_extraction, normalize_extraction, process_document
from src.schemas import CaseSummary, ComplaintExtraction, CustomerEmail
from src.summary_guard import finalize_summary

def extraction(**changes):
    values = dict(customer_name="Example Customer", complaint_category="Other",
                  issue_description="Reported issue", is_complaint=True,
                  escalation_required=False, supporting_document_available=False,
                  case_status="Open")
    return ComplaintExtraction(**(values | changes))

def summary(**changes):
    values = dict(case_overview="Case overview", key_issue="Issue", action_taken="Invented",
                  current_status="Invented", recommended_next_action="Review refund request of £150")
    return CaseSummary(**(values | changes))

class Stub:
    def __init__(self, value):
        self.value = value
    def invoke(self, inputs):
        return self.value

def test_escalated_summary_rejects_invented_refund(sample_dir):
    text = load_document(sample_dir / "complaint_003_blender.txt")
    ext = normalize_extraction(extraction(escalation_required=True, issue_description="Reported safety risk"))
    result = finalize_summary(summary(case_overview="Refund £150 requested", key_issue="Refund £150"), ext, text)
    assert "senior review" in result.recommended_next_action
    assert "refund" not in result.case_overview.lower()
    assert "refund" not in result.key_issue.lower()
    assert result.action_taken == "None"
    assert result.current_status == "Escalated"

def test_resolved_summary_does_not_reopen_refund(sample_dir):
    text = load_document(sample_dir / "complaint_002_double_charge.pdf")
    ext = ground_extraction(extraction(case_status="Resolved"), text)
    result = finalize_summary(summary(), ext, text)
    assert "No further action" in result.recommended_next_action
    assert "Rs 799" in result.action_taken

def test_noncomplaint_summary_has_feedback_action(sample_dir):
    text = load_document(sample_dir / "complaint_005_compliment.pdf")
    ext = ground_extraction(extraction(is_complaint=False, case_status="Closed"), text)
    result = finalize_summary(summary(), ext, text)
    assert "feedback" in result.recommended_next_action
    assert "refund" not in result.recommended_next_action

def test_open_refund_summary_does_not_assume_approval(sample_dir):
    text = load_document(sample_dir / "complaint_004_late_delivery.docx")
    ext = ground_extraction(extraction(complaint_category="Delivery"), text)
    result = finalize_summary(summary(key_issue="Refund Rs 499 approved"), ext, text,
                              "I would like a refund of the Rs 499 express delivery charge.")
    assert "documented refund request" in result.recommended_next_action
    assert "approved" not in result.key_issue.lower()
    assert "Rs 499" in result.key_issue

def test_scheduled_appointment_next_action(sample_dir):
    text = load_document(sample_dir / "complaint_001_broadband.pdf")
    ext = ground_extraction(extraction(case_status="In Progress"), text)
    result = finalize_summary(summary(), ext, text)
    assert "already scheduled" in result.recommended_next_action

def test_email_rejects_false_attachment_and_visit_progress(sample_dir):
    text = load_document(sample_dir / "complaint_001_broadband.pdf")
    ext = ground_extraction(extraction(case_status="In Progress"), text)
    email = CustomerEmail(subject="Update", body="The technician visit is currently in progress. We have attached a speed test screenshot.\nCustomer Support Team")
    problems = check_email(email, ext, text)
    assert any("attached" in p for p in problems)
    assert any("appointment" in p for p in problems)

def test_complaint_parser_fallback_retains_both_outputs(sample_dir):
    ext = extraction(complaint_category="Delivery")
    result = process_document(sample_dir / "complaint_004_late_delivery.docx", {
        "extraction": Stub(ext), "generation": Stub({"email": None, "summary": None}),
        "email_retry": Stub(None),
    })
    assert result.status == "success"
    assert result.summary and result.email
    assert "Template summary used" in result.error
    assert "Template email used" in result.error
    assert "Rs 499" in result.email.body

def test_noncomplaint_parser_fallback_retains_summary(sample_dir):
    ext = extraction(is_complaint=False, case_status="Closed")
    result = process_document(sample_dir / "complaint_005_compliment.pdf",
                              {"extraction": Stub(ext), "summary": Stub(None)})
    assert result.status == "skipped" and result.summary and result.email is None
    assert "Template summary used" in result.error
    assert "feedback" in result.summary.recommended_next_action
