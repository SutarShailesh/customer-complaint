"""
Pydantic models: the exact shape of data we expect from the LLM and the pipeline.
"""
from typing import Literal, Optional

from pydantic import BaseModel, Field

# Fixed lists of allowed values (pipeline.py will reuse CaseStatus)
Category = Literal["Billing", "Product Defect", "Service Quality", "Delivery",
                   "Technical Issue", "Account", "Other"]
CaseStatus = Literal["Open", "In Progress", "Resolved", "Escalated", "Closed"]


class ComplaintExtraction(BaseModel):
    """Structured fields the LLM extracts from one complaint document."""

    # Optional: a complaint without a name or email must not fail the whole document
    customer_name: Optional[str] = Field(
        default=None, description="Full name of the customer, or null if not given")
    email: Optional[str] = Field(
        default=None, description="Customer email address, or null if not given")
    phone: Optional[str] = Field(
        default=None, description="Phone number, or null if not given")
    complaint_category: Category = Field(
        description=(
            "Category of the ROOT PROBLEM, not of what the customer asks for. "
            "Billing = wrong or duplicate charges; Product Defect = item broken or faulty; "
            "Service Quality = poor staff or support behaviour; Delivery = late, lost or "
            "damaged shipment; Technical Issue = internet, app or device not working; "
            "Account = login or profile problems; Other = anything else"))
    issue_description: str = Field(
        description="Short factual description of the problem, in 1-2 sentences")
    resolution_provided: Optional[str] = Field(
        default=None, description="Verbatim excerpt of actual completed or scheduled company action; null if none")
    is_complaint: bool = Field(
        description="True for a real complaint; False for compliments, thanks or general questions")
    escalation_required: bool = Field(
        description="True if the customer asks for a manager, threatens legal action, "
                    "or there is a safety risk")
    supporting_document_available: bool = Field(
        description="True ONLY if the document has an 'Attachments' line or says a file "
                    "is attached. A table inside the document is NOT an attachment.")
    case_status: CaseStatus = Field(
        description="Current status of the case as stated in the document")


class CustomerEmail(BaseModel):
    """Reply email sent to the customer."""

    subject: str = Field(description="Email subject line")
    body: str = Field(description="Full email body, signed 'Customer Support Team'")


class CaseSummary(BaseModel):
    """Internal case summary for the support team."""

    case_overview: str = Field(description="Who provided the document, when, and what it concerns")
    key_issue: str = Field(description="The core problem in one sentence")
    action_taken: str = Field(description="What has been done so far, or 'None' if nothing")
    current_status: str = Field(description="Current case status")
    recommended_next_action: str = Field(description="The next step the team should take")


class DocumentResult(BaseModel):
    """Outcome of processing one file (filled in by the pipeline)."""

    source_file: str
    status: Literal["success", "failed", "skipped"] = "failed"  # failed until proven otherwise
    error: Optional[str] = None
    extraction: Optional[ComplaintExtraction] = None
    email: Optional[CustomerEmail] = None
    summary: Optional[CaseSummary] = None
    duration_sec: float = 0.0