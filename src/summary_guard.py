"""Ground summary facts and choose safe, case-specific next actions."""
import re

from src.schemas import CaseSummary, ComplaintExtraction


def recommended_action(extraction: ComplaintExtraction, document: str,
                       refund_request: str | None = None) -> str:
    """Recommend a step based on status and documented facts, not model guesses."""
    if not extraction.is_complaint:
        return "Record the feedback or inquiry; review whether follow-up is needed."
    if extraction.case_status in ("Resolved", "Closed"):
        return "No further action required unless the issue recurs."
    if extraction.case_status == "Escalated":
        return "Prioritize senior review of the reported issue and follow up with the customer."
    if refund_request:
        # No approval/payment implied, even if an amount is in the request.
        return "Review the documented refund request and confirm the appropriate outcome."
    action = extraction.resolution_provided or ""
    if re.search(r"\b(?:booked|scheduled)\b", action, re.I) and re.search(
        r"\b(?:appointment|visit)\b", action, re.I
    ):
        return "Confirm the already scheduled appointment and follow up with the customer."
    return "Review the reported issue and follow up with the customer."


def _money(text: str) -> set[tuple[str, str]]:
    currencies = {"rs": "inr", "rs.": "inr", "₹": "inr", "inr": "inr",
                  "$": "usd", "£": "gbp", "€": "eur"}
    return {(currencies[c.lower()], n.replace(",", ""))
            for c, n in re.findall(r"(?<!\w)(rs\.?|inr|₹|\$|£|€)\s*([\d,]+(?:\.\d+)?)",
                                  text, re.I)}


def finalize_summary(summary: CaseSummary | None, extraction: ComplaintExtraction,
                     document: str, refund_request: str | None = None) -> CaseSummary:
    """Retain model wording when usable; replace known risky claims and fixed facts."""
    overview = f"{extraction.customer_name or 'Customer'}: {extraction.issue_description}"
    issue = extraction.issue_description
    safe = CaseSummary(case_overview=overview, key_issue=issue,
                       action_taken=extraction.resolution_provided or "None",
                       current_status=extraction.case_status,
                       recommended_next_action=recommended_action(extraction, document, refund_request))
    if summary is None:
        return safe

    def supported(value: str) -> bool:
        if not value.strip() or not _money(value) <= _money(document):
            return False
        if re.search(r"\brefund(?:ed|s)?\b", value, re.I):
            if not re.search(r"\brefund(?:ed|s)?\b", document, re.I):
                return False
            if refund_request and not extraction.resolution_provided and re.search(
                r"\b(?:refund(?:ed)?|approved|issued|paid|credited|processed)\b", value, re.I
            ):
                # Keep the explicit source request rather than a potentially misleading paraphrase.
                return False
        return True

    return safe.model_copy(update={
        "case_overview": summary.case_overview if supported(summary.case_overview) else overview,
        "key_issue": summary.key_issue if supported(summary.key_issue) else issue,
    })
