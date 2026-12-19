"""
Pipeline: load -> extract -> rules in code -> generate -> check, for one file or many.
"""
from __future__ import annotations

import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from langchain_core.runnables import Runnable

from src.loaders import DocumentLoadError, load_document
from src.schemas import ComplaintExtraction, CustomerEmail, DocumentResult
from src.summary_guard import finalize_summary

logger = logging.getLogger(__name__)

# Words that show a file really is attached ("Attachments: ...", "I have enclosed ...")
_ATTACHMENT_WORDS = re.compile(r"attach|enclos", re.IGNORECASE)
_EMAIL_PATTERN = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")

INTERNAL_LABELS = tuple(
    label for name in ComplaintExtraction.model_fields if "_" in name
    for label in (name, name.replace("_", " ")))

# Fixed, safe status sentences for the template email (nothing is invented)
STATUS_MESSAGES = {
    "Open": "We have received your complaint and our team is reviewing it.",
    "In Progress": "Our team is working on this issue.",
    "Resolved": "Our records show that this issue has been resolved.",
    "Escalated": "Your complaint requires senior review.",
    "Closed": "This case is now closed.",
}


# ---------- rules in code (the LLM is not trusted with these) ----------

def normalize_extraction(extraction: ComplaintExtraction) -> ComplaintExtraction:
    """Business rule: an open case that needs escalation becomes 'Escalated'."""
    if extraction.escalation_required and extraction.case_status in ("Open", "In Progress"):
        # model_copy returns a NEW object; the original stays unchanged
        return extraction.model_copy(update={"case_status": "Escalated"})
    return extraction


def _digits(value: str) -> str:
    return re.sub(r"\D", "", value)


def ground_extraction(extraction: ComplaintExtraction, text: str) -> ComplaintExtraction:
    """Grounding checks: values the LLM copies must really be in the document.
    - email: must appear in the text; otherwise use the only email in the text, or null
    - phone: its digits must appear in the text; otherwise null
    - attachment: no attachment claim unless the text mentions one
    These only correct or remove values, using the document itself; nothing is invented."""
    updates = {}

    emails_in_text = {e.lower(): e for e in _EMAIL_PATTERN.findall(text)}
    if extraction.email and extraction.email.lower() not in emails_in_text:
        # e.g. LLM typo "rahl.verma@..." while the document says "rahul.verma@..."
        updates["email"] = next(iter(emails_in_text.values())) if len(emails_in_text) == 1 else None

    if extraction.phone:
        phone_digits = _digits(extraction.phone)
        if not phone_digits or phone_digits not in _digits(text):
            updates["phone"] = None

    if extraction.supporting_document_available and not _ATTACHMENT_WORDS.search(text):
        updates["supporting_document_available"] = False

    # Explicit action fields take precedence over a model paraphrase or a request.
    action = re.search(r"(?im)^Action Taken:[ \t]*(.*(?:\n(?![\w ]+:)[^\n]+)*)", text)
    if action:
        value = " ".join(action.group(1).split())
        updates["resolution_provided"] = None if value.lower().rstrip(".") in (
            "", "none", "n/a", "no action taken", "pending", "not provided") else value
    elif extraction.resolution_provided and (
        _normalize(extraction.resolution_provided) not in _normalize(text)
        or re.search(r"\b(?:great service|keep it up|would like|request(?:ed)?|please)\b",
                     extraction.resolution_provided, re.I)
    ):
        updates["resolution_provided"] = None

    # For positive feedback, retain the reported action rather than the praise.
    if not extraction.is_complaint and not action:
        reported_action = re.search(
            r"\b(?:who |agent |team )(fixed|restored|resolved|repaired|reset|replaced)\b[^.!?]*",
            " ".join(text.split()), re.I)
        if reported_action:
            updates["resolution_provided"] = " ".join(
                reported_action.group(0).removeprefix("who ").split())

    # An explicit delivery-delay subject identifies the primary issue, even if
    # the requested remedy is a refund. Leave ambiguous subjects to the LLM.
    if extraction.is_complaint and extraction.complaint_category == "Billing":
        subject = re.search(r"(?im)^Subject:[ \t]*(.+)$", text)
        if subject and re.fullmatch(
            r"(?:(?:late|delayed) (?:order )?delivery|"
            r"(?:order|package|shipment) delivered (?:\d+ days? )?late|"
            r"delivery (?:was |is )?delayed)[.!]?",
            subject.group(1).strip(), re.I
        ):
            updates["complaint_category"] = "Delivery"

    # Preserve explicit refund requests (including charge/amount) if the model omitted them.
    request = _refund_request(text)
    if request:
        issue = extraction.issue_description
        # Use the source description rather than a contradictory model paraphrase.
        description = re.search(r"(?ims)^Description:[ \t]*(.*?)(?=\n[\w ]+:|\Z)", text)
        if description:
            updates["issue_description"] = " ".join(description.group(1).split())
        elif _normalize(request) not in _normalize(issue):
            updates["issue_description"] = f"{issue.rstrip('.')}. {request}"

    return extraction.model_copy(update=updates) if updates else extraction


def _normalize(value: str) -> str:
    return " ".join(value.lower().split())


def _refund_request(text: str) -> str | None:
    """Find a sentence explicitly requesting a refund, not confirming a payment."""
    for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Za-z])|\n(?=[\w ]+:)", text):
        if re.search(r"\brefund\b", sentence, re.I) and re.search(
            r"\b(?:would like|request(?:ing)?|want|please|ask(?:ing)?|seeking)\b", sentence, re.I
        ):
            return sentence.strip()
    return None


def _currency_amounts(text: str) -> set[str]:
    return {amount.replace(",", "") for amount in re.findall(
        r"(?:rs\.?|inr|₹)\s*([\d,]+(?:\.\d+)?)", text, re.I
    )}


def _confirmed_refund(action: str) -> tuple[str, str] | None:
    """Capture only an explicit completed refund with amount and date."""
    for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Za-z])", action):
        if re.search(r"\b(?:not|never|pending|will|would|may|if|requested|to be)\b", sentence, re.I):
            continue
        match = re.search(
            r"\brefunded\s+(?:rs\.?|inr|₹)\s*([\d,]+(?:\.\d+)?)"
            r"\s+on\s+(\d{1,2}\s+[A-Za-z]+(?:\s+\d{4})?)\b",
            sentence, re.I
        )
        if match:
            return match.group(1), match.group(2)
    return None


def _copies_customer_text(body: str, document: str, min_words: int = 6) -> bool:
    """True if a whole sentence of 6+ words from the document appears word for word
    in the email. Only words made of letters count, so quoting a table row
    ("ORD-7781 | Office chair | ...") is allowed."""
    body = _normalize(body)
    for piece in re.split(r"[.!?\n]", document):
        piece = _normalize(re.sub(r"^\s*[\w ]+:", "", piece))  # drop "Description:" style labels
        if len(re.findall(r"[a-z]+", piece)) >= min_words and piece in body:
            return True
    return False


def check_email(email: CustomerEmail, extraction: ComplaintExtraction,
                document: str = "") -> list[str]:
    """Email guardrail: hard rules checked in code. Returns problems (empty list = OK)."""
    body = f"{email.subject}\n{email.body}".lower()
    problems = []
    if document and _copies_customer_text(email.body, document):
        problems.append("copies the customer's own sentences instead of replying")
    if extraction.case_status != "Resolved" and re.search(r"\bresolved\b", body):
        problems.append("says 'resolved' but case is not Resolved")
    action = extraction.resolution_provided or ""
    confirmed = _confirmed_refund(action)
    request = _refund_request(document or extraction.issue_description)
    request_amounts = _currency_amounts(request or "")
    if confirmed:
        amount, date = confirmed
        if ("refund" not in body or amount.replace(",", "") not in _currency_amounts(body)
                or _normalize(date) not in _normalize(body)
                or not re.search(r"\b(?:refunded|issued|processed|credited|received|paid)\b", body)):
            problems.append("omits the documented refund amount or date")
    elif request and len(request_amounts) == 1:
        if "refund" not in body or not request_amounts <= _currency_amounts(body):
            problems.append("omits the requested refund amount")

    if "refund" in body:
        refunded = bool(re.search(r"\b(?:refunded|refund (?:was |has been )?(?:issued|processed|received|paid))\b", action, re.I))
        requested = bool(request)
        if refunded and re.search(
            r"\b(?:another refund|additional refund|will (?:issue|process|send|pay|refund)|refund is on its way)\b",
            body):
            problems.append("promises an additional or unsupported refund")
        if not refunded:
            # A request may be acknowledged, never promised or represented as paid.
            acknowledgement = re.search(
                r"\b(?:refund request|request for (?:a |the )?refund|requested (?:a |the )?refund)\b", body)
            unsafe = re.search(
                r"\b(?:approved|issued|processed|credited|paid|refunded|guarantee|will|shall|on its way)\b", body)
            if not (requested and acknowledgement and not unsafe):
                problems.append("mentions a refund the case does not support")
        # An amount mentioned in a refund response must be supported by the source.
        source = document or f"{extraction.issue_description} {action}"
        if not _currency_amounts(body) <= _currency_amounts(source):
            problems.append("mentions an unsupported refund amount")
    if extraction.case_status == "Escalated" and not action and re.search(
        r"\b(?:assigned|passed|forwarded|escalated)\s+to\s+(?:a |the |our )?(?:senior|manager)",
        body
    ):
        problems.append("claims an undocumented manager assignment")
    if re.search(r"\b(?:we (?:have )?(?:attached|enclosed)|please find attached)\b", body):
        problems.append("claims the company attached a document")
    if re.search(r"\b(?:visit|appointment)\b", action, re.I) and re.search(
        r"\b(?:booked|scheduled)\b", action, re.I
    ) and re.search(r"\b(?:visit|appointment)\b", body):
        if re.search(r"\b(?:visit|appointment)\b[^.!?]{0,90}\b(?:in progress|completed|already occurred)\b", body):
            problems.append("claims an unconfirmed appointment has started or finished")
    if any(label in body for label in INTERNAL_LABELS):
        problems.append("mentions an internal label")
    if not email.body.rstrip().endswith("Customer Support Team"):
        problems.append("missing 'Customer Support Team' sign-off")
    return problems


def safe_template_email(extraction: ComplaintExtraction, document: str = "") -> CustomerEmail:
    """Last-resort email with verified refund details and neutral status wording."""
    lines = [f"Dear {extraction.customer_name or 'Customer'},", "",
             "Thank you for contacting us about your concerns.", ""]
    request = _refund_request(document or extraction.issue_description)
    confirmed = _confirmed_refund(extraction.resolution_provided or "")
    if confirmed:
        amount, date = confirmed
        lines += [f"A refund of Rs {amount} was issued on {date}.", ""]
    elif request:
        amounts = _currency_amounts(request)
        # Do not guess which amount is requested when several are present.
        amount = f" of Rs {next(iter(amounts))}" if len(amounts) == 1 else ""
        if extraction.complaint_category == "Delivery":
            issue = "delivery delay" if re.search(
                r"\b(?:late|delay(?:ed)?)\b", document or extraction.issue_description, re.I
            ) else "delivery issue"
            lines += [f"We apologize for the {issue}.", ""]
        lines += [f"We acknowledge your refund request{amount}.", ""]
    elif re.search(r"\b(?:visit|appointment)\b", extraction.resolution_provided or "", re.I) and re.search(
        r"\b(?:booked|scheduled)\b", extraction.resolution_provided or "", re.I
    ):
        lines += ["Our records show that an appointment has been scheduled.", ""]
    elif extraction.escalation_required:
        if re.search(r"\bsafety risk\b", document or extraction.issue_description, re.I):
            lines += ["We take the reported safety concern seriously.", ""]
        else:
            lines += ["We take your concerns seriously.", ""]
    # Avoid quoting customer text or promising unsupported resolutions in the fallback.
    lines += [STATUS_MESSAGES[extraction.case_status], "", "Customer Support Team"]
    return CustomerEmail(subject="Update on your complaint", body="\n".join(lines))


def _feedback(problems: list[str]) -> str:
    """Extra prompt text telling the LLM which rules its last email broke."""
    rules = "\n".join(f"- {p}" for p in problems)
    return (f"\n\nYour previous email broke these rules:\n{rules}\n"
            "Write a new email that follows every rule.")


# ---------- one document ----------

def process_document(path: str | Path, chains: dict[str, Runnable]) -> DocumentResult:
    """Process one file end to end. Never raises: errors go into the result."""
    path = Path(path)
    result = DocumentResult(source_file=path.name)  # starts as "failed"
    start = time.perf_counter()

    try:
        text = load_document(path)

        extraction = chains["extraction"].invoke({"document": text})
        extraction = normalize_extraction(extraction)
        grounded = ground_extraction(extraction, text)
        fixed = [f for f in ("email", "phone", "supporting_document_available",
                             "issue_description", "resolution_provided", "complaint_category")
                 if getattr(grounded, f) != getattr(extraction, f)]
        if fixed:
            logger.info("%s: grounding corrected %s", path.name, ", ".join(fixed))
        extraction = grounded
        result.extraction = extraction

        # Non-complaints skip only the customer email, not the management summary.
        if not extraction.is_complaint:
            summary = chains["summary"].invoke({"extraction": extraction, "document": text})
            result.summary = finalize_summary(summary, extraction, text, _refund_request(text))
            if summary is None:
                result.error = "Template summary used; structured summary parsing failed after retries"
                logger.warning("%s: %s", path.name, result.error)
            result.status = "skipped"
            logger.info("Skipped %s (not a complaint)", path.name)
            return result

        output = chains["generation"].invoke({"extraction": extraction, "document": text})

        # Facts are copied in code: never trust the LLM to copy them
        result.summary = finalize_summary(output["summary"], extraction, text, _refund_request(text))
        if output["summary"] is None:
            result.error = "Template summary used; structured summary parsing failed after retries"
            logger.warning("%s: %s", path.name, result.error)

        # Guardrail with self-correction: check -> retry with feedback -> safe template
        email = output["email"]
        problems = check_email(email, extraction, text) if email else ["structured email parsing failed"]
        if problems:
            logger.info("%s: email broke rules (%s), regenerating",
                        path.name, "; ".join(problems))
            try:
                email = chains["email_retry"].invoke(
                    {"extraction": extraction, "document": text,
                     "feedback": _feedback(problems)})
                problems = check_email(email, extraction, text) if email else ["structured email parsing failed after retries"]
            except Exception as e:  # a failed fix attempt must not fail the whole document
                logger.warning("%s: email retry failed: %s", path.name, e)
        if problems:
            logger.warning("%s: email still broke rules (%s), using template",
                           path.name, "; ".join(problems))
            email = safe_template_email(extraction, text)
            result.error = "; ".join(filter(None, [result.error, "Template email used; LLM draft broke: " + "; ".join(problems)]))
        result.email = email

        result.status = "success"
        logger.info("Processed %s", path.name)

    except DocumentLoadError as e:
        # Expected problem with the file itself: short message, no stack trace
        result.error = f"Load error: {e}"
        logger.error("Could not load %s: %s", path.name, e)
    except Exception as e:
        # Anything else (LLM down, bad JSON...): log the full stack trace
        result.error = f"{type(e).__name__}: {e}"
        logger.exception("Failed to process %s", path.name)
    finally:
        # Runs on success, skip and failure, even after "return" above
        result.duration_sec = round(time.perf_counter() - start, 2)

    return result


# ---------- many documents ----------

def process_batch(paths: list[Path], chains: dict[str, Runnable], max_workers: int = 4,
                  on_done: Callable[[DocumentResult, int, int], None] | None = None,
                  ) -> list[DocumentResult]:
    """Process many files at the same time using a thread pool.

    on_done(result, done, total) is optional and is called after each file,
    e.g. to update a progress bar. It runs in the calling thread (this loop),
    not in a worker thread, so it can safely update a UI.
    """
    results: list[DocumentResult] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(process_document, p, chains) for p in paths]
        # as_completed yields each future as soon as it finishes (any order)
        for future in as_completed(futures):
            # never raises: process_document catches every error itself
            results.append(future.result())
            if on_done:
                on_done(results[-1], len(results), len(paths))
    # finish order is random, so sort to get a stable report
    return sorted(results, key=lambda r: r.source_file)
