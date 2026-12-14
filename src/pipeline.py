"""
Pipeline: load -> extract -> rules in code -> generate -> check, for one file or many.
"""
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from langchain_core.runnables import Runnable

from src.loaders import DocumentLoadError, load_document
from src.schemas import ComplaintExtraction, CustomerEmail, DocumentResult

logger = logging.getLogger(__name__)

# Words that show a file really is attached ("Attachments: ...", "I have enclosed ...")
_ATTACHMENT_WORDS = re.compile(r"attach|enclos", re.IGNORECASE)

INTERNAL_LABELS = ("case status", "case_status", "escalation_required", "complaint_category")

# Fixed, safe status sentences for the template email (nothing is invented)
STATUS_MESSAGES = {
    "Open": "We have received your complaint and our team is reviewing it.",
    "In Progress": "Our team is working on this issue.",
    "Resolved": "Our records show that this issue has been resolved.",
    "Escalated": "Your case has been passed to a senior team member for review.",
    "Closed": "This case is now closed.",
}


# ---------- rules in code (the LLM is not trusted with these) ----------

def normalize_extraction(extraction: ComplaintExtraction) -> ComplaintExtraction:
    """Business rule: an open case that needs escalation becomes 'Escalated'."""
    if extraction.escalation_required and extraction.case_status in ("Open", "In Progress"):
        # model_copy returns a NEW object; the original stays unchanged
        return extraction.model_copy(update={"case_status": "Escalated"})
    return extraction


def ground_extraction(extraction: ComplaintExtraction, text: str) -> ComplaintExtraction:
    """Grounding check: no attachment claim unless the text mentions one.
    It only turns True into False; it never invents a True."""
    if extraction.supporting_document_available and not _ATTACHMENT_WORDS.search(text):
        return extraction.model_copy(update={"supporting_document_available": False})
    return extraction


def check_email(email: CustomerEmail, extraction: ComplaintExtraction) -> list[str]:
    """Email guardrail: hard rules checked in code. Returns problems (empty list = OK)."""
    body = email.body.lower()
    problems = []
    if extraction.case_status != "Resolved" and re.search(r"\bresolved\b", body):
        problems.append("says 'resolved' but case is not Resolved")
    if "refund" in body and "refund" not in (extraction.resolution_provided or "").lower():
        problems.append("mentions a refund the case does not support")
    if any(label in body for label in INTERNAL_LABELS):
        problems.append("mentions an internal label")
    if not email.body.rstrip().endswith("Customer Support Team"):
        problems.append("missing 'Customer Support Team' sign-off")
    return problems


def safe_template_email(extraction: ComplaintExtraction) -> CustomerEmail:
    """Last-resort email built only from extracted facts: no LLM, nothing invented."""
    lines = [f"Dear {extraction.customer_name or 'Customer'},", "",
             "Thank you for contacting us about the following issue: "
             f"{extraction.issue_description}", ""]
    if extraction.resolution_provided:
        lines += [f"Action taken so far: {extraction.resolution_provided}", ""]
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
        extraction = ground_extraction(extraction, text)
        result.extraction = extraction

        # Compliments and questions: keep the extraction, skip email + summary
        if not extraction.is_complaint:
            result.status = "skipped"
            logger.info("Skipped %s (not a complaint)", path.name)
            return result

        output = chains["generation"].invoke({"extraction": extraction, "document": text})

        # Facts are copied in code: never trust the LLM to copy them
        result.summary = output["summary"].model_copy(update={
            "action_taken": extraction.resolution_provided or "None",
            "current_status": extraction.case_status,
        })

        # Guardrail with self-correction: check -> retry with feedback -> safe template
        email = output["email"]
        problems = check_email(email, extraction)
        if problems:
            logger.info("%s: email broke rules (%s), regenerating",
                        path.name, "; ".join(problems))
            try:
                email = chains["email_retry"].invoke(
                    {"extraction": extraction, "document": text,
                     "feedback": _feedback(problems)})
                problems = check_email(email, extraction)
            except Exception as e:  # a failed fix attempt must not fail the whole document
                logger.warning("%s: email retry failed: %s", path.name, e)
        if problems:
            logger.warning("%s: email still broke rules (%s), using template",
                           path.name, "; ".join(problems))
            email = safe_template_email(extraction)
            result.error = "Template email used; LLM draft broke: " + "; ".join(problems)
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

def process_batch(paths: list[Path], chains: dict[str, Runnable],
                  max_workers: int = 4) -> list[DocumentResult]:
    """Process many files at the same time using a thread pool."""
    results: list[DocumentResult] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(process_document, p, chains) for p in paths]
        # as_completed yields each future as soon as it finishes (any order)
        for future in as_completed(futures):
            # never raises: process_document catches every error itself
            results.append(future.result())
    # finish order is random, so sort to get a stable report
    return sorted(results, key=lambda r: r.source_file)
