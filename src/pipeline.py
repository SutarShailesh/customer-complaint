"""
Pipeline: load -> extract -> rules in code -> generate -> check, for one file or many.
"""
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable

from langchain_core.runnables import Runnable

from src.loaders import DocumentLoadError, load_document
from src.schemas import ComplaintExtraction, CustomerEmail, DocumentResult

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

    return extraction.model_copy(update=updates) if updates else extraction


def _normalize(value: str) -> str:
    return " ".join(value.lower().split())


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
    body = email.body.lower()
    problems = []
    if document and _copies_customer_text(email.body, document):
        problems.append("copies the customer's own sentences instead of replying")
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
        grounded = ground_extraction(extraction, text)
        fixed = [f for f in ("email", "phone", "supporting_document_available")
                 if getattr(grounded, f) != getattr(extraction, f)]
        if fixed:
            logger.info("%s: grounding corrected %s", path.name, ", ".join(fixed))
        extraction = grounded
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
        problems = check_email(email, extraction, text)
        if problems:
            logger.info("%s: email broke rules (%s), regenerating",
                        path.name, "; ".join(problems))
            try:
                email = chains["email_retry"].invoke(
                    {"extraction": extraction, "document": text,
                     "feedback": _feedback(problems)})
                problems = check_email(email, extraction, text)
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
