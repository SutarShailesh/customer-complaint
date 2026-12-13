"""
Pipeline: load -> extract -> business rule -> generate, for one file or many.
"""
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from langchain_core.runnables import Runnable

from src.loaders import DocumentLoadError, load_document
from src.schemas import ComplaintExtraction, DocumentResult

logger = logging.getLogger(__name__)


def normalize_extraction(extraction: ComplaintExtraction) -> ComplaintExtraction:
    """Business rule: an open case that needs escalation becomes 'Escalated'."""
    if extraction.escalation_required and extraction.case_status in ("Open", "In Progress"):
        # model_copy returns a NEW object; the original stays unchanged
        return extraction.model_copy(update={"case_status": "Escalated"})
    return extraction


def process_document(path: str | Path, chains: dict[str, Runnable]) -> DocumentResult:
    """Process one file end to end. Never raises: errors go into the result."""
    path = Path(path)
    result = DocumentResult(source_file=path.name)  # starts as "failed"
    start = time.perf_counter()

    try:
        text = load_document(path)

        extraction = chains["extraction"].invoke({"document": text})
        extraction = normalize_extraction(extraction)
        result.extraction = extraction

        # Compliments and questions: keep the extraction, skip email + summary
        if not extraction.is_complaint:
            result.status = "skipped"
            logger.info("Skipped %s (not a complaint)", path.name)
            return result

        output = chains["generation"].invoke({"extraction": extraction, "document": text})
        result.email = output["email"]
        result.summary = output["summary"]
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