"""
Reporting: write per-document output files and the final CSV report.
"""
import csv
from pathlib import Path

from src.schemas import DocumentResult

# Column order of final_report.csv (15 columns)
REPORT_COLUMNS = [
    "source_file", "status", "customer_name", "email", "phone",
    "complaint_category", "case_status", "is_complaint", "escalation_required",
    "supporting_document_available", "issue_description", "resolution_provided",
    "recommended_next_action", "duration_sec", "error",
]


def _yes_no(value: bool) -> str:
    return "Yes" if value else "No"


def _write(path: Path, text: str) -> None:
    """Create the folder if needed, then write UTF-8 text."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def write_document_outputs(result: DocumentResult, output_dir: Path) -> None:
    """Write JSON, email and summary files for one document (only what exists)."""
    stem = Path(result.source_file).stem  # "complaint_001_broadband.pdf" -> "complaint_001_broadband"

    if result.extraction:
        _write(output_dir / "structured_data" / f"{stem}.json",
               result.extraction.model_dump_json(indent=2))

    if result.email:
        _write(output_dir / "customer_emails" / f"{stem}.txt",
               f"Subject: {result.email.subject}\n\n{result.email.body}\n")

    if result.summary:
        # "case_overview" -> "Case Overview: ..."
        lines = [f"{key.replace('_', ' ').title()}: {value}"
                 for key, value in result.summary.model_dump().items()]
        _write(output_dir / "case_summaries" / f"{stem}.txt", "\n".join(lines) + "\n")


def _report_row(result: DocumentResult) -> dict:
    """Turn one result into one CSV row (empty strings where data is missing)."""
    row = {col: "" for col in REPORT_COLUMNS}
    row.update(
        source_file=result.source_file,
        status=result.status,
        duration_sec=result.duration_sec,
        error=result.error or "",
    )

    ext = result.extraction
    if ext:
        row.update(
            customer_name=ext.customer_name or "",
            email=ext.email or "",
            phone=ext.phone or "",
            complaint_category=ext.complaint_category,
            case_status=ext.case_status,
            is_complaint=_yes_no(ext.is_complaint),
            escalation_required=_yes_no(ext.escalation_required),
            supporting_document_available=_yes_no(ext.supporting_document_available),
            issue_description=ext.issue_description,
            resolution_provided=ext.resolution_provided or "",
        )

    if result.summary:
        row["recommended_next_action"] = result.summary.recommended_next_action

    return row


def write_final_report(results: list[DocumentResult], output_dir: Path) -> Path:
    """Write final_report.csv with one row per document."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "final_report.csv"
    # newline=""  -> no blank lines between rows on Windows
    # utf-8-sig   -> Excel opens names and symbols correctly
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=REPORT_COLUMNS)
        writer.writeheader()
        for result in results:
            writer.writerow(_report_row(result))
    return path


def write_outputs(results: list[DocumentResult], output_dir: str | Path) -> Path:
    """Write every output file. Returns the CSV path."""
    output_dir = Path(output_dir)
    for result in results:
        write_document_outputs(result, output_dir)
    return write_final_report(results, output_dir)