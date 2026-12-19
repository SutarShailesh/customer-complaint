# Reviewed output examples (19 December 2026)

These files are reconstructed from the user's Windows Streamlit output and exported report, reviewed against the five original source documents. They are not a new model execution.

- JSON: all ten fields per document transcribed from the provided XLSX; Yes/No converted to booleans and missing fields to null.
- Case summaries: transcribed from the provided Streamlit text.
- Customer emails: 002 and 004 are the actual template drafts. 001 and 003 are **human-reviewed revisions**, removing unsupported request/manager-assignment claims. No email for 005.
- CSV: reconstructed from the unchanged Streamlit XLSX (5 rows, 15 columns, recorded per-file timings and fallback messages). It describes the original Streamlit run, not a new run of the revised emails.
- See run_evidence/ for the original Excel report, screenshot, and Windows run evidence/known issues.

The application source is unchanged. The email guardrail still has a known paraphrase gap. Review all drafts before sending. To generate fresh raw model output locally, run `python main.py --output-dir output` and compare with these examples.
