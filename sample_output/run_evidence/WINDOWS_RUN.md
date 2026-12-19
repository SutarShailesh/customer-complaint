# User-supplied Windows run evidence (19 December 2026)

- Python 3.12.10; pytest 9.1.1: **29 passed in 231.85 seconds**, none skipped or failed.
- CLI: Ollama / llama3.2, 2 workers; five files, 4 success, 1 skipped, 0 failed in 226.6 seconds.
- Streamlit: five files, four complaint replies, five summaries; two email template fallbacks (002 and 004).
- The accompanying XLSX and WebP are unchanged user-supplied evidence. The XLSX reflects the Streamlit run; its per-file durations overlap and must not be summed as CLI wall-clock time.
- Live email 001 stated 'as per your request' although the technician booking alone was documented.
- Live email 003 stated 'we have escalated this issue to a manager' although the document only requested escalation. It also acknowledged attached photo/invoice, which were mentioned but not independently inspected. The existing regex guard missed the paraphrased escalation assertion.
- 002 and 004 template drafts correctly distinguish the completed Rs 799 refund from the requested Rs 499 refund.
- Test passes and processing success do not measure factual accuracy. No fresh LLM run was performed while assembling this package.
