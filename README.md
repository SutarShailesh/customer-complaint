# AI Customer Complaint & Case Processing System

A GenAI document-processing workflow that reads customer complaint documents (`.txt`, `.pdf`, `.docx`), extracts structured case data with an LLM, generates a customer reply email for each complaint and an internal management summary for every successfully extracted document, and writes a consolidated CSV report.

Built for the **GenAI Development Program – Final Evaluation, Project 1: AI-Powered Document Processing & Business Workflow**.

- **Presentation:** [docs/Customer_Complaint_ShaileshSutar.pptx](docs/Customer_Complaint_ShaileshSutar.pptx)
- **Demo video (5 min, live run):** [docs/Customer_Complaint_ShaileshSutar.mp4](docs/Customer_Complaint_ShaileshSutar.mp4)

---

## Problem Statement

Support teams receive complaints as mixed documents: PDFs, Word files and plain-text emails. For each one, someone must read it, record the customer's details, decide whether it needs escalation, write a reply and brief management. Done by hand, this is slow and inconsistent, and important details get missed.

## Solution Overview

For every document in `data/`, the system:

1. **Loads** the file and extracts its text (TXT, PDF, and DOCX including tables).
2. **Extracts** 10 fields with an LLM into a validated Pydantic model.
3. **Applies business rules in code**: escalation and source grounding (contact, attachments, refund request and actual action).
4. **Skips only the customer email** for non-complaints, such as compliments; generates their management summary.
5. **Generates** the customer email and internal case summary **in parallel** for complaints; the summary-only chain handles non-complaints.
6. **Checks** email drafts and summary amounts/refund wording; chooses the next action in Python using the case status and documented facts. If a rule is broken, it **regenerates** the email once with feedback; if the email is still wrong, it falls back to a **safe template** built only from the extracted facts.
7. **Writes** JSON and TXT outputs plus one row per document in `final_report.csv`.

There are two entry points that share the same pipeline:

- `main.py`, a command-line batch run.
- `app.py`, a Streamlit upload page with CSV and Excel downloads.

---

## Architecture

```mermaid
flowchart TD
    U1["main.py - CLI"] --> B
    U2["app.py - Streamlit"] --> B
    A["data/ folder<br/>.txt .pdf .docx"] --> B["process_batch<br/>ThreadPoolExecutor"]
    B --> D["load_document<br/>one reader per file type"]
    D --> E["Extraction chain<br/>prompt → LLM → PydanticOutputParser"]
    E --> F["Rules in code<br/>escalation + source grounding"]
    F --> G{"Is it a complaint?"}
    G -- No --> H["Summary-only chain<br/>status = skipped; no email"]
    G -- Yes --> I["RunnableParallel"]
    I --> J["Email chain"]
    I --> K["Summary chain"]
    J --> L["Email guardrail<br/>retry with feedback, then safe template"]
    K --> M["Summary guard<br/>action, status + recommended next action<br/>template if parsing fails"]
    L --> N["DocumentResult"]
    M --> N
    H --> M
    N --> O["reporting.py"]
    O --> P["structured_data/*.json"]
    O --> Q["customer_emails/*.txt"]
    O --> R["case_summaries/*.txt"]
    O --> S["final_report.csv"]
```

Each LLM step is its own chain: `prompt | llm | parser`, retried on bad JSON. The LLM comes from a provider factory (`llm.py`) that supports Ollama (the default), OpenAI and Gemini.

### Modules

| Module                 | Responsibility                                                                                                                          |
| ---------------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| `src/config.py`        | Loads `.env`; holds a frozen `Settings` dataclass and the default model per provider                                                    |
| `src/schemas.py`       | Pydantic models: `ComplaintExtraction`, `CustomerEmail`, `CaseSummary`, `DocumentResult`                                                |
| `src/loaders.py`       | TXT, PDF and DOCX readers, `DocumentLoadError`, file discovery, splitting a TXT into complaint records                                  |
| `src/prompts.py`       | Three prompt templates (extraction, email, summary)                                                                                     |
| `src/llm.py`           | `get_llm()` factory: lazy imports, JSON mode for Ollama, optional rate limiter                                                          |
| `src/chains.py`        | Extraction chain plus parallel email and summary chains, retry on parse errors                                                          |
| `src/summary_guard.py` | Selects a source-based next action, checks summary refund/amount wording, and creates a fallback summary on parse failure               |
| `src/pipeline.py`      | Rules in code (escalation, attachment grounding), email guardrail with retry and safe template, `process_document()`, `process_batch()` |
| `src/reporting.py`     | JSON, email and summary files plus `final_report.csv` (15 columns)                                                                      |
| `main.py`              | CLI: argparse, logging, exit codes                                                                                                      |
| `app.py`               | Streamlit upload page                                                                                                                   |

---

## Tech Stack

| Area                  | Tools                                                                                                   |
| --------------------- | ------------------------------------------------------------------------------------------------------- |
| Language              | Python 3.10+ (verified on Windows Python 3.12.10)                                                       |
| LLM framework         | LangChain (`langchain-core`, `langchain-ollama`, optional `langchain-openai`, `langchain-google-genai`) |
| LLM                   | Ollama with `llama3.2` (local and free); OpenAI or Gemini optional                                      |
| Structured output     | Pydantic v2 + `PydanticOutputParser`                                                                    |
| Document reading      | `pypdf`, `python-docx`                                                                                  |
| Configuration         | `python-dotenv`                                                                                         |
| UI                    | Streamlit, pandas, openpyxl (Excel export)                                                              |
| Testing               | pytest                                                                                                  |
| Sample data           | reportlab (PDF generation)                                                                              |
| Engineering practices | Git, logging, environment variables                                                                     |

---

## Project Structure

```text
customer-complaint/
├── main.py                  # CLI entry point
├── app.py                   # Streamlit upload page
├── requirements.txt
├── pytest.ini
├── .env.example             # copy to .env
├── .gitignore
├── .gitattributes           # keeps PDF/DOCX files binary in git
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── schemas.py
│   ├── loaders.py
│   ├── prompts.py
│   ├── llm.py
│   ├── chains.py
│   ├── pipeline.py
│   ├── summary_guard.py
│   └── reporting.py
├── scripts/
│   └── make_sample_data.py  # recreates the 5 sample documents
├── tests/
│   ├── conftest.py
│   ├── test_pipeline.py     # core tests (offline + real LLM)
│   └── test_summary_guard.py # summary, email and fallback regression tests
├── data/                    # sample input documents
├── docs/                    # presentation and demo video
└── sample_output/           # reviewed examples + original run evidence
```

---

## Setup

**Prerequisites:** Python 3.10+, Git and [Ollama](https://ollama.com).

Run these in Windows PowerShell:

```powershell
git clone https://github.com/SutarShailesh/customer-complaint.git
cd customer-complaint

python -m venv myenv
.\myenv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

Copy-Item .env.example .env
ollama pull llama3.2
```

On macOS or Linux, use `source myenv/bin/activate` and `cp .env.example .env` instead.

If `data/` is empty, recreate the sample documents:

```powershell
python scripts\make_sample_data.py
```

---

## Environment Variables

Set these in `.env`. Command-line options override them.

| Variable              | Default                  | Purpose                                                    |
| --------------------- | ------------------------ | ---------------------------------------------------------- |
| `LLM_PROVIDER`        | `ollama`                 | `ollama`, `openai` or `gemini`                             |
| `LLM_MODEL`           | provider default         | `llama3.2`, `gpt-4o-mini` or `gemini-3.5-flash-lite`       |
| `LLM_TEMPERATURE`     | `0`                      | `0` gives the most predictable output (not sent to Gemini) |
| `DATA_DIR`            | `data`                   | Input folder (top level only)                              |
| `OUTPUT_DIR`          | `output`                 | Output folder                                              |
| `MAX_WORKERS`         | `4`                      | Documents processed in parallel                            |
| `MAX_RETRIES`         | `2`                      | Extra attempts when the LLM returns invalid JSON           |
| `REQUESTS_PER_MINUTE` | `0`                      | LLM call limit across all threads (`0` means no limit)     |
| `LOG_LEVEL`           | `INFO`                   | `DEBUG`, `INFO`, `WARNING` or `ERROR`                      |
| `OLLAMA_BASE_URL`     | `http://localhost:11434` | Address of the Ollama server                               |
| `OPENAI_API_KEY`      | empty                    | Only for `LLM_PROVIDER=openai`                             |
| `GOOGLE_API_KEY`      | empty                    | Only for `LLM_PROVIDER=gemini`                             |

`.env` is in `.gitignore`. API keys are never committed.

---

## How to Run

Make sure Ollama is running first; `ollama list` should show `llama3.2`.

### Command line

```powershell
python main.py                           # settings from .env
python main.py --workers 2               # 2 documents at a time
python main.py --model llama3.1:8b       # another Ollama model (pull it first)
python main.py --data-dir data --output-dir output
python main.py --help
```

Progress is logged to the console and to `logs/app.log`.

| Exit code | Meaning                                                                                                                                             |
| --------- | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| `0`       | All documents processed or skipped                                                                                                                  |
| `1`       | At least one document failed, no supported files were found, or the outputs could not be written (for example, `final_report.csv` is open in Excel) |
| `2`       | Startup failed: missing folder, bad setting, missing API key, missing package, Ollama not running, or model not pulled                              |

### Web app

```powershell
streamlit run app.py
```

This opens `http://localhost:8501`. Upload documents and click **Process**. You can then view the results table and each document's extraction, email and summary, and download the report as CSV or Excel.

### Tests

```powershell
pytest -v                  # all 29 tests; the 5 live tests need Ollama
pytest -v -m "not llm"     # the 24 offline tests
```

- **24 offline tests:** the escalation rule, grounding (email, phone, attachment, refund request, real action vs praise), the email guardrail (copied sentences, false attachment/appointment claims, refund wording), the safe template email, the summary guard (invented refunds and amounts), loading all 3 formats, empty and unsupported files, TXT splitting, summary-only routing for non-complaints, and the retry-then-template fallback.
- **5 tests with the real LLM** (marked `llm`): valid extraction, compliment skipped, a bad file not stopping the batch, CSV and JSON counts, and live delivery/refund details. They share one batch run (a few minutes) and are skipped automatically if Ollama is not running or the model is not pulled.

---

## Sample Inputs

`data/` contains 5 documents. Each one tests a different path through the workflow:

| File                               | Format | Scenario                                             | What it tests                                                       |
| ---------------------------------- | ------ | ---------------------------------------------------- | ------------------------------------------------------------------- |
| `complaint_001_broadband.pdf`      | PDF    | Internet keeps dropping; technician visit booked     | Technical Issue, In Progress, attachment mentioned                  |
| `complaint_002_double_charge.pdf`  | PDF    | Charged twice, already refunded; no phone            | Billing, Resolved, null phone                                       |
| `complaint_003_blender.txt`        | TXT    | Blender cracked; customer demands a manager          | Product Defect; status Open → **Escalated** by the business rule    |
| `complaint_004_late_delivery.docx` | DOCX   | Express order 10 days late; order details in a table | Delivery, Open, DOCX table reading, refund request not promised     |
| `complaint_005_compliment.pdf`     | PDF    | Thank-you note                                       | Not a complaint → **skipped** (JSON + management summary, no email) |

---

## Sample Outputs and Verified Results

`sample_output/` contains reviewed examples reconstructed from the 19 December 2026 Windows Streamlit run and report. See `sample_output/PROVENANCE.md` for the distinction between raw evidence and reviewed text.

```text
sample_output/
├── structured_data/      # 5 JSON files, 10 fields each
├── customer_emails/      # 4 drafts (001 and 003 human-reviewed)
├── case_summaries/       # 5 summaries, 5 fields each
├── final_report.csv      # 5 records, 15 columns (from Streamlit XLSX)
├── PROVENANCE.md
└── run_evidence/         # original XLSX, screenshot and run notes
```

### Verified Windows execution (19 December 2026)

| Measure                  | Actual result                                   |
| ------------------------ | ----------------------------------------------- |
| Runtime                  | Python 3.12.10, Ollama llama3.2                 |
| pytest                   | 29 passed, 0 skipped, 0 failed (231.85 seconds) |
| CLI                      | 5 files, 4 success, 1 skipped, 0 failed         |
| CLI elapsed time         | 226.6 seconds with 2 workers                    |
| Streamlit                | 5 structured records, 4 emails, 5 summaries     |
| Streamlit email fallback | 2 of 4 drafts (002 and 004)                     |
| Consolidated report      | 5 rows, 15 columns                              |

The demo video in `docs/` records a later run (20 December 2026, Python 3.14.2): 24 offline tests passed, and the CLI processed 5 files in 205.0 seconds with 4 workers (4 success, 1 skipped, 0 failed).
The skipped document is positive feedback: its extraction and management summary are retained, and no complaint email is drafted. The two fallback emails were successful outputs. The test pass rate is not an AI accuracy metric. A source review identified unsupported wording in the raw broadband and blender emails; the reviewed examples correct it, but the source guardrail still needs improvement. No new LLM run was performed to assemble these examples.

---

## Key Design Decisions

- **Three focused chains instead of one big LLM call.** Extraction runs first; the email and summary depend on it, so they run **in parallel** with `RunnableParallel` for complaints. The summary-only chain is used for non-complaints. Small, focused prompts are easier to control and to test.
- **Pydantic as the contract.** `Literal` types restrict category and status values, and `Field` descriptions are sent to the LLM through `format_instructions`, so the schema doubles as part of the prompt. Invalid output raises an error instead of passing bad data along.
- **Retry only on parse errors.** `with_retry` covers `OutputParserException`, with `max_retries + 1` attempts in total. Exhausted email/summary parse retries trigger separate recorded template fallbacks. Extraction failure or provider errors still fail the file.
- **Facts and hard rules live in code, not in prompts.** A small model does not follow every prompt rule, so:
  - **Escalation rule:** `escalation_required` with status Open or In Progress becomes **Escalated**.
  - **Summary facts:** `action_taken` and `current_status` are copied from the extraction.
  - **Summary guard:** the recommended next action is chosen in Python from status and documented facts. Known unsupported monetary/refund claims in overview and key issue are replaced with grounded extraction wording.
  - **Attachment grounding:** `supporting_document_available` is set to False when the text never mentions an attachment.
  - **Email guardrail with self-correction:** a false "resolved", an unsupported refund, a claim that we attached a file, copied customer sentences, internal labels or a missing sign-off triggers one regeneration, with the broken rules added to the prompt. If the email is still wrong, a safe template email is built from the extracted facts, and the CSV notes it.
- **Fail fast at startup.** Settings, the data folder, API keys, Ollama availability and whether the model is pulled are all checked before any document is processed, giving exit code 2 with a clear message.
- **Per-document error isolation.** `process_document()` never raises. Each result starts as `failed`, and its duration is recorded in `finally`. One bad file never stops the batch, and every file gets a CSV row.
- **Threads for I/O-bound work.** The pipeline can process documents concurrently. Throughput depends on model and hardware. The Windows CLI run processed five sample files in 226.6 seconds with two workers; this is one observed run, not a general benchmark.
- **Configuration.** `.env` is loaded into a frozen `Settings` dataclass, and command-line options override it through `dataclasses.replace()`. Nothing is hard-coded.
- **Provider factory with lazy imports.** Switching between Ollama, OpenAI and Gemini is a single setting. Packages for unused providers are never imported, and a missing API key fails at startup with exit code 2.
- **Same pipeline for both front ends.** The Streamlit app saves uploads to a temp folder and calls the same `process_batch()` and `write_outputs()` as the CLI.

---

## Limitations

- **Small-model quality.** `llama3.2` (3B) sometimes invents phrases, such as a "policy" or "as per your request", or ignores a rule. The guardrail catches only the rules it knows. When it falls back to the template, the email is correct but plain. A larger model (`--model llama3.1:8b`, OpenAI or Gemini) reduces these errors.
- **Rule checks are keyword-based.** Explicit Action Taken fields take precedence; verbatim checks and refund-request patterns are not comprehensive semantic verification. The email guardrail and the attachment check use simple text matching, so they can miss reworded violations or occasionally flag a valid email.
- **Speed on a laptop.** Local Ollama throughput depends on hardware and retry frequency. A complaint normally requires 3 LLM calls; retries may increase that count.
- **No OCR.** Scanned PDFs without a text layer fail as "No text found". Encrypted PDFs are rejected.
- **One complaint per file.** `split_complaint_records()` exists and is tested, but the batch treats each file as a single complaint.
- **Output naming.** Files are named by the input's stem, so `a.pdf` and `a.txt` would overwrite each other's outputs.
- **Scope.** English documents only. `data/` is read at the top level only, not recursively.
- **Tests depend on the LLM.** The 5 live tests take several minutes and can occasionally fail if the model's output varies.
- **Emails and summaries are drafts.** A person must review them before anything is sent. The guards catch known mistakes, not every possible one: for example, a summary's overview or key issue is checked only for selected monetary and refund claims, not comprehensive factual accuracy, and an email can still contain a soft promise such as "we will provide a suitable resolution" or a loose phrase such as "as per your request". The 19 December live run also showed that "escalated this issue to a manager" can bypass the existing escalation phrase check; the workflow does not actually assign cases to managers.
