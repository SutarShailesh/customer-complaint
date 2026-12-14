"""
Streamlit upload page: upload complaint files, process them, view and download results.

Run:  streamlit run app.py
"""
import io
import tempfile
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pandas as pd
import streamlit as st

from src.chains import build_chains
from src.config import DEFAULT_MODELS, SUPPORTED_EXTENSIONS, Settings
from src.llm import ensure_llm_ready, get_llm
from src.pipeline import process_batch
from src.reporting import write_outputs

st.set_page_config(page_title="Complaint Processor", layout="wide")
st.title("Complaint Processor")
st.caption("Upload customer complaints (.txt, .pdf, .docx). For each one you get "
           "structured data, a reply email and an internal case summary.")


@st.cache_resource
def get_chains(provider: str, model: str):
    """Build the chains once per provider/model and reuse them on every rerun."""
    settings = replace(Settings.from_env(), provider=provider, model=model)
    return build_chains(get_llm(settings), settings.max_retries)


# ---- settings (workers come from .env; provider/model hidden under "Advanced") ----
try:
    base = Settings.from_env()
except ValueError as e:
    st.error(f"Bad settings in .env: {e}")
    st.stop()

# ---- upload and process ----
files = st.file_uploader(
    "Upload complaint documents",
    type=[ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS],
    accept_multiple_files=True,
)

with st.expander("Advanced settings"):
    providers = sorted(DEFAULT_MODELS)
    provider = st.selectbox("Provider", providers, index=providers.index(base.provider))
    default_model = base.model if provider == base.provider else DEFAULT_MODELS[provider]
    model = st.text_input("Model", value=default_model)

if st.button("Process", type="primary", disabled=not files):
    try:
        ensure_llm_ready(replace(base, provider=provider, model=model))
        chains = get_chains(provider, model)
    except (ConnectionError, ValueError, ImportError) as e:
        st.error(f"Could not start the LLM: {e}")
        st.stop()

    # Save uploads to a temp folder so the normal loaders can read them
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for f in files:
            path = Path(tmp) / Path(f.name).name  # keep only the file name (safety)
            path.write_bytes(f.getvalue())
            paths.append(path)

        bar = st.progress(0.0, text=f"Processing 0 / {len(paths)} files...")

        def show_progress(result, done: int, total: int) -> None:
            """Called by process_batch after each file finishes."""
            bar.progress(done / total,
                         text=f"{done} / {total} done (last: {result.source_file}, {result.status})")

        results = process_batch(paths, chains, base.max_workers, on_done=show_progress)

    try:
        report = write_outputs(results, base.output_dir)
    except OSError as e:  # e.g. PermissionError when the CSV is open in Excel
        st.error(f"Could not write outputs (is final_report.csv open in Excel?): {e}")
        st.stop()
    # session_state survives reruns (e.g. when a download button is clicked)
    st.session_state["results"] = results
    st.session_state["report"] = report

# ---- results ----
if "results" in st.session_state:
    results = st.session_state["results"]
    counts = Counter(r.status for r in results)
    c1, c2, c3 = st.columns(3)
    c1.metric("Success", counts["success"])
    c2.metric("Skipped", counts["skipped"])
    c3.metric("Failed", counts["failed"])

    # keep_default_na=False: empty cells stay "" instead of NaN
    df = pd.read_csv(st.session_state["report"], encoding="utf-8-sig", keep_default_na=False)
    st.dataframe(df, hide_index=True)

    excel = io.BytesIO()
    df.to_excel(excel, index=False)  # uses openpyxl
    d1, d2 = st.columns(2)
    d1.download_button("Download CSV", df.to_csv(index=False).encode("utf-8-sig"),
                       "final_report.csv", "text/csv")
    d2.download_button("Download Excel", excel.getvalue(), "final_report.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

    st.subheader("Details")
    for r in results:
        with st.expander(f"{r.source_file} - {r.status} ({r.duration_sec} sec)"):
            if r.error:
                st.error(r.error)
            if r.extraction:
                st.json(r.extraction.model_dump())
            if r.email:
                st.markdown("**Customer email**")
                st.text(f"Subject: {r.email.subject}\n\n{r.email.body}")
            if r.summary:
                st.markdown("**Case summary**")
                for key, value in r.summary.model_dump().items():
                    st.markdown(f"- **{key.replace('_', ' ').title()}:** {value}")
