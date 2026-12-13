"""
Prompt templates. Each system message starts with "TASK: ..." so the
mock LLM (Step 9) can tell which task it is answering.
"""
from langchain_core.prompts import ChatPromptTemplate

EXTRACTION_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "TASK: EXTRACTION\n"
     "You extract structured data from customer complaint documents.\n"
     "Rules:\n"
     "- Use only facts stated in the document. Never guess or invent.\n"
     "- Use null for any optional field that is not in the document.\n"
     "- complaint_category and case_status must be one of the allowed values.\n"
     "- Return ONLY a JSON object with the data, no extra text.\n\n"
     "{format_instructions}"),
    ("human", "Document:\n\n{document}"),
])