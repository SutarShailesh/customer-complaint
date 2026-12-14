"""
Prompt templates. Each system message starts with "TASK: ..." so the task
is obvious in logs and traces, and ends with {format_instructions}
(the JSON schema built from the Pydantic model).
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

EMAIL_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "TASK: EMAIL\n"
     "You write a reply email to a customer about their complaint.\n"
     "Rules:\n"
     "- Describe the customer's request in the same terms they used.\n"
     "- Use only facts from the extracted data and the document.\n"
     "- Never invent refunds, compensation, dates or promises.\n"
     "- Say the issue is resolved ONLY if case_status is \"Resolved\".\n"
     "- Do not mention internal labels such as case_status, escalation_required "
     "or complaint_category.\n"
     "- Address the customer by name; if customer_name is null, write \"Dear Customer\". "
     "Be polite and clear, under 150 words.\n"
     "- End the body with exactly: Customer Support Team\n"
     "- Return ONLY a JSON object, no extra text.\n\n"
     "{format_instructions}"),
    # {feedback} is empty, except when an email is regenerated after breaking a rule
    ("human", "Extracted data:\n{extraction_json}\n\nOriginal document:\n{document}{feedback}"),
])

SUMMARY_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "TASK: SUMMARY\n"
     "You write a short internal case summary for the support team.\n"
     "Rules:\n"
     "- Be factual and neutral. Use only facts from the extracted data and the document.\n"
     "- Describe the customer's request in the same terms they used.\n"
     "- action_taken: copy resolution_provided from the extracted data; "
     "write \"None\" only if it is null.\n"
     "- current_status: copy case_status from the extracted data.\n"
     "- recommended_next_action: one concrete step that fits the current status; "
     "recommend only what the document itself supports.\n"
     "- Return ONLY a JSON object, no extra text.\n\n"
     "{format_instructions}"),
    ("human", "Extracted data:\n{extraction_json}\n\nOriginal document:\n{document}"),
])
