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
     "- Preserve the exact amount and meaning of charges and refund requests in issue_description. "
     "Distinguish a refund requested from a refund actually issued.\n"
     "- resolution_provided must be a verbatim excerpt of an actual completed or scheduled company "
     "action, not a request, intended action, or praise. Prefer the Action Taken field when present. "
     "For feedback, capture an actual action reported by the customer, if any.\n"
     "- Classify by the primary problem, not the remedy requested. "
     "Example: a late delivery with a request to refund the express charge is Delivery; "
     "a duplicate or incorrect charge is Billing.\n"
     "- Retain significant dates, amounts, order or product details, previous unanswered "
     "contacts, safety risks and explicit manager escalation requests in issue_description.\n"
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
     "- Mention only documented facts and actions; do not invent compensation, dates or promises. "
     "A booked appointment has not necessarily started. A customer's attachment is not sent by us.\n"
     "- Acknowledge the specific issue and documented action, not only generic status.\n"
     "{refund_guidance}\n"
     "- Acknowledge escalation as a need for senior review, not a completed manager "
     "assignment unless explicitly documented.\n"
     "- Say the issue is resolved ONLY if case_status is \"Resolved\".\n"
     "- Do not mention internal labels such as case_status, escalation_required "
     "or complaint_category.\n"
     "- Address the customer by name; if customer_name is null, write \"Dear Customer\". "
     "Be polite and clear, under 150 words.\n"
     "- End the body with exactly: Customer Support Team\n"
     "- Return actual field values, not the schema or properties object. Return ONLY JSON.\n\n"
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
     "- For compliments or questions, summarize the feedback or inquiry without treating it as a complaint.\n"
     "- Describe the customer's request in the same terms they used.\n"
     "- case_overview and key_issue: retain important dates, amounts, product or order "
     "details, prior unanswered contacts, safety risks and escalation requests. "
     "Distinguish the document date from an earlier ticket or incident date.\n"
     "- action_taken: copy resolution_provided from the extracted data; "
     "write \"None\" only if it is null.\n"
     "- current_status: copy case_status from the extracted data.\n"
     "- recommended_next_action: one concrete step that fits the current status; "
     "recommend only what the document itself supports. Avoid unrelated remedies.\n"
     "- Return actual field values, not the schema or properties object. Return ONLY JSON.\n\n"
     "{format_instructions}"),
    ("human", "Extracted data:\n{extraction_json}\n\nOriginal document:\n{document}"),
])
