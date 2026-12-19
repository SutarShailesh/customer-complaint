"""
LangChain chains: prompt | llm | parser, plus parallel email + summary.
"""
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableLambda, RunnableParallel

from src.prompts import EMAIL_PROMPT, EXTRACTION_PROMPT, SUMMARY_PROMPT
from src.pipeline import _refund_request, _confirmed_refund
from src.schemas import CaseSummary, ComplaintExtraction, CustomerEmail


def _structured_chain(prompt: ChatPromptTemplate, llm: Runnable, model_cls,
                      max_retries: int) -> Runnable:
    """prompt -> llm -> parser, retried only when the LLM returns bad JSON."""
    parser = PydanticOutputParser(pydantic_object=model_cls)
    # partial() fills {format_instructions} once, so callers pass only the data
    chain = prompt.partial(format_instructions=parser.get_format_instructions()) | llm | parser
    return chain.with_retry(
        retry_if_exception_type=(OutputParserException,),
        stop_after_attempt=max_retries + 1,  # first try + retries
    )


def _to_generation_input(inputs: dict) -> dict:
    """{"extraction", "document", optional "feedback"} -> prompt variables."""
    extraction = inputs["extraction"]
    guidance = ""
    if _confirmed_refund(extraction.resolution_provided or ""):
        guidance = "Mention the documented completed refund, amount and date."
    elif _refund_request(inputs["document"]):
        guidance = "Acknowledge the refund request and documented amount; do not promise or approve payment."
    return {
        "refund_guidance": guidance,
        "extraction_json": inputs["extraction"].model_dump_json(indent=2),
        "document": inputs["document"],
        "feedback": inputs.get("feedback", ""),  # only set when an email is regenerated
    }


def build_chains(llm: Runnable, max_retries: int = 2) -> dict[str, Runnable]:
    """Return the extraction chain, the parallel email + summary chain,
    and an email-only chain used to regenerate an email that broke a rule."""
    extraction = _structured_chain(EXTRACTION_PROMPT, llm, ComplaintExtraction, max_retries)
    # A parser failure after retries must not discard the other parallel branch.
    # None signals an exhausted structured-output retry; the pipeline records a safe fallback.
    empty = RunnableLambda(lambda _: None)
    email = _structured_chain(EMAIL_PROMPT, llm, CustomerEmail, max_retries).with_fallbacks(
        [empty], exceptions_to_handle=(OutputParserException,))
    summary = _structured_chain(SUMMARY_PROMPT, llm, CaseSummary, max_retries).with_fallbacks(
        [empty], exceptions_to_handle=(OutputParserException,))

    to_input = RunnableLambda(_to_generation_input)
    # Same input goes to both branches; output is {"email": ..., "summary": ...}
    # (the summary prompt simply ignores the extra "feedback" key)
    generation = to_input | RunnableParallel(email=email, summary=summary)
    email_retry = to_input | email

    return {"extraction": extraction, "generation": generation, "email_retry": email_retry,
            "summary": to_input | summary}
