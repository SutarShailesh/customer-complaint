"""
LangChain chains: prompt | llm | parser, plus parallel email + summary.
"""
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableLambda, RunnableParallel

from src.prompts import EMAIL_PROMPT, EXTRACTION_PROMPT, SUMMARY_PROMPT
from src.schemas import CaseSummary, ComplaintExtraction, CustomerEmail
from langchain_core.exceptions import OutputParserException


def _structured_chain(prompt: ChatPromptTemplate, llm: Runnable, model_cls,
                      max_retries: int) -> Runnable:
    """prompt -> llm -> parser, retried only when the LLM returns bad JSON."""
    parser = PydanticOutputParser(pydantic_object=model_cls)
    chain = prompt.partial(format_instructions=parser.get_format_instructions()) | llm | parser
    return chain.with_retry(
        retry_if_exception_type=(OutputParserException,),
        stop_after_attempt=max_retries + 1,  # first try + retries
    )


def _to_generation_input(inputs: dict) -> dict:
    """{"extraction": ComplaintExtraction, "document": str} -> prompt variables."""
    return {
        "extraction_json": inputs["extraction"].model_dump_json(indent=2),
        "document": inputs["document"],
    }


def build_chains(llm: Runnable, max_retries: int = 2) -> dict[str, Runnable]:
    """Return the extraction chain and the parallel email + summary chain."""
    extraction = _structured_chain(EXTRACTION_PROMPT, llm, ComplaintExtraction, max_retries)
    email = _structured_chain(EMAIL_PROMPT, llm, CustomerEmail, max_retries)
    summary = _structured_chain(SUMMARY_PROMPT, llm, CaseSummary, max_retries)

    generation = RunnableLambda(_to_generation_input) | RunnableParallel(
        email=email, summary=summary)
    return {"extraction": extraction, "generation": generation}