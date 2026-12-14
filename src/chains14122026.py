"""
LangChain chains: prompt | llm | parser, plus parallel email + summary.
"""
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableLambda, RunnableParallel

from src.prompts import EMAIL_PROMPT, EXTRACTION_PROMPT, SUMMARY_PROMPT
from src.schemas import CaseSummary, ComplaintExtraction, CustomerEmail


def _structured_chain(prompt: ChatPromptTemplate, llm: Runnable, model_cls) -> Runnable:
    """prompt -> llm -> parse JSON into model_cls (raises if invalid)."""
    parser = PydanticOutputParser(pydantic_object=model_cls)
    # partial() fills {format_instructions} once, so callers pass only the data
    return prompt.partial(format_instructions=parser.get_format_instructions()) | llm | parser


def _to_generation_input(inputs: dict) -> dict:
    """{"extraction": ComplaintExtraction, "document": str} -> prompt variables."""
    return {
        "extraction_json": inputs["extraction"].model_dump_json(indent=2),
        "document": inputs["document"],
    }


def build_chains(llm: Runnable) -> dict[str, Runnable]:
    """Return the extraction chain and the parallel email + summary chain."""
    extraction = _structured_chain(EXTRACTION_PROMPT, llm, ComplaintExtraction)
    email = _structured_chain(EMAIL_PROMPT, llm, CustomerEmail)
    summary = _structured_chain(SUMMARY_PROMPT, llm, CaseSummary)

    # Same input goes to both branches; output is {"email": ..., "summary": ...}
    generation = RunnableLambda(_to_generation_input) | RunnableParallel(
        email=email, summary=summary)

    return {"extraction": extraction, "generation": generation}