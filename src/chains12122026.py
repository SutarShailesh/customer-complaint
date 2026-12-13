"""
LangChain chains: prompt | llm | parser.
"""
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable

from src.prompts import EXTRACTION_PROMPT
from src.schemas import ComplaintExtraction


def _structured_chain(prompt: ChatPromptTemplate, llm: Runnable, model_cls) -> Runnable:
    """prompt -> llm -> parse JSON into model_cls (raises if invalid)."""
    parser = PydanticOutputParser(pydantic_object=model_cls)
    # partial() fills {format_instructions} once, so callers only pass {document}
    return prompt.partial(format_instructions=parser.get_format_instructions()) | llm | parser


def build_extraction_chain(llm: Runnable) -> Runnable:
    return _structured_chain(EXTRACTION_PROMPT, llm, ComplaintExtraction)