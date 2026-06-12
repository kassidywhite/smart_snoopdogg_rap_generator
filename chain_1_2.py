from llm_models import get_llm
from utilities import to_obj
from prompts import (
    ASSISTANT_SELECTION_PROMPT_TEMPLATE,
)
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

assistant_instructions_chain = (
    {'user_topic': RunnablePassthrough()}
    |ASSISTANT_SELECTION_PROMPT_TEMPLATE
    | get_llm() | StrOutputParser() | to_obj
)

"""
Introduces several enhancements:
 -  While the ASSISTANT_SELECTION_PROMPT_TEMPLATE automatically matches the input 
    text question to the {user_question} field, it's safer to explicitly map the input question
    to a user_question property in a Python dictionary using the RunnablePassthrough()
    function, which bind the external input to the user_question variable through an unnamed
    parameter. This is also beneficial for subsequent steps.
 -  The StrOutputParser() block extracts text from the LLM's content property,
    simplifying output handling
 -  The response is converted to a Python dictionary by to_obj(), making it easier 
    to work with in the chain
"""

# Chain for rewriting the user query into web searches

