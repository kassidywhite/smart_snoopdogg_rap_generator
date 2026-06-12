from llm_models import get_llm
from utilities import to_obj
from prompts import (
    WEB_SEARCH_PROMPT_TEMPLATE
)
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda

NUM_SEARCH_QUERIES = 2

web_searches_chain = (
    RunnableLambda(lambda x: # processes input from the previous chain transforming it to needed format (RunnableLambda)
                   {
                       'assistant_instructions': x['assistant_instructions'],
                       'num_search_queries': NUM_SEARCH_QUERIES,
                       'user_topic': x['user_topic']
                   })
    | WEB_SEARCH_PROMPT_TEMPLATE
    | get_llm() | StrOutputParser() | to_obj
)