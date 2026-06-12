from llm_models import get_llm
from prompts import (
    RAP_PROMPT_TEMPLATE
)
from chain_1_2 import assistant_instructions_chain
from chain_2_1 import web_searches_chain
from chain_3_1 import search_result_urls_chain
from chain_4_1 import search_result_text_and_summary_chain

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda

# Search and summarization chain

search_and_summarization_chain = (
    search_result_urls_chain
    | search_result_text_and_summary_chain.map() # parallelize for each url
    | RunnableLambda(lambda x:
                     {
                         'summary': '\n'.join([i['summary'] for i in x]),
                         'user_topic': x[0]['user_topic'] if len(x) > 0 else ''
                     })
)

# web research chain

web_research_chain = (
    assistant_instructions_chain
    | web_searches_chain
    | search_and_summarization_chain.map() # parallelize for each web search
    | RunnableLambda(lambda x:
                     {
                         'research_summary': '\n\n'.join([i['summary'] for i in x]),
                         'user_topic': x[0]['user_topic'] if len(x) > 0 else ''
                     })
    | RAP_PROMPT_TEMPLATE | get_llm() | StrOutputParser()
)