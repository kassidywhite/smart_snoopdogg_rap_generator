from web_searching import web_search
from langchain_core.runnables import RunnableLambda

NUM_SEARCH_RESULTS_PER_QUERY = 3

# search and summarization chain

search_result_urls_chain = (
    RunnableLambda(lambda x:
                   [
                       {
                           'result_url': url,
                           'search_query': x['search_query'],
                           'user_topic': x['user_topic']
                       }
                       for url in web_search(
                           web_query=x['search_query'],
                           num_results=NUM_SEARCH_RESULTS_PER_QUERY
                       )
                   ])
)