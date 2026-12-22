from dotenv import load_dotenv

load_dotenv()

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage
from langchain_tavily import TavilySearch

@tool
def search(query: str) :
    """
    Search the user provided query on internet for information
    Args:
        query: the query to search for
    Returns:
        the search results
    """
    t_Search = TavilySearch(topic="general")
    return t_Search.invoke({'query':query})

model = ChatAnthropic(model_name="claude-sonnet-5-6",timeout=100,stop=['12stop'])
agent = create_agent(model=model,tools=[search],system_prompt="You are a helpful assistant. Be concise and accurate")

def main():
    print("Hello from search-agent!")
    resp = agent.invoke({"messages": [HumanMessage(content='what is the weather like in dallas ')]})
    print(resp['messages'][-1].text)


if __name__ == "__main__":
    main()
