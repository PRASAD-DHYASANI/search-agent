from dotenv import load_dotenv

load_dotenv()

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage
from langchain_tavily import TavilySearch


model = ChatAnthropic(model_name="claude-sonnet-5-6",timeout=100,stop=['12stop'])
agent = create_agent(model=model,tools=[TavilySearch()],system_prompt="You are a helpful assistant. Be concise and accurate")

def main():
    print("Hello from search-agent!")
    resp = agent.invoke({"messages": [HumanMessage(content='search for 3 job postings on AI Engineer in bay area from linkedin, give me details of these positions')]})
    print(resp['messages'][-1].text)


if __name__ == "__main__":
    main()
