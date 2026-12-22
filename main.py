from dotenv import load_dotenv

load_dotenv()

from langchain.agents import create_agent
from langchain.agents.structured_output import ProviderStrategy
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage
from langchain_tavily import TavilySearch
from pydantic import BaseModel, Field


class Source(BaseModel):
    """schema to provice source url"""

    url: str = Field(description="url of the source")


class AgentResponse(BaseModel):
    """Schema for agent response"""

    answer: str = Field(description=" agent response")
    sources: list[Source] = Field(
        default_factory=list, description="list of sources refered for this answer"
    )


model = ChatAnthropic(model_name="claude-sonnet-5-5", timeout=100, stop=["12stop"])
agent = create_agent(
    model=model,
    tools=[TavilySearch()],
    system_prompt="You are a helpful assistant. Be concise and accurate",
    response_format=AgentResponse,
)


def main():
    print("Hello from search-agent!")
    resp = agent.invoke(
        {
            "messages": [
                HumanMessage(
                    content="search for 3 job postings on AI Engineer in bay area, give me details of these positions"
                )
            ]
        }
    )
    print(resp["structured_response"])


if __name__ == "__main__":
    main()
