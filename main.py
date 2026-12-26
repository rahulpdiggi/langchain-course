from typing import List

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch
from pydantic import BaseModel, Field

load_dotenv()


class Source(BaseModel):
    """Schema for a source used by the agent."""

    url: str = Field(description="The URL of the source")


class AgentResponse(BaseModel):
    """Schema for agent response with answer and sources."""

    answer: str = Field(description="The agent's answer to the user's question")
    sources: List[Source] = Field(
        default_factory=list, description="Sources used to generate the answer"
    )


def main():
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
    tools = [TavilySearch(max_results=3)]
    agent = create_agent(model=llm, tools=tools, response_format=AgentResponse)

    result = agent.invoke(
        {
            "messages": [
                {"role": "user", "content": "What is the weather in Pune?"}
            ]
        }
    )
    print(result["structured_response"])


if __name__ == "__main__":
    main()
