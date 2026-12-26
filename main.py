from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch

load_dotenv()


def main():
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
    tools = [TavilySearch(max_results=3)]
    agent = create_agent(model=llm, tools=tools)

    result = agent.invoke(
        {
            "messages": [
                {"role": "user", "content": "What is the weather in Pune?"}
            ]
        }
    )
    print(result["messages"][-1].text)


if __name__ == "__main__":
    main()
