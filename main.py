from pprint import pprint

from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()


def main():
    prompt = PromptTemplate.from_template("Write a short summary and two interesting facts on {topic}")
    
    llm = ChatGoogleGenerativeAI(temperature=0, model="gemini-2.5-flash")
    chain = prompt | llm
    response = chain.invoke({"topic": "Narendra Modi"})
    print(response.content)
    pprint(response.response_metadata)


if __name__ == "__main__":
    main()
