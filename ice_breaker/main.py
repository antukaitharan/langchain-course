from http.client import responses
from typing import List
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch
from langchain_ollama import ChatOllama
load_dotenv()

class Source(BaseModel):
    """Schema for a source used by the agent"""
    url:str = Field(description="The URL of the source")

class AgentResponse(BaseModel):
    """Schema for agent response with answer and sources"""
    answer:str = Field(description="The agents answer to the query")
    sources: List[Source] = Field(default_factory=list, description="List of sources used to generate the answer")

#llm = ChatOpenAI(model="gpt-6-luna")
#llm = ChatOllama(temperature=0, model="gemma3:270m")
llm = ChatOllama(temperature=0, model="qwen2.5:7b")
search_tool = TavilySearch()
tools = [TavilySearch()]
agent = create_agent(model=llm,tools=tools,response_format=AgentResponse)

def main():
    print("Hello from langchain course")
    result = agent.invoke({"messages":HumanMessage(content="search for 3 job postings for an ai engineer using langchain in the bay area on linkedin. list their titles, companies, locations, job description and source URLs. Only include information supported by search results")})
    print(result)

if __name__ == "__main__":
    main()