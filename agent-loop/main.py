#from _typeshed import OpenBinaryMode
from typing import BinaryIO

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langsmith import traceable

load_dotenv()
from langchain.chat_models import init_chat_model

MAX_ITERATIONS = 10
MODEL = "qwen3:1.7b"

@tool
def get_product_price(product: str) -> float:
    """ Look up the price of a product in the catalog """
    print(f"    >> Executing get_product_price(product='{product}')")
    prices= {"laptop":1299.99,"headphones":149.95,"keyboard":89.50}
    return prices.get(product, 0)

@tool
def apply_discount(price: float, discount_tier: str) -> float:
    """ Apply discount tier to a price and return the final price. Available tiers are bronze, silver and gold"""
    print(f" >>Executing apply_discount(price={price}, discount_tier={discount_tier}')")
    discount_percentages = {"bronze": 5, "silver": 12, "gold": 23}
    discount=discount_percentages.get(discount_tier, 0)
    return round(price * (1- discount / 100), 2)

#llm = ChatOpenAI(model="gpt-6-luna")
#tools = [search]
#agent = create_agent(model=llm,tools=tools)
#---------------Agent Loop-------------
@traceable(name="Langchain Agent Loop")
def run_agent(question: str):
    pass

if __name__ == "__main__":
    print("Hello Langchain Agent (.bind_tools)!")
    print()
    result=run_agent("What is the price of a laptop after applying a gol discount?")