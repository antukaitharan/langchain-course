#from _typeshed import OpenBinaryMode
from typing import BinaryIO
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langsmith import traceable
from pyexpat.errors import messages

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

#---------------Agent Loop-------------
@traceable(name="Langchain Agent Loop")
def run_agent(question: str):
    tools = [get_product_price, apply_discount]
    tools_dict = {t.name: t for t in tools}

    llm = init_chat_model(f"ollama:{MODEL}", temperature=0)
    llm_with_tools = llm.bind_tools(tools)

    print(f"Question: {question}")
    print("=" * 60)

    messages = [
        SystemMessage(content=(
            "You are a helpful shopping assistant. You have access to product catalog tool and discount tool. \n\n."
            "STRICT RULES - you must follow these exactly:\n"
            "1. NEVER guess or assume any product price. You must call get_product_price first to get the real price.\n"
            "2. Only call apply_discount after you have received a price from get_product_price. Pass the exact price "
            "returned by get_product_price, dont pass a made-up number\n"
            "3. Never calculate discounts yourself using math. Always use the apply_discount tool.\n"
            "4. If the user does not specify a discount tier, ask them which tier to use, dont assume one."
        )),
        HumanMessage(content=question),
    ]
    for iteration in range(1, MAX_ITERATIONS +1):
        print(f"\n--- Iteration {iteration} ---")

        # Step 1: Invoke LLM
        ai_message = llm_with_tools.invoke(messages)

        # Step 2: Add AI response to message history
        messages.append(ai_message)

        tool_calls = ai_message.tool_calls

        # Step 3: Check for final response
        if not tool_calls:
            print(f"\nFinal Answer: {ai_message.content}")
            return ai_message.content

        # Step 4: Execute requested tools
        for tool_call in tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            tool_id = tool_call["id"]

            print(f"\nExecuting tool: {tool_name}")
            print(f"Arguments: {tool_args}")

            # Get the tool from dictionary
            selected_tool = tools_dict[tool_name]

            # Execute the tool
            tool_result = selected_tool.invoke(tool_args)

            print(f"Tool result: {tool_result}")

            # Step 5: Append tool response to conversation
            messages.append(
                ToolMessage(
                    content=str(tool_result),
                    tool_call_id=tool_id
                )
            )
    print("\nMaximum iterations reached.")
    return None


if __name__ == "__main__":
    #print("Hello Langchain Agent (.bind_tools)!")

    result=run_agent("What is the price of a laptop after applying a gold discount?")
    print("\nReturned Result:", result)
