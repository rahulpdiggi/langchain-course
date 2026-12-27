from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langsmith import traceable

load_dotenv()


@tool
def get_product_price(product: str) -> float:
    """Look up the price of a product in the catalog."""
    print(f"    >> Executing get_product_price(product='{product}')")
    prices = {"laptop": 1299.99, "headphones": 149.95, "keyboard": 89.50}
    return prices.get(product.lower(), 0.0)


@tool
def apply_discount(price: float, discount_tier: str) -> float:
    """Apply a discount tier to a price and return the final price.
    Available tiers: bronze, silver, gold.
    """
    print(
        f"    >> Executing apply_discount(price={price}, discount_tier='{discount_tier}')"
    )
    discount_percentages = {"bronze": 5, "silver": 12, "gold": 23}
    discount = discount_percentages.get(discount_tier.lower(), 0)
    return round(price * (1 - discount / 100), 2)


MAX_ITERATIONS = 10
MODEL = "qwen3:1.7b"

# --- Agent Loop ---


@traceable(name="LangChain Agent Loop")
def run_agent(question: str):
    llm = init_chat_model(model=MODEL, model_provider="ollama", temperature=0)
    tools = [get_product_price, apply_discount]
    tools_dict = {t.name: t for t in tools}
    llm_with_tools = llm.bind_tools(tools)

    messages = [
        SystemMessage(
            content=(
                "You are a helpful shopping assistant. "
                "Always call get_product_price first, then pass that exact price "
                "into apply_discount. Never guess prices or calculate discounts yourself."
            )
        ),
        HumanMessage(content=question),
    ]

    for iteration in range(1, MAX_ITERATIONS + 1):
        print(f"\n--- Iteration {iteration} ---")
        ai_message = llm_with_tools.invoke(messages)

        if not ai_message.tool_calls:
            print(f"\nFinal Answer: {ai_message.content}")
            return ai_message.content

        messages.append(ai_message)
        for tool_call in ai_message.tool_calls:
            observation = tools_dict[tool_call["name"]].invoke(tool_call["args"])
            print(f"  [Tool Result] {observation}")
            messages.append(
                ToolMessage(content=str(observation), tool_call_id=tool_call["id"])
            )

    print("ERROR: Max iterations reached")
    return None


if __name__ == "__main__":
    print("Hello LangChain Agent (.bind_tools)!")
    print()
    result = run_agent("What is the price of a laptop after applying a gold discount?")
