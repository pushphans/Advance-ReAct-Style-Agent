import wikipedia
from ddgs import DDGS
from langchain.tools import tool
import numexpr as ne


# WIKIPEDIA TOOL
@tool
async def search_wikipedia(query: str) -> str:
    """Search Wikipedia for information. Use this for general knowledge, history, facts, or entities."""
    try:
        return wikipedia.summary(query, sentences=3)

    except wikipedia.exceptions.DisambiguationError as de:
        return (
            f"Multiple results found. Try being more specific. Options: {e.options[:5]}"
        )

    except wikipedia.exceptions.PageError as pe:
        return "No Wikipedia page found for this query."

    except Exception as e:
        return f"Error : {e}"


# SEARCH TOOL
@tool
async def search_duckduckgo(query: str) -> str:
    """Search the web for current information, news, or recent events that might not be on Wikipedia."""

    try:
        result = DDGS().text(query, max_results=3)

        if not result:
            return "No results found."
        else:
            return str(result)
    except Exception as e:
        return f"Error : {e}"


@tool
def calculate(expression: str) -> str:
    """
    Evaluate a mathematical expression safely.
    Use this strictly for math calculations.
    """
    try:
        # Step 1: Security - numexpr only evaluates math, completely blocking malicious Python code
        # Step 2: Performance - It's optimized for high-speed calculations
        result = ne.evaluate(expression).item()

        # Result ko wapas string banakar LLM ko dena zaroori hai
        return str(result)

    except ZeroDivisionError:
        # Production level Error Handling 1
        return "Error: Cannot divide by zero. Please correct the expression."

    except SyntaxError:
        # Production level Error Handling 2
        return "Error: Invalid mathematical syntax. Please check the formatting."

    except Exception as e:
        # Failsafe
        return f"Calculation error: Could not evaluate the expression. {str(e)}"
