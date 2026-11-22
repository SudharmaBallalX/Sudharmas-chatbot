# MODULE 3: custom tools. The docstring tells the agent WHEN to use each tool.
from datetime import datetime
import requests
from langchain_core.tools import tool


@tool
def calculator(expression: str) -> str:
    """Calculate a math expression like '12 * (3 + 4)'."""
    if not all(c in "0123456789+-*/(). %" for c in expression):
        return "Error: only numbers and + - * / ( ) are allowed."
    try:
        return str(eval(expression, {"__builtins__": {}}))
    except Exception as e:
        return f"Error: {e}"


@tool
def get_datetime() -> str:
    """Get the current date and time."""
    return datetime.now().strftime("%A, %d %B %Y, %I:%M %p")


@tool
def get_weather(city: str) -> str:
    """Get the current weather of a city."""
    try:
        geo = requests.get("https://geocoding-api.open-meteo.com/v1/search",
                           params={"name": city, "count": 1}, timeout=10).json()
        if "results" not in geo:
            return f"City '{city}' not found."
        place = geo["results"][0]
        w = requests.get("https://api.open-meteo.com/v1/forecast",
                         params={"latitude": place["latitude"], "longitude": place["longitude"],
                                 "current_weather": True}, timeout=10).json()["current_weather"]
        return f"{city}: {w['temperature']} C, wind {w['windspeed']} km/h"
    except Exception as e:
        return f"Weather service failed: {e}"


@tool
def wikipedia_search(query: str) -> str:
    """Search Wikipedia for facts about a person, place or topic."""
    try:
        r = requests.get("https://en.wikipedia.org/w/api.php", timeout=10,
                         headers={"User-Agent": "SudharmaChatbot/1.0"},
                         params={"action": "query", "generator": "search", "gsrsearch": query,
                                 "gsrlimit": 1, "prop": "extracts", "exintro": 1,
                                 "explaintext": 1, "format": "json"}).json()
        page = next(iter(r["query"]["pages"].values()))
        return page["extract"][:800]
    except Exception as e:
        return f"Nothing found or search failed: {e}"


TOOLS = [calculator, get_datetime, get_weather, wikipedia_search]
