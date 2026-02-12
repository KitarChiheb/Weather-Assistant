"""
tools.py — Tool Definitions (JSON Schemas) for the Weather Assistant
=====================================================================

WHY THIS FILE EXISTS:
    Function calling works by telling the LLM "here are the tools you can use."
    The LLM doesn't execute code — it returns a structured JSON request saying
    "I want to call function X with arguments Y." YOUR code then executes it.

    This file defines the SCHEMA (shape) of each tool so the LLM knows:
      1. What functions are available
      2. What arguments each function expects
      3. What each argument means (via descriptions)

HOW TOOL SCHEMAS WORK:
    Each tool is a dictionary following the OpenAI function calling format:
    {
        "type": "function",
        "function": {
            "name": "...",           ← The function name the LLM will reference
            "description": "...",    ← Helps the LLM decide WHEN to use this tool
            "parameters": {          ← JSON Schema describing the expected arguments
                "type": "object",
                "properties": { ... },
                "required": [ ... ]
            }
        }
    }

    The better your descriptions, the more accurately the LLM will use the tool.

KEY CONCEPT — Separation of Concerns:
    This file ONLY defines schemas. It does NOT contain any execution logic.
    The actual weather API call lives in weather_api.py.
    The orchestration logic lives in main.py.
    This separation makes it easy to add new tools without touching other files.
"""


# ---------------------------------------------------------------------------
# Tool: get_current_weather
# ---------------------------------------------------------------------------
# This is the schema the LLM sees. When a user asks "What's the weather in
# Paris?", the LLM reads this schema and decides to call "get_current_weather"
# with {"city": "Paris"}.

get_current_weather_tool = {
    "type": "function",
    "function": {
        "name": "get_current_weather",
        # The description is CRITICAL — it tells the LLM when to use this tool.
        # Be specific: mention weather, temperature, conditions, etc.
        "description": (
            "Get the current weather for a given city. Returns temperature, "
            "weather condition (sunny, cloudy, rainy, etc.), humidity, "
            "wind speed, and 'feels like' temperature. Use this whenever "
            "the user asks about weather, temperature, or conditions in a city."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "city": {
                    "type": "string",
                    # This description helps the LLM extract the right value.
                    "description": (
                        "The city name to get weather for, e.g. 'London', "
                        "'Tokyo', 'New York'. Can include country for "
                        "disambiguation, e.g. 'Paris, France'."
                    ),
                },
            },
            # "required" means the LLM MUST provide this argument.
            # Without it, the function call would be incomplete.
            "required": ["city"],
        },
    },
}


# ---------------------------------------------------------------------------
# Tool Registry
# ---------------------------------------------------------------------------
# We collect all tools into a single list. This is what gets sent to the LLM
# in every API request. When you add a new tool later, just append it here.
#
# EXTENSIBILITY EXAMPLE:
#   If you later add a "get_weather_forecast" tool, you would:
#   1. Define its schema above (like get_current_weather_tool)
#   2. Append it to this list
#   3. Add its execution logic in weather_api.py
#   4. Register it in the TOOL_MAPPING in main.py

ALL_TOOLS = [
    get_current_weather_tool,
]


# ---------------------------------------------------------------------------
# Tool Name → Schema Lookup (useful for validation)
# ---------------------------------------------------------------------------
# This mapping lets us quickly look up a tool's schema by name.
# We use it in main.py to validate that the LLM is calling a real tool.

TOOL_SCHEMAS = {
    tool["function"]["name"]: tool
    for tool in ALL_TOOLS
}


def get_tool_names() -> list[str]:
    """
    Return a list of all registered tool names.

    This is handy for logging and validation — you can check if the LLM
    requested a tool that actually exists before trying to execute it.

    Returns:
        list[str]: e.g. ["get_current_weather"]
    """
    return list(TOOL_SCHEMAS.keys())
