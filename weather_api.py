"""
weather_api.py — Weather API Integration Layer
================================================

WHY THIS FILE EXISTS:
    This module handles ALL communication with the external WeatherAPI.com
    service. By isolating API logic here, we keep main.py clean and focused
    on orchestration.

    If you ever switch weather providers (e.g., to OpenWeatherMap), you only
    need to change THIS file — nothing else.

WEATHERAPI.COM FREE TIER:
    - 1,000,000 calls/month
    - Current weather + 3-day forecast
    - Sign up: https://www.weatherapi.com/signup.aspx
    - API docs: https://www.weatherapi.com/docs/

DESIGN DECISIONS:
    - We return a formatted string (not raw JSON) because the LLM will
      incorporate it into a natural language response.
    - We handle errors gracefully and return error messages as strings,
      so the LLM can relay them to the user naturally.
"""

import os
import requests
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
WEATHER_API_KEY = os.getenv("WEATHER_API_KEY")
WEATHER_API_BASE_URL = "http://api.weatherapi.com/v1"


def get_current_weather(city: str) -> str:
    """
    Fetch current weather data for a city from WeatherAPI.com.

    This function is called when the LLM decides to use the
    "get_current_weather" tool. It:
      1. Validates the input
      2. Makes an HTTP request to WeatherAPI.com
      3. Parses the response
      4. Returns a formatted string the LLM can use

    Args:
        city: The city name (e.g., "London", "Tokyo", "New York").

    Returns:
        A formatted string with weather data, or an error message.
        We return strings (not dicts) because the tool result is sent
        back to the LLM as text content.

    Example:
        >>> get_current_weather("London")
        "Weather in London, United Kingdom:\\n..."
    """

    # ---- Step 1: Validate input ----
    # Always validate before making external API calls.
    # This prevents wasted API calls and gives clear error messages.
    if not city or not city.strip():
        return "Error: City name cannot be empty. Please provide a valid city name."

    if not WEATHER_API_KEY or WEATHER_API_KEY == "your_weatherapi_key_here":
        return (
            "Error: WeatherAPI key is not configured. "
            "Please set WEATHER_API_KEY in your .env file. "
            "Get a free key at https://www.weatherapi.com/signup.aspx"
        )

    # ---- Step 2: Make the API request ----
    # WeatherAPI.com current weather endpoint:
    #   GET http://api.weatherapi.com/v1/current.json?key=KEY&q=CITY
    try:
        response = requests.get(
            f"{WEATHER_API_BASE_URL}/current.json",
            params={
                "key": WEATHER_API_KEY,
                "q": city.strip(),
                # "aqi" controls Air Quality Index data (no = don't include)
                "aqi": "no",
            },
            # Always set a timeout! Without it, a slow/dead API could hang
            # your entire application indefinitely.
            timeout=10,
        )

        # ---- Step 3: Handle HTTP errors ----
        # WeatherAPI returns specific error codes we can interpret:
        #   400 = bad request (usually invalid city)
        #   401 = invalid API key
        #   403 = exceeded quota
        if response.status_code == 400:
            # Parse the error body for a specific message
            error_data = response.json().get("error", {})
            error_message = error_data.get("message", "City not found")
            return f"Error: Could not find weather data for '{city}'. {error_message}"

        if response.status_code == 401:
            return "Error: Invalid WeatherAPI key. Please check your WEATHER_API_KEY."

        if response.status_code == 403:
            return "Error: WeatherAPI quota exceeded or key disabled."

        # Raise an exception for any other non-200 status codes
        response.raise_for_status()

        # ---- Step 4: Parse the successful response ----
        data = response.json()

        # The API returns nested JSON. We extract the parts we need.
        location = data["location"]
        current = data["current"]

        # ---- Step 5: Format the result as a readable string ----
        # The LLM will receive this string and weave it into a natural response.
        # We include multiple data points so the LLM can answer various questions
        # (temperature, conditions, humidity, wind, etc.)
        weather_report = (
            f"Weather in {location['name']}, {location['country']}:\n"
            f"- Condition: {current['condition']['text']}\n"
            f"- Temperature: {current['temp_c']}°C ({current['temp_f']}°F)\n"
            f"- Feels Like: {current['feelslike_c']}°C ({current['feelslike_f']}°F)\n"
            f"- Humidity: {current['humidity']}%\n"
            f"- Wind: {current['wind_kph']} km/h ({current['wind_mph']} mph) "
            f"from {current['wind_dir']}\n"
            f"- UV Index: {current['uv']}\n"
            f"- Local Time: {location['localtime']}"
        )

        return weather_report

    except requests.exceptions.Timeout:
        return (
            f"Error: Weather API request timed out for '{city}'. "
            "Please try again in a moment."
        )
    except requests.exceptions.ConnectionError:
        return (
            "Error: Could not connect to the Weather API. "
            "Please check your internet connection."
        )
    except requests.exceptions.RequestException as e:
        # Catch-all for any other request errors
        return f"Error: Failed to fetch weather data. Details: {str(e)}"
    except (KeyError, TypeError) as e:
        # If the API response structure is unexpected
        return f"Error: Unexpected response format from Weather API. Details: {str(e)}"


# ---------------------------------------------------------------------------
# TOOL_FUNCTIONS Registry
# ---------------------------------------------------------------------------
# This dictionary maps tool names (strings) to their Python functions.
# main.py uses this to look up and execute the right function when the LLM
# requests a tool call.
#
# WHY a dictionary?
#   Because the LLM returns a tool name as a STRING (e.g., "get_current_weather").
#   We need a way to go from that string → actual Python function.
#   This pattern is called a "dispatch table" and it's very common in production.
#
# EXTENSIBILITY:
#   When you add a new tool, register it here:
#     "get_weather_forecast": get_weather_forecast,

TOOL_FUNCTIONS = {
    "get_current_weather": get_current_weather,
}
