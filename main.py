"""
main.py — Weather Assistant: LLM Orchestration with Function Calling
=====================================================================

THIS IS THE HEART OF THE PROJECT. It demonstrates the complete function
calling (tool calling) flow:

    ┌─────────┐     ┌─────────┐     ┌───────────┐     ┌─────────┐     ┌─────────┐
    │  User   │────▶│   LLM   │────▶│ Tool Call  │────▶│   LLM   │────▶│  Final  │
    │ Message │     │ Request │     │ Execution  │     │ Request │     │ Answer  │
    └─────────┘     └─────────┘     └───────────┘     └─────────┘     └─────────┘
         │               │               │                 │               │
    "Weather in    LLM sees tools,  We run the real   LLM receives     LLM writes
     Paris?"       decides to call   weather API and   weather data     a natural
                   get_current_      send result back  and composes     response
                   weather("Paris")  to the LLM        its answer

THE FUNCTION CALLING FLOW (5 Steps):
    1. User sends a message (e.g., "What's the weather in Tokyo?")
    2. We send it to the LLM WITH our tool definitions
    3. The LLM analyzes the message and returns a "tool_call" instead of text
       (it says: "I need to call get_current_weather with city=Tokyo")
    4. We execute that function locally, get real weather data
    5. We send the tool result back to the LLM, which now writes a natural response

WHY OPENROUTER?
    OpenRouter provides a unified API that's compatible with OpenAI's SDK.
    This means we use the familiar `openai` Python library but point it at
    OpenRouter's endpoint. Benefits:
    - Access to 200+ models (including free ones!)
    - Same code works with OpenAI, Anthropic, Meta, Google models
    - Free tier models for learning and prototyping
"""

import os
import json
import sys
from openai import OpenAI
from dotenv import load_dotenv

# Import our custom modules
from tools import ALL_TOOLS, get_tool_names
from weather_api import TOOL_FUNCTIONS

# Load environment variables from .env file
# This MUST happen before we try to read any env vars
load_dotenv()


# ============================================================================
# CONFIGURATION
# ============================================================================

# OpenRouter API setup
# We use the OpenAI SDK but point it at OpenRouter's base URL.
# This works because OpenRouter implements the OpenAI-compatible API.
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

# Model selection — using a free model that supports function calling.
# Alternatives you can try (all free on OpenRouter):
#   "z-ai/glm-4.5-air:free"         — Zhipu's agent-focused model
#   "qwen/qwen3-coder:free"         — Good for tool use
#   "meta-llama/llama-3.3-70b-instruct:free"  — Meta's reliable model
MODEL = "z-ai/glm-4.5-air:free"

# Maximum iterations for the agentic loop (safety limit)
# This prevents infinite loops if the LLM keeps requesting tools
MAX_TOOL_ITERATIONS = 5


# ============================================================================
# CLIENT SETUP
# ============================================================================

def create_client() -> OpenAI:
    """
    Create an OpenAI client configured to use OpenRouter.

    The magic here is the `base_url` parameter. By pointing it at OpenRouter,
    all standard OpenAI SDK methods (chat.completions.create, etc.) now go
    through OpenRouter instead.

    Returns:
        OpenAI: A configured client instance.

    Raises:
        SystemExit: If the API key is not configured.
    """
    if not OPENROUTER_API_KEY:
        print("❌ Error: OPENROUTER_API_KEY not found in .env file.")
        print("   Get your key at: https://openrouter.ai/keys")
        sys.exit(1)

    return OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=OPENROUTER_API_KEY,
        # Extra headers that OpenRouter recommends for tracking
        default_headers={
            "HTTP-Referer": "https://github.com/weather-assistant",
            "X-Title": "Weather Assistant - Learning Project",
        },
    )


# ============================================================================
# SYSTEM PROMPT
# ============================================================================
# The system prompt shapes the LLM's behavior. It should:
# 1. Define the assistant's role
# 2. Guide it to use tools appropriately
# 3. Set the tone for responses

SYSTEM_PROMPT = """You are a helpful weather assistant. Your job is to help users 
with weather-related questions.

IMPORTANT RULES:
1. When a user asks about weather, temperature, or conditions in a city, 
   use the get_current_weather tool to fetch real-time data.
2. Always use the tool — never guess or make up weather data.
3. After receiving weather data, provide a friendly, conversational response.
4. If the user asks something unrelated to weather, respond politely but 
   let them know you specialize in weather information.
5. Include practical advice when relevant (e.g., "bring an umbrella" if it's rainy).
6. Use both Celsius and Fahrenheit when mentioning temperatures.
"""


# ============================================================================
# CORE FUNCTION: Execute a Tool Call
# ============================================================================

def execute_tool_call(tool_call) -> str:
    """
    Execute a single tool call requested by the LLM.

    This is where the "magic" happens — the LLM said "I want to call
    function X with arguments Y", and we actually run that function.

    The flow:
        1. Extract the function name and arguments from the tool_call
        2. Validate that the function exists in our registry
        3. Parse the JSON arguments
        4. Call the actual Python function
        5. Return the result as a string

    Args:
        tool_call: An object from the LLM response with:
            - .function.name: str (e.g., "get_current_weather")
            - .function.arguments: str (JSON, e.g., '{"city": "Paris"}')
            - .id: str (unique ID to match request ↔ response)

    Returns:
        str: The result of the function execution, or an error message.
    """
    function_name = tool_call.function.name
    raw_arguments = tool_call.function.arguments

    print(f"  🔧 LLM requested tool: {function_name}")
    print(f"     Arguments: {raw_arguments}")

    # ---- Validation: Is this a tool we know about? ----
    # The LLM might hallucinate a tool name that doesn't exist.
    # Always validate before executing.
    available_tools = get_tool_names()
    if function_name not in available_tools:
        error_msg = (
            f"Error: Unknown tool '{function_name}'. "
            f"Available tools: {available_tools}"
        )
        print(f"  ❌ {error_msg}")
        return error_msg

    # ---- Parse the JSON arguments ----
    # The LLM returns arguments as a JSON string. We need to parse it
    # into a Python dictionary before calling the function.
    try:
        arguments = json.loads(raw_arguments)
    except json.JSONDecodeError as e:
        error_msg = f"Error: Could not parse tool arguments. Invalid JSON: {e}"
        print(f"  ❌ {error_msg}")
        return error_msg

    # ---- Execute the function ----
    # Look up the function in our dispatch table and call it.
    # TOOL_FUNCTIONS maps: "get_current_weather" → get_current_weather()
    try:
        function_to_call = TOOL_FUNCTIONS[function_name]
        result = function_to_call(**arguments)
        print(f"  ✅ Tool executed successfully")
        return result
    except TypeError as e:
        # This happens if the LLM passed wrong argument names
        error_msg = f"Error: Invalid arguments for {function_name}: {e}"
        print(f"  ❌ {error_msg}")
        return error_msg
    except Exception as e:
        # Catch any unexpected errors during execution
        error_msg = f"Error: Tool execution failed: {e}"
        print(f"  ❌ {error_msg}")
        return error_msg


# ============================================================================
# CORE FUNCTION: The Agentic Loop
# ============================================================================

def chat(client: OpenAI, user_message: str, conversation_history: list) -> str:
    """
    Process a user message through the full function calling flow.

    This implements the "agentic loop" — the core pattern you need to learn:

        while LLM wants to use tools:
            1. Send messages + tools to LLM
            2. If LLM returns tool_calls → execute them
            3. Append tool results to messages
            4. Loop back (LLM might need more tools)
        return LLM's final text response

    WHY A LOOP?
        The LLM might need multiple tool calls to answer one question.
        For example, "Compare weather in London and Tokyo" would need
        TWO calls to get_current_weather. The loop handles this naturally.

    Args:
        client: The OpenAI client (configured for OpenRouter).
        user_message: The user's input text.
        conversation_history: List of previous messages (for multi-turn chat).

    Returns:
        str: The LLM's final natural language response.
    """

    # ---- Step 1: Add the user message to conversation history ----
    conversation_history.append({
        "role": "user",
        "content": user_message,
    })

    print(f"\n{'='*60}")
    print(f"📨 User: {user_message}")
    print(f"{'='*60}")

    # ---- Step 2: The Agentic Loop ----
    # We keep sending requests to the LLM until it gives us a final
    # text response (no more tool calls).
    for iteration in range(MAX_TOOL_ITERATIONS):
        print(f"\n  📡 Sending request to LLM (iteration {iteration + 1})...")

        try:
            # ---- Step 2a: Call the LLM ----
            # CRITICAL: We include `tools=ALL_TOOLS` so the LLM knows what
            # functions are available. Without this, it can't make tool calls.
            response = client.chat.completions.create(
                model=MODEL,
                messages=conversation_history,
                tools=ALL_TOOLS,
                # tool_choice="auto" means the LLM decides whether to use tools.
                # Other options:
                #   "none"     → never use tools
                #   "required" → must use a tool
                #   {"type": "function", "function": {"name": "..."}} → use specific tool
                tool_choice="auto",
            )
        except Exception as e:
            error_msg = f"Error communicating with the LLM: {e}"
            print(f"  ❌ {error_msg}")
            return error_msg

        # ---- Step 2b: Extract the LLM's response ----
        response_message = response.choices[0].message
        finish_reason = response.choices[0].finish_reason

        print(f"  📩 Finish reason: {finish_reason}")

        # ---- Step 2c: Check if the LLM wants to call tools ----
        # If the response contains tool_calls, the LLM is NOT done yet.
        # It needs us to execute those tools and send results back.
        if response_message.tool_calls:
            print(f"  🔄 LLM requested {len(response_message.tool_calls)} tool call(s)")

            # Add the assistant's response (with tool_calls) to history.
            # This is REQUIRED — the LLM needs to see its own tool request
            # in the conversation to understand the tool result that follows.
            conversation_history.append(response_message)

            # Execute each tool call and send results back
            for tool_call in response_message.tool_calls:
                # Execute the tool
                tool_result = execute_tool_call(tool_call)

                # ---- THE KEY STEP: Send tool result back to LLM ----
                # We add a message with role="tool" that contains:
                #   - tool_call_id: Links this result to the specific tool request
                #   - content: The actual result from our function
                #
                # The LLM will read this and use it to compose its final answer.
                tool_message = {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": tool_result,
                }
                conversation_history.append(tool_message)
                print(f"  📤 Tool result sent back to LLM")

            # Continue the loop — the LLM will now process the tool results
            continue

        else:
            # ---- Step 2d: LLM gave a final text response ----
            # No tool_calls means the LLM is done and has a final answer.
            final_response = response_message.content

            # Add the final response to conversation history
            # (for multi-turn conversations)
            conversation_history.append({
                "role": "assistant",
                "content": final_response,
            })

            print(f"\n  💬 Assistant: {final_response}")
            return final_response

    # If we hit the max iterations, something went wrong
    return "I'm sorry, I had trouble processing your request. Please try again."


# ============================================================================
# INTERACTIVE CHAT LOOP
# ============================================================================

def main():
    """
    Run the Weather Assistant in interactive mode.

    This sets up the client, initializes conversation history with the
    system prompt, and enters a read-eval-print loop (REPL) where the
    user can ask weather questions.
    """
    print("=" * 60)
    print("🌤️  Weather Assistant — Function Calling Demo")
    print("=" * 60)
    print(f"Model: {MODEL}")
    print(f"Available tools: {get_tool_names()}")
    print("-" * 60)
    print("Ask me about the weather in any city!")
    print("Type 'quit' or 'exit' to stop.")
    print("Type 'test' to run built-in test cases.")
    print("=" * 60)

    # Create the OpenRouter client
    client = create_client()

    # Initialize conversation history with the system prompt.
    # The system message persists across all turns in this session.
    conversation_history = [
        {"role": "system", "content": SYSTEM_PROMPT}
    ]

    # ---- Interactive Loop ----
    while True:
        try:
            # Get user input
            user_input = input("\n🧑 You: ").strip()

            # Handle exit commands
            if not user_input:
                continue
            if user_input.lower() in ("quit", "exit", "q"):
                print("\n👋 Goodbye! Stay weather-aware!")
                break

            # Handle test command
            if user_input.lower() == "test":
                run_test_cases(client)
                # Reset conversation after tests
                conversation_history = [
                    {"role": "system", "content": SYSTEM_PROMPT}
                ]
                continue

            # Process the message through our function calling flow
            chat(client, user_input, conversation_history)

        except KeyboardInterrupt:
            print("\n\n👋 Goodbye! Stay weather-aware!")
            break


# ============================================================================
# TEST CASES
# ============================================================================

def run_test_cases(client: OpenAI):
    """
    Run predefined test cases to verify the function calling flow.

    Each test case exercises a different aspect:
    1. Simple weather query → tests basic tool calling
    2. Subjective question → tests LLM interpretation of weather data
    3. Practical question → tests LLM's ability to give advice
    4. Invalid city → tests error handling

    Args:
        client: The configured OpenAI client.
    """
    test_cases = [
        # Test 1: Direct weather query — should trigger get_current_weather("London")
        "What's the weather in London?",

        # Test 2: Subjective question — LLM must interpret temperature data
        "Is it cold in Berlin?",

        # Test 3: Practical question — LLM should give actionable advice
        "Do I need a jacket in Tokyo?",

        # Test 4: Invalid city — should handle the error gracefully
        "What's the weather in Xyzzyville123?",
    ]

    print("\n" + "=" * 60)
    print("🧪 RUNNING TEST CASES")
    print("=" * 60)

    for i, test_query in enumerate(test_cases, 1):
        print(f"\n{'─'*60}")
        print(f"  TEST {i}/{len(test_cases)}")
        print(f"{'─'*60}")

        # Each test gets a fresh conversation history
        # so they don't influence each other
        test_history = [
            {"role": "system", "content": SYSTEM_PROMPT}
        ]

        response = chat(client, test_query, test_history)

        print(f"\n  ✓ Test {i} completed")

    print(f"\n{'='*60}")
    print("🧪 ALL TESTS COMPLETED")
    print("=" * 60)


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    main()
