# 🌤️ Weather Assistant — Function Calling with LLMs

A production-ready weather assistant that demonstrates **LLM function calling (tool calling)** — one of the most important patterns in AI engineering.

Built as a learning project for Day 4 of an AI Engineering journey.

---

## What This Project Demonstrates

| Concept | Where to Look |
|---|---|
| Tool schema definitions (JSON Schema) | `tools.py` |
| External API integration | `weather_api.py` |
| Function calling orchestration loop | `main.py` → `chat()` |
| Sending tool results back with `role="tool"` | `main.py` → agentic loop |
| OpenRouter as an OpenAI-compatible gateway | `main.py` → `create_client()` |
| Error handling at every layer | All files |
| Separation of concerns | File structure |

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────────┐
│                        WEATHER ASSISTANT                            │
├──────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  User: "What's the weather in Paris?"                               │
│       │                                                              │
│       ▼                                                              │
│  ┌─────────────────────────────────────────┐                        │
│  │            main.py (Orchestrator)        │                        │
│  │                                         │                        │
│  │  1. Add user message to history         │                        │
│  │  2. Send to LLM with tool schemas ──────┼──▶ OpenRouter API      │
│  │  3. LLM returns: tool_call              │     (Llama 3.3 70B)   │
│  │     {name: "get_current_weather",       │                        │
│  │      args: {"city": "Paris"}}           │                        │
│  │  4. Execute tool locally ───────────────┼──▶ weather_api.py      │
│  │  5. Send tool result back to LLM ───────┼──▶ OpenRouter API      │
│  │  6. LLM returns: final text response    │                        │
│  └─────────────────────────────────────────┘                        │
│       │                                                              │
│       ▼                                                              │
│  Assistant: "It's currently 18°C in Paris with partly cloudy        │
│  skies. A light jacket might be nice for the evening!"              │
│                                                                      │
├──────────────────────────────────────────────────────────────────────┤
│  tools.py           │ Tool schemas (what the LLM sees)              │
│  weather_api.py     │ API calls (what actually runs)                │
│  main.py            │ Orchestration (glues everything together)     │
│  .env               │ API keys (never committed to git)             │
└──────────────────────────────────────────────────────────────────────┘
```

---

## The Function Calling Flow (Step by Step)

This is the core pattern. Understand this and you understand 80% of AI tool use.

```
Step 1: USER → sends message
        "What's the weather in Tokyo?"

Step 2: YOUR CODE → sends to LLM (with tool definitions)
        messages: [{role: "user", content: "What's the weather in Tokyo?"}]
        tools: [{name: "get_current_weather", parameters: {city: string}}]

Step 3: LLM → responds with a tool_call (NOT text!)
        {tool_calls: [{
            id: "call_abc123",
            function: {name: "get_current_weather", arguments: '{"city":"Tokyo"}'}
        }]}

Step 4: YOUR CODE → executes the function locally
        result = get_current_weather("Tokyo")
        → "Weather in Tokyo, Japan: 22°C, Partly Cloudy..."

Step 5: YOUR CODE → sends tool result back to LLM
        messages: [
            {role: "user", content: "What's the weather in Tokyo?"},
            {role: "assistant", tool_calls: [...]},        ← LLM's tool request
            {role: "tool", tool_call_id: "call_abc123",    ← Our tool result
             content: "Weather in Tokyo, Japan: 22°C..."}
        ]

Step 6: LLM → responds with natural language
        "It's a pleasant 22°C (72°F) in Tokyo right now with
         partly cloudy skies. Perfect weather for a walk!"
```

**Key insight:** The LLM never calls APIs itself. It tells YOUR code what to call, you execute it, and send the result back. You're the middleman.

---

## Setup Instructions

### 1. Clone and navigate

```bash
cd weather-assistant
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure API keys

Edit the `.env` file:

```env
# Get from: https://openrouter.ai/keys
OPENROUTER_API_KEY=sk-or-v1-your-key-here

# Get from: https://www.weatherapi.com/signup.aspx (free, 1M calls/month)
WEATHER_API_KEY=your-weatherapi-key-here
```

### 5. Run the assistant

```bash
python main.py
```

---

## Example Usage

```
🌤️  Weather Assistant — Function Calling Demo
============================================================
Model: meta-llama/llama-3.3-70b-instruct:free
Available tools: ['get_current_weather']
------------------------------------------------------------
Ask me about the weather in any city!
Type 'quit' or 'exit' to stop.
Type 'test' to run built-in test cases.
============================================================

🧑 You: What's the weather in London?

============================================================
📨 User: What's the weather in London?
============================================================

  📡 Sending request to LLM (iteration 1)...
  📩 Finish reason: tool_calls
  🔄 LLM requested 1 tool call(s)
  🔧 LLM requested tool: get_current_weather
     Arguments: {"city": "London"}
  ✅ Tool executed successfully
  📤 Tool result sent back to LLM

  📡 Sending request to LLM (iteration 2)...
  📩 Finish reason: stop

  💬 Assistant: It's currently 12°C (54°F) in London with overcast skies.
  The humidity is at 76%, so it feels a bit damp. You might want to grab
  a light jacket if you're heading out!
```

---

## Key Concepts Explained

### Tool Schemas (`tools.py`)
Tool schemas are JSON objects that describe your functions to the LLM. Think of them as an "API contract" — they tell the LLM what's available, what arguments are needed, and when to use each tool. The LLM uses the `description` fields to decide which tool fits the user's request.

### The Dispatch Table (`weather_api.py`)
`TOOL_FUNCTIONS` is a dictionary mapping tool names (strings) to Python functions. When the LLM says "call get_current_weather", we look up that string in the dictionary to find the actual function. This pattern makes it trivial to add new tools.

### The Agentic Loop (`main.py`)
The `chat()` function implements a loop that keeps sending requests to the LLM until it stops requesting tools. This handles cases where the LLM needs multiple tool calls (e.g., comparing weather in two cities).

### `role="tool"` Messages
After executing a tool, we send the result back as a message with `role="tool"` and a `tool_call_id` that matches the LLM's request. This is how the LLM knows which result corresponds to which tool call.

---

## Extending This Project

Want to add more tools? Here's the pattern:

1. **Define the schema** in `tools.py` and add it to `ALL_TOOLS`
2. **Implement the function** in `weather_api.py` (or a new file)
3. **Register it** in `TOOL_FUNCTIONS`

Example ideas:
- `get_weather_forecast` — 3-day forecast
- `get_air_quality` — pollution data
- `convert_temperature` — unit conversion
- `get_clothing_recommendation` — based on weather data

---

## File Structure

```
weather-assistant/
├── main.py            # Orchestration: LLM ↔ tools ↔ user
├── weather_api.py     # External API: WeatherAPI.com integration
├── tools.py           # Schemas: tool definitions for the LLM
├── requirements.txt   # Dependencies
├── .env               # API keys (git-ignored)
├── .gitignore         # Keeps secrets out of version control
└── README.md          # This file
```

---

## Tech Stack

- **LLM Gateway:** [OpenRouter](https://openrouter.ai) (OpenAI-compatible API)
- **Model:** Meta Llama 3.3 70B Instruct (free tier)
- **Weather Data:** [WeatherAPI.com](https://www.weatherapi.com) (free tier)
- **Language:** Python 3.10+
- **Key Libraries:** `openai`, `requests`, `python-dotenv`

---

## License

MIT — use this however you'd like for learning and beyond.
