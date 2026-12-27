"""MiniCPM5 multi-turn tool calling.

Start the server with `mistralrs serve -p 1234 -m openbmb/MiniCPM5-1B`, then run
`python examples/server/minicpm5_tools.py`. The example checks argument values
itself, because MiniCPM5 can write a value that does not match its declared type,
and returns any error to the model.
"""

import json

from openai import OpenAI

MAX_TOOL_ROUNDS = 8
MAX_OUTPUT_TOKENS = 4096
MAX_FORECAST_DAYS = 3

client = OpenAI(api_key="unused", base_url="http://localhost:1234/v1")
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_forecast",
            "description": "Look up the weather forecast for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "days": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": MAX_FORECAST_DAYS,
                    },
                },
                "required": ["city", "days"],
                "additionalProperties": False,
            },
        },
    }
]
messages = [
    {
        "role": "user",
        "content": "Compare the weather in Paris and Tokyo for the next 2 days using the tool.",
    }
]
forecasts = {
    "paris": ["Sunny, 21C", "Cloudy, 19C", "Rain, 17C"],
    "tokyo": ["Cloudy, 24C", "Sunny, 26C", "Sunny, 27C"],
}


def get_forecast(arguments):
    city = arguments.get("city")
    days = arguments.get("days")
    if not isinstance(city, str):
        return "Error: city must be a string"
    if type(days) is not int or not 1 <= days <= MAX_FORECAST_DAYS:
        return f"Error: days must be an integer from 1 to {MAX_FORECAST_DAYS}"
    forecast = forecasts.get(city.lower())
    if forecast is None:
        return f"Error: no forecast available for {city}"
    return json.dumps(forecast[:days])


for _ in range(MAX_TOOL_ROUNDS):
    response = client.chat.completions.create(
        model="default",
        messages=messages,
        tools=tools,
        max_tokens=MAX_OUTPUT_TOKENS,
    )
    choice = response.choices[0]
    message = choice.message
    if message.content:
        print(message.content)
    if choice.finish_reason == "length":
        raise RuntimeError("Output budget exhausted; increase MAX_OUTPUT_TOKENS.")
    if not message.tool_calls:
        break

    messages.append(
        {
            "role": "assistant",
            "content": message.content or "",
            "tool_calls": [call.model_dump() for call in message.tool_calls],
        }
    )
    for call in message.tool_calls:
        if call.function.name != "get_forecast":
            raise ValueError(f"Unexpected tool: {call.function.name}")
        print(f"{call.function.name}: {call.function.arguments}")
        messages.append(
            {
                "role": "tool",
                "tool_call_id": call.id,
                "name": call.function.name,
                "content": get_forecast(json.loads(call.function.arguments)),
            }
        )
else:
    raise RuntimeError("Tool round limit reached.")
