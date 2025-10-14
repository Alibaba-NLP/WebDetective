FC_MODELS = [
    "o4-mini-2025-04-16",
    "o3-pro-2025-06-10",
    "o3-2025-04-16",
    "o3-mini-2025-01-31",
    "o1-2024-12-17",
    "gpt-5-chat",
    "gpt-5",
    "gpt-5-chat-2025-08-07",
    "gpt-5-2025-08-07",
    "gpt-5-mini-2025-08-07",
    "gpt-5-nano-2025-08-07",
    "chatgpt-4o-latest",
    "gpt-4.1-2025-04-14",
    "gpt-4o-2024-11-20",
    "deepseek-r1-0528-inner",
    "deepseek-v3-250324-inner",
    "deepseek-v3-1-250821-inner",
    "deepseek-v3-1-think-250821-inner",
    "deepseek-v3.1-terminus",
    "gemini-2.5-flash-thinking",
    "gemini-2.5-pro",
    "gemini-2.5-flash",
    "doubao-1-5-thinking-pro-m-250415",
    "doubao-seed-1-6-flash-250715",
    "doubao-seed-1-6-thinking-250715",
    "grok-3",
    "grok-4-0709",
    "claude-opus-4-1-20250805",
    "claude-opus-4-20250514",
    "claude-sonnet-4-20250514",
    "claude-3-7-sonnet-20250219",
    "claude-opus-4-20250514-thinking",
    "claude-sonnet-4-20250514-thinking",
    "claude-3-7-sonnet-20250219-thinking",
    "kimi-k2-0711-preview",
    "kimi-k2-0905",
    "glm-4.5-inner",
    "glm-4.5-air-inner",
    "gpt-oss-120b",
    # "qwen3-235b-a22b",  # Tool names are not allowed to be [search]
    # "qwen3-235b-a22b-thinking-2507",  # Tool names are not allowed to be [search]
    # "qwen3-235b-a22b-instruct-2507"  # Tool names are not allowed to be [search]
    # "qwq-32b",  # Tool names are not allowed to be [search]
]


NONTEMP_MODELS = [
    "o4-mini-2025-04-16",
    "o3-pro-2025-06-10",
    "o3-2025-04-16",
    "o3-mini-2025-01-31",
    "o1-2024-12-17",
    "gpt-5",
    "gpt-5-chat-2025-08-07",
    "gpt-5-2025-08-07",
    "gpt-5-mini-2025-08-07",
    "gpt-5-nano-2025-08-07",
]

REASONING_MODELS = [
    "o4-mini-2025-04-16",
    "o3-pro-2025-06-10",
    "o3-2025-04-16",
    "o3-mini-2025-01-31",
    "o1-2024-12-17",
    "gpt-5",
    "gpt-5-2025-08-07",
    "gpt-5-mini-2025-08-07",
    "gpt-5-nano-2025-08-07",
]

CHECK_MODEL_PATH_LIST = [
    "openai/qwen3-max-preview",
    "openai/qwen-max-latest",
    "openai/qwen-plus-latest",
    "openai/qwen2.5-72b-instruct",
    "openai/qwen3-235b-a22b-instruct-2507",
]

DIFFICULTY_LEVELS = ["Easy", "Medium", "Hard"]

RESPONSE_TOOLS = [
    {
        "type": "function",
        "name": "search",
        "description": "Performs batched wiki searches: supply an array 'query'; the tool retrieves the top 10 related URLs and their snippets for each query in one call.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                 "type": "array",
                    "items": {
                        "type": "string"
                    },
                    "description": "Array of query strings. Include multiple complementary search queries in a single call."
                }
            },
            "required": ["query"],
            "additionalProperties": False
        },
        "strict": True
    },
    {
        "type": "function",
        "name": "visit", 
        "description": "Visit wikipage(s) for more details than just snippets and return the summary of the intended content.",
        "parameters": {
            "type": "object",
            "properties": {
                "url": {
                    "type": "array",
                    "items": {
                        "type": "string"
                    },
                    "minItems": 1,
                    "description": "The URL(s) of the wikipage(s) to visit. Can be a single URL or an array of URLs."
                },
                "goal": {
                    "type": "string",
                    "description": "The specific information goal for visiting wikipage(s)."
                }
            },
            "required": ["url", "goal"], 
            "additionalProperties": False
        },
        "strict": True
    }
]


COMPLETION_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Performs batched wiki searches: supply an array 'query'; the tool retrieves the top 10 related URLs and their snippets for each query in one call.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Array of query strings. Include multiple complementary search queries in a single call."
                    }
                },
                "required": ["query"],
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "visit",
            "description": "Visit wikipage(s) for more details than just snippets and return the summary of the intended content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "array",
                        "items": {
                            "type": "string"
                        },
                        "minItems": 1,
                        "description": "The URL(s) of the wikipage(s) to visit. Can be a single URL or an array of URLs."
                    },
                    "goal": {
                        "type": "string",
                        "description": "The specific information goal for visiting wikipage(s)."
                    }
                },
                "required": ["url", "goal"],
                "additionalProperties": False
            }
        }
    }
]