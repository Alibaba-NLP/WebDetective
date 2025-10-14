import json
import os
import re
import time
from copy import deepcopy
from typing import Any, Dict, List, Optional, Tuple, Union
import collections.abc
import litellm
import requests
import tiktoken
from qwen_agent.agents import Agent
from qwen_agent.llm.schema import DEFAULT_SYSTEM_MESSAGE, Message
from qwen_agent.tools import BaseTool
from qwen_agent.utils.utils import build_text_completion_prompt
from transformers import AutoTokenizer

from .constant import (COMPLETION_TOOLS, FC_MODELS, NONTEMP_MODELS,
                       REASONING_MODELS, RESPONSE_TOOLS)
from .process_utils import check_vllm_server
from .tool_search import *
from .tool_visit import *

DEFAULT_MAX_CALLS = int(os.getenv('MAX_LLM_CALL_PER_RUN', 40))
MODEL_ADDRESS = os.getenv('MODEL_ADDRESS', 'http://0.0.0.0:6001/v1')
MODEL_APIKEY = os.getenv('MODEL_APIKEY', 'EMPTY')
MAX_CONTEXT_SIZE = int(os.getenv('MAX_CONTEXT_SIZE', 31 * 1024 - 500))
REASONING_EFFORT = os.getenv('REASONING_EFFORT', 'high')

class MultiTurnReactAgent(Agent):
    def __init__(
        self,
        llm: Dict[str, Any],
        function_list: Optional[List[Union[str, Dict[str, Any], BaseTool]]] = None,
        system_message: str = DEFAULT_SYSTEM_MESSAGE,
        **kwargs: Any,
    ) -> None:

        super().__init__(
            function_list=function_list,
            system_message=system_message,
            **kwargs,
        )
        self.use_tools = True if function_list else False
        self._gen_cfg: Dict[str, Any] = llm["generate_cfg"]
        self._model: str = llm["model"]
        
        if check_vllm_server(MODEL_ADDRESS):
            self._tokenizer = AutoTokenizer.from_pretrained(self._model)
        else:
            self._tokenizer = tiktoken.get_encoding('o200k_base')
    
    def _safe_json_process(self, obj: Any) -> str:
        """
        Safely process an object into a JSON string.
        If the input is a string that looks like JSON, try to parse and re-serialize it.
        If parsing fails, attempt to fix common JSON issues.
        Returns a valid JSON string or "{}" on failure.
        """
        try:
            # If it's already a string and looks like JSON, try to parse and re-serialize
            if isinstance(obj, str):
                parsed = json.loads(obj)
                return json.dumps(parsed, ensure_ascii=False)
            else:
                # For other types, directly convert to JSON string
                return json.dumps(obj, ensure_ascii=False)
        except json.JSONDecodeError as e:
            print(f"[JSON Processing] Parse error: {str(e)}, content: {str(obj)[:100]}...")
            # Try to fix the JSON string
            if isinstance(obj, str):
                try:
                    fixed_str = self._fix_json_string(obj)
                    # Try parsing the fixed string again
                    parsed = json.loads(fixed_str)
                    return json.dumps(parsed, ensure_ascii=False)
                except json.JSONDecodeError:
                    print(f"[JSON Processing] Still cannot parse after fix, returning original content")
                    return obj
            else:
                return "{}"
        except Exception as e:
            print(f"[JSON Processing] Other error: {str(e)}")
            return "{}" if not isinstance(obj, str) else obj
    def _fix_json_string(self, json_str: str) -> str:
        if not json_str:
            return "{}"
        
        # Remove leading and trailing whitespace
        fixed = json_str.strip()
        
        # If it does not start with '{', try to find the first '{'
        if not fixed.startswith('{'):
            brace_pos = fixed.find('{')
            if brace_pos != -1:
                fixed = fixed[brace_pos:]
        
        # If it does not end with '}', try to find the last '}'
        if not fixed.endswith('}'):
            brace_pos = fixed.rfind('}')
            if brace_pos != -1:
                fixed = fixed[:brace_pos + 1]
        
        # Fix common escape issues
        fixed = fixed.replace('\\"', '"').replace('\\n', '\n').replace('\\t', '\t')
        
        # Fix unterminated strings by adding closing quotes
        fixed = self._fix_unterminated_strings(fixed)
        
        # Fix missing colons and commas
        fixed = self._fix_missing_delimiters(fixed)
        
        # If still empty or invalid, return empty dict
        if not fixed or fixed == '{}':
            return "{}"
            
        return fixed

    def _fix_unterminated_strings(self, json_str: str) -> str:
        """Fix unterminated strings in JSON"""
        try:
            # Find all string values that might be unterminated
            import re
            # Look for patterns like "key": "value without closing quote
            pattern = r'("[\w\s]+"):\s*("(?:[^"\\]|\\.)*(?!"))(?=[,}\]]|$)'
            
            def fix_match(match):
                key = match.group(1)
                value = match.group(2)
                # If value doesn't end with quote, add it
                if not value.endswith('"'):
                    value += '"'
                return f'{key}: {value}'
            
            fixed = re.sub(pattern, fix_match, json_str)
            return fixed
        except Exception:
            return json_str

    def _fix_missing_delimiters(self, json_str: str) -> str:
        """Fix missing colons and commas in JSON"""
        try:
            import re
            # Fix missing colons between key and value
            # Pattern: "key" "value" -> "key": "value"
            json_str = re.sub(r'("[\w\s]+")(\s+)("[\w\s]+"|[\d\[\{])', r'\1: \3', json_str)
            
            # Fix missing commas between key-value pairs
            # Pattern: "value" "key" -> "value", "key"
            json_str = re.sub(r'("[^"]*")(\s+)("[\w\s]+":\s*)', r'\1, \3', json_str)
            json_str = re.sub(r'([\d\}\]])(\s+)("[\w\s]+":\s*)', r'\1, \3', json_str)
            
            return json_str
        except Exception:
            return json_str

    def _robust_json_fix(self, json_str: str) -> str:
        """More robust JSON fixing with multiple strategies"""
        if not json_str or not json_str.strip():
            return "{}"
            
        try:
            # Strategy 1: Use the existing fix method
            fixed = self._fix_json_string(json_str)
            
            # Strategy 2: Handle very long strings that might be truncated
            if len(json_str) > 10000:  # If string is very long, it might be truncated
                # Find the last complete JSON object
                brace_count = 0
                last_complete_pos = -1
                for i, char in enumerate(json_str):
                    if char == '{':
                        brace_count += 1
                    elif char == '}':
                        brace_count -= 1
                        if brace_count == 0:
                            last_complete_pos = i
                
                if last_complete_pos > 0:
                    fixed = json_str[:last_complete_pos + 1]
            
            # Strategy 3: Remove problematic characters at the end
            fixed = fixed.rstrip()
            while fixed and fixed[-1] not in '"}]':
                fixed = fixed[:-1]
                
            # Strategy 4: Try to balance braces and quotes
            fixed = self._balance_json_structure(fixed)
            
            # Test if the fixed version is valid
            json.loads(fixed)
            return fixed
            
        except Exception as e:
            print(f"[RobustJSONFix] All strategies failed: {str(e)}")
            # Last resort: try to extract a simple key-value structure
            return self._extract_simple_json(json_str)

    def _balance_json_structure(self, json_str: str) -> str:
        """Balance braces and quotes in JSON string"""
        try:
            brace_count = json_str.count('{') - json_str.count('}')
            if brace_count > 0:
                json_str += '}' * brace_count
            
            # Count unmatched quotes (simple heuristic)
            quote_positions = []
            i = 0
            while i < len(json_str):
                if json_str[i] == '"' and (i == 0 or json_str[i-1] != '\\'):
                    quote_positions.append(i)
                i += 1
            
            # If odd number of quotes, add one at the end
            if len(quote_positions) % 2 == 1:
                json_str += '"'
                
            return json_str
        except Exception:
            return json_str

    def _extract_simple_json(self, text: str) -> str:
        """Extract simple key-value pairs when all else fails"""
        try:
            import re
            # Look for patterns like "name": "search" or "arguments": {...}
            patterns = {
                'name': re.search(r'"name"\s*:\s*"([^"]*)"', text),
                'arguments': re.search(r'"arguments"\s*:\s*(\{.*?\})', text, re.DOTALL)
            }
            
            result = {}
            for key, match in patterns.items():
                if match:
                    if key == 'arguments':
                        try:
                            # Try to parse the arguments as JSON
                            args = json.loads(match.group(1))
                            result[key] = args
                        except:
                            result[key] = match.group(1)
                    else:
                        result[key] = match.group(1)
            
            if result:
                return json.dumps(result, ensure_ascii=False)
            else:
                return "{}"
                
        except Exception:
            return "{}"

    def normalize_messages(self, messages: Dict[str, Any]):
        out = []
        for m in messages:
            mm = dict(m)  # shallow copy
            role = mm.get("role")
            if role == "developer":
                mm["role"] = "system"
            elif role == "tool":
                mm["role"] = "function"  # qwen agent using function for tool call
            mm.pop("name", None)  # if present and not supported
            out.append(mm)
        return out
            
    def count_tokens(self, messages: List[Dict[str, Any]]) -> int:
        normalized = self.normalize_messages(messages)
        full_message: List[Message] = [Message(**x) for x in normalized]
        full_prompt: str = build_text_completion_prompt(full_message, allow_special=True)
        return len(self._tokenizer.encode(full_prompt))

    def extract_tool_calls(self, reasoning_content: str) -> dict:
        """
        Extract JSON objects embedded in text and map them to tool calls.

        Rules:
        - Support both single JSON objects and JSON arrays
        - For single objects: "query" key → "search", "goal"+"url" → "visit"  
        - For arrays: use "name" field directly, map "parameters" to "arguments"

        Args:
            reasoning_content (str): The text that may contain JSON objects or arrays.

        Returns:
            dict: A dictionary of tool calls in the format:
                {
                    0: {"name": "search", "arguments": "{...}"},
                    1: {"name": "visit", "arguments": "{...}"}
                }
        """
        decoder = json.JSONDecoder()
        pos = 0
        idx = 0
        calls_dict = {}
        content_len = len(reasoning_content)

        while pos < content_len:
            # Find the next potential JSON object or array
            next_left_obj = reasoning_content.find("{", pos)
            next_left_arr = reasoning_content.find("[{", pos)
            
            # Determine which comes first
            next_left = None
            is_array = False
            if next_left_obj == -1 and next_left_arr == -1:
                break
            elif next_left_obj == -1:
                next_left = next_left_arr
                is_array = True
            elif next_left_arr == -1:
                next_left = next_left_obj
                is_array = False
            else:
                if next_left_arr < next_left_obj:
                    next_left = next_left_arr
                    is_array = True
                else:
                    next_left = next_left_obj
                    is_array = False

            try:
                obj, end = decoder.raw_decode(reasoning_content[next_left:])
                end += next_left  # convert to absolute position
            except (ValueError, json.JSONDecodeError) as e:
                print(f"[ExtractToolCalls] JSON解析错误: {str(e)}, 位置: {next_left}")
                pos = next_left + 1
                continue

            # Process the extracted JSON
            if is_array and isinstance(obj, list):
                # Handle JSON array format: [{"name": "tool", "parameters": {...}}]
                for tool_obj in obj:
                    if isinstance(tool_obj, dict) and "name" in tool_obj:
                        tool_name = tool_obj["name"]
                        # Map "parameters" to "arguments" if present
                        if "parameters" in tool_obj:
                            arguments = self._safe_json_process(tool_obj["parameters"])
                        elif "arguments" in tool_obj:
                            arguments = self._safe_json_process(tool_obj["arguments"])
                        else:
                            arguments = "{}"
                        
                        calls_dict[idx] = {
                            "name": tool_name,
                            "arguments": arguments,
                        }
                        idx += 1
            elif isinstance(obj, dict):
                # Handle single JSON object format (legacy)
                tool_name, arguments = None, None
                if "name" in obj:
                    # Direct format with name field
                    tool_name = obj["name"]
                    if "parameters" in obj:
                        arguments = self._safe_json_process(obj["parameters"])
                    elif "arguments" in obj:
                        arguments = self._safe_json_process(obj["arguments"])
                    else:
                        arguments = "{}"
                elif "query" in obj:
                    # Legacy format for search
                    tool_name = "search"
                    arguments = self._safe_json_process(obj)
                elif "goal" in obj and "url" in obj:
                    # Legacy format for visit
                    tool_name = "visit"
                    arguments = self._safe_json_process(obj)

                # Store result
                if tool_name and arguments:
                    calls_dict[idx] = {
                        "name": tool_name,
                        "arguments": arguments,
                    }
                    idx += 1

            pos = end  # Move past the current JSON object

        return calls_dict

    def response_parse(self, response: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], str, Dict[str, Any], str]:
        if response is None:
            return [{"role": "assistant", "content": "No response from the model."}], "", None, None
        elif isinstance(response, str):
            return [{"role": "assistant", "content": response}], response, None, response

        output_list = response['output']
        reasoning_content, tool_calls, prediction = [], [], []

        # Parse reasoning ("Think") content and tool calls separately
        for output in output_list: 
            # for gpt-oss
            if output['type'] == "reasoning" and output.get('content'): 
                reasoning_text = output['content']
                for text in reasoning_text:
                    reasoning_content.append(text['text'])
            if output['type'] == "function_call": 
                tool_calls.append({
                    "id": output['call_id'],
                    "type": "function",
                    "function": {
                        "name": output['name'],
                        "arguments": self._safe_json_process(output['arguments']),
                    }
                })
            if output['type'] == "message" and output['status'] == "completed": 
                print(f'Original answer content: {output["content"]}')
                for text in output['content']:
                    prediction.append(text['text'])
                print(f"Obtained answer: {prediction}")
        
        reasoning_content = " ".join(reasoning_content)
        prediction = " ".join(prediction)

        if not tool_calls:
            # gpt: Use a robust JSON decoder to scan `reasoning_content` for JSON fragments representing tool calls
            extracted_calls = self.extract_tool_calls(reasoning_content)
            if extracted_calls:
                for idx, call in extracted_calls.items():
                    tool_calls.append({
                        "id": f"call_{idx}",
                        "type": "function",
                        "function": call
                    })

        if len(tool_calls) == 0:
            tool_calls = None
        
        if len(prediction) == 0:
            prediction = None
        else:
            reasoning_content += prediction
            # extract prediction
            matches = re.findall(r"<answer>(.+?)</answer>", reasoning_content, re.DOTALL)
            matches = [m.strip() for m in matches if m.strip()]
            prediction = matches[0] if matches else None  ## use fisrt matched answer tag

        # extra processing for o3-pro
        if "o3-pro" in self._model:
            new_output_list = []
            for output in output_list:
                if output.get('type') == "reasoning":
                    continue
                output = dict(output)  # make a shallow copy
                output.pop('id', None)
                new_output_list.append(output)
            output_list = new_output_list
        
        return output_list, reasoning_content, tool_calls, prediction
    
    def completion_parse(self, completion: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], str, Dict[str, Any], str]:
        if completion is None:
            return [{"role": "assistant", "content": "No response from the model."}], "", None, None
        elif isinstance(completion, str):
            # Handle content filter responses
            if "Content filtered by the model" in completion or "Output may contain inappropriate content" in completion:
                return [{"role": "assistant", "content": completion}], completion, None, completion
            return [{"role": "assistant", "content": completion}], completion, None, completion
        
        reasoning_content, tool_calls, prediction = "", [], None
        calls_dict = {}
        
        # Handle both streaming and non-streaming responses
        is_streaming = isinstance(completion, collections.abc.Iterator)
        
        if is_streaming:
            # Handle streaming response (existing logic)
            for chunk in list(completion):
                try:
                    if hasattr(chunk.choices[0].delta, 'reasoning_content') and chunk.choices[0].delta.reasoning_content:
                        reasoning_content += chunk.choices[0].delta.reasoning_content
                except:
                    pass

                if chunk.choices[0].delta.content:
                    reasoning_content += chunk.choices[0].delta.content
                    # for qwen series
                    if "</tool_call>" in reasoning_content or "<tool_response>" in reasoning_content:
                        break
                        
                if chunk.choices[0].delta.tool_calls:
                    for tc in chunk.choices[0].delta.tool_calls:
                        idx = tc.index
                        if idx not in calls_dict:
                            calls_dict[idx] = {
                                "name": "", 
                                "arguments": "", 
                            }
                        if tc.function.name:
                            calls_dict[idx]["name"] = tc.function.name
                        if tc.function.arguments:
                            calls_dict[idx]["arguments"] += tc.function.arguments
        else:
            # Handle non-streaming response
            chunk = completion
            try:
                if hasattr(chunk.choices[0].message, 'reasoning_content') and chunk.choices[0].message.reasoning_content:
                    reasoning_content += chunk.choices[0].message.reasoning_content
            except:
                pass
                
            if chunk.choices[0].message.content:
                reasoning_content += chunk.choices[0].message.content
                
            if hasattr(chunk.choices[0].message, 'tool_calls') and chunk.choices[0].message.tool_calls:
                for idx, tc in enumerate(chunk.choices[0].message.tool_calls):
                    calls_dict[idx] = {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    }

        # special case - tool call is inside the content for gpt and <tool_call> for qwen
        if not calls_dict:
            # qwen: detect <tool_call>...</tool_call> (because its Tool names are not allowed to be [search])
            # print(reasoning_content)
            tool_call_matches = re.findall(r"<tool_call>(.*?)</tool_call>", reasoning_content, re.DOTALL)
            if tool_call_matches:
                for idx, tool_call_str in enumerate(tool_call_matches):
                    try:
                        tool_call_json = json.loads(tool_call_str)
                        tool_name = tool_call_json.get("name", None)
                        arguments = tool_call_json.get("arguments", None)
                        if tool_name is not None and arguments is not None:
                            calls_dict[idx] = {
                                "name": tool_name, 
                                "arguments": self._safe_json_process(arguments), 
                            }
                    except json.JSONDecodeError as e:
                        print(f"[ToolCall] JSON Parsing Error: {str(e)}")
                        print(f"[ToolCall] Problem Content: {tool_call_str[:200]}...")
                        # Try to fix common JSON issues
                        fixed_str = self._robust_json_fix(tool_call_str)
                        if fixed_str and fixed_str != tool_call_str:
                            try:
                                tool_call_json = json.loads(fixed_str)
                                tool_name = tool_call_json.get("name", None)
                                arguments = tool_call_json.get("arguments", None)
                                if tool_name is not None and arguments is not None:
                                    calls_dict[idx] = {
                                        "name": tool_name, 
                                        "arguments": self._safe_json_process(arguments), 
                                    }
                                    print(f"[ToolCall] JSON Fixed Successfully")
                            except Exception as fix_error:
                                print(f"[ToolCall] JSON Fix Failed: {str(fix_error)}, Skip This Tool Call")
                    except Exception as e:
                        print(f"[ToolCall] Other Error: {str(e)}")
                        pass
            else:
                # gpt: Use a robust JSON decoder to scan `reasoning_content` for JSON fragments representing tool calls
                calls_dict = self.extract_tool_calls(reasoning_content)
        
        for idx, call_info in calls_dict.items():
            try:               
                # Ensure arguments is properly formatted JSON string
                arguments = call_info.get("arguments", "{}")
                if not isinstance(arguments, str):
                    arguments = json.dumps(arguments, ensure_ascii=False)
                
                # Validate that arguments is valid JSON
                try:
                    json.loads(arguments)
                except json.JSONDecodeError:
                    print(f"[ToolCall] Invalid JSON arguments for call {idx}, attempting to fix...")
                    arguments = self._robust_json_fix(arguments)
                
                tool_calls.append({
                    "id": f"call_{idx}",
                    "type": "function",
                    "function": {
                        "name": call_info.get('name', 'unknown'),
                        "arguments": arguments,
                    }
                })
            except json.JSONDecodeError as e:
                print(f"Function arguments (index {idx}) JSON Error: {str(e)}")
                print(f"Problem Arguments: {call_info.get('arguments', 'None')[:200]}...")
                # Add a fallback tool call with empty arguments
                tool_calls.append({
                    "id": f"call_{idx}",
                    "type": "function",
                    "function": {
                        "name": call_info.get('name', 'unknown'),
                        "arguments": "{}",
                    }
                })
            except Exception as e:
                print(f"Function call processing error (index {idx}): {str(e)}")
                # Add a fallback tool call
                tool_calls.append({
                    "id": f"call_{idx}",
                    "type": "function",
                    "function": {
                        "name": call_info.get('name', 'unknown'),
                        "arguments": "{}",
                    }
                })
        
        if len(tool_calls) == 0:
            tool_calls = None
        # print(f"tool_calls: {tool_calls}")

        # extract prediction
        matches = re.findall(r"<answer>(.+?)</answer>", reasoning_content, re.DOTALL)
        matches = [m.strip() for m in matches if m.strip()]
        prediction = matches[0] if matches else None  ## use fisrt matched answer tag

        # remove extra tags <think>...</think> and content inside <tool_call>...</tool_call> from reasoning_content
        # print(reasoning_content)
        reasoning_content = re.sub(r"</?(think|thinking)>", "", reasoning_content, flags=re.IGNORECASE).split("<tool_call>")[0].strip()

        output_lists = []
        if tool_calls is not None:
            output_lists.append({
                "role": "assistant", 
                "content": reasoning_content, 
                "tool_calls": tool_calls
            })
        else:
            output_lists.append({"role": "assistant", "content": reasoning_content})

        return output_lists, reasoning_content, tool_calls, prediction

    def _request_call(self, input_list: List[Dict[str, Any]], num_retries: int = 10) -> Any:
        if "gpt-oss" in self._model:
            url = MODEL_ADDRESS.strip("/") + "/responses"
        elif "o3-pro" in self._model:
            url = MODEL_ADDRESS.strip("/") + "/chat/completions"
            self._model = self._model.replace("openai/", "")
        else:
            raise ValueError(f"Unsupported model: {self._model}. Only gpt-oss and o3-pro models are supported.")
        
        headers = {"Authorization": f"Bearer {MODEL_APIKEY}", "Content-Type": "application/json"}
        payload = {
            "model": self._model,
            "input": input_list,
            "tools": RESPONSE_TOOLS if self.use_tools else None,
        }

        # Only add temperature for gpt-oss models
        if not self._model in NONTEMP_MODELS:
            payload["temperature"] = self._gen_cfg.get("temperature", 0.7)
            payload["top_p"] = self._gen_cfg.get("top_p", 0.95)
        if self._model in REASONING_MODELS:
            payload["reasoning"] = {"effort": REASONING_EFFORT}
        
        for _ in range(num_retries):
            try:
                ret = requests.post(url, json=payload, headers=headers, timeout=600)
                ret.raise_for_status()
                ret_json = ret.json()
                return ret_json
            except Exception as e:
                print(f"Attempt failed: {e}")
                error_msg = str(e).lower()
                if "inappropriate content" in error_msg:
                    print("Skipping attempt due to inappropriate content warning.")
                    return "Output may contain inappropriate content"
                time.sleep(2.0)
        return None

    def _litellm_call(self, messages: List[Dict[str, Any]], num_retries: int = 10) -> Any:
        if "o3-pro" in self._model or "gpt-oss" in self._model:
            raise ValueError(f"Unsupported model: {self._model}. o3-pro and gpt-oss models are not supported.")

        if os.path.basename(self._model.rstrip('/')) in FC_MODELS:
            tools = COMPLETION_TOOLS if self.use_tools else None
        else:
            tools = None

        if os.path.basename(self._model.rstrip('/')) in NONTEMP_MODELS:
            temperature = None
            top_p = None
        else:
            temperature = self._gen_cfg.get('temperature', 0.6)
            top_p = self._gen_cfg.get('top_p', 0.95)

        if os.path.basename(self._model.rstrip('/')) in REASONING_MODELS:
            reasoning_effort = REASONING_EFFORT
        else:
            reasoning_effort = None

        # Try streaming first, only fall back to non-streaming if websocket fails
        stream = True
        for attempt in range(num_retries):
            try:
                print(f"Attempting litellm call (attempt {attempt + 1}, streaming={stream})")
                response = litellm.completion(
                    base_url=MODEL_ADDRESS,
                    api_key=MODEL_APIKEY,
                    model="hosted_vllm/" + self._model if check_vllm_server(MODEL_ADDRESS) else self._model,
                    messages=messages,
                    temperature=temperature,
                    top_p=top_p,
                    reasoning_effort=reasoning_effort,
                    stream=stream,
                    timeout=600,
                    tools=tools,
                    # drop_params=True,
                )
                print(f"Successfully connected with streaming={stream}")

                # Handle content filter response for both streaming and non-streaming
                if stream:
                    chunks = list(response)
                    # Check if any chunk has content filter
                    has_content_filter = False
                    for chunk in chunks:
                        if (hasattr(chunk, 'choices') and chunk.choices and 
                            hasattr(chunk.choices[0], 'finish_reason') and 
                            chunk.choices[0].finish_reason == 'content_filter'):
                            print("Content filter detected in streaming response")
                            has_content_filter = True
                            break
                    
                    if has_content_filter:
                        # Return a simple string that completion_parse can handle
                        return "Content filtered by the model"
                    else:
                        # Return chunks as a generator for normal processing
                        return (chunk for chunk in chunks)
                else:
                    # For non-streaming responses
                    if hasattr(response, 'choices') and response.choices:
                        choice = response.choices[0]
                        if hasattr(choice, 'finish_reason') and choice.finish_reason == 'content_filter':
                            print("Content filter detected in non-streaming response")
                            return choice.message.content if hasattr(choice.message, 'content') else "Content filtered by the model"
                    return response
            except Exception as e:
                error_msg = str(e).lower()
                if "inappropriate content" in error_msg:
                    print("Skipping attempt due to inappropriate content warning.")
                    return "Output may contain inappropriate content"
                stream = False
                print(f"Attempt {attempt + 1} with streaming={stream} failed: {e}")
                # Sleep before next attempt
                if attempt < num_retries - 1:
                    sleep_time = min(1.0 + attempt * 1.0, 10.0)
                    print(f"Sleeping {sleep_time} seconds before next attempt")
                    time.sleep(sleep_time)
                
        print(f"All attempts failed after {num_retries} retries with both streaming and non-streaming modes")
        return None

    def _call_llm(self, messages: List[Dict[str, str]], num_retries: int = 10) -> Tuple[List[Dict[str, str]], str, Dict[str, Any], str]:
        print(f"Calling {self._model} with messages: {messages}")
        if "o3-pro" in self._model or "gpt-oss" in self._model:
            response = self._request_call(messages, num_retries)
            output_list, reasoning_content, tool_calls, prediction = self.response_parse(response)
        else:
            completion = self._litellm_call(messages, num_retries)
            output_list, reasoning_content, tool_calls, prediction = self.completion_parse(completion)

        messages += output_list  # update history
        return messages, reasoning_content, tool_calls, prediction   

    def _call_tool_with_timeout(self, tool_name, tool_args, timeout=120) -> Union[str, None]:
        """
        Call tool in a subprocess, timeout automatically terminates.
        Increased timeout to 2 minutes for visit tool operations.
        """
        def worker(q, tool_name, tool_args):
            try:
                tool_result: str = self._call_tool(tool_name, tool_args)
                q.put(tool_result)
            except Exception as e:
                q.put(f"ToolError: {str(e)}")
                
        from multiprocessing import Process, Manager
        attempt = 0
        retries = 2  # Reduced retries to prevent excessive waiting
        tool_result = None
        
        with Manager() as manager:
            while attempt < retries:  
                attempt += 1
                q = manager.Queue()
                p = Process(target=worker, args=(q, tool_name, tool_args))
                p.start()
                p.join(timeout)
                if p.is_alive():
                    print(f"[ToolCall] ToolError: {tool_name} tool call timed out after {timeout//60} minutes.")
                    p.kill()
                    p.join()
                try:
                    tool_result = q.get(timeout=1)  # Add timeout for queue get
                except:
                    tool_result = f"[ToolCall] ToolError: Failed to get result from {tool_name}"
                if attempt < retries:                          
                    time.sleep(1)  # Reduced sleep time
        
        return tool_result

    def _run(self, messages: List[Dict[str, str]], **kwargs: Any) -> Dict[str, Any]:
        num_llm_calls_available: int = DEFAULT_MAX_CALLS
        round = 0
        LOG_MSGS = deepcopy(messages)
        start_time = time.time()
        tool_call, prediction, termination = None, None, "Not Finished"
        while num_llm_calls_available > 0:
            # Check whether time is reached
            if time.time() - start_time > 60 * 60:  # 60 minutes in seconds
                prediction = '[Error Pred]'
                termination = 'No answer found after 60mins'
                result = {
                    "rollout_id": kwargs.get('rollout_id', 0),
                    **kwargs.get('item', {}),
                    "messages": LOG_MSGS,
                    "prediction": prediction,
                    "termination": termination
                }
                return result
            
            round += 1
            num_llm_calls_available -= 1
            
            messages, reasoning_content, tool_calls, prediction = self._call_llm(messages, self._gen_cfg.get('num_retries', 10))
            # print(f'Round {round}: {reasoning_and_content} {tool_call} {prediction}')
            if prediction is not None:
                LOG_MSGS.append({"role": "assistant", "content": reasoning_content})
                termination = 'Answer'
                break
            elif tool_calls is not None:
                # # at this stage, only use first tool_call
                # tool_calls = [tool_calls[0]]
                LOG_MSGS.append({
                    "role": "assistant", 
                    "content": reasoning_content, 
                    "tool_calls": tool_calls
                })
                for tool_call in tool_calls:
                    tool_name: str = tool_call['function'].get('name', '')
                    try:
                        # Parse tool arguments with robust error handling
                        raw_arguments = tool_call['function'].get('arguments', "{}")
                        try:
                            tool_args: Dict[str, Any] = json.loads(raw_arguments)
                        except json.JSONDecodeError as json_error:
                            print(f"[ToolCall] JSON parsing failed for {tool_name}: {str(json_error)}")
                            print(f"[ToolCall] Raw arguments: {raw_arguments[:200]}...")
                            # Try to fix the JSON
                            fixed_args = self._robust_json_fix(raw_arguments)
                            try:
                                tool_args = json.loads(fixed_args)
                                print(f"[ToolCall] Successfully fixed JSON arguments for {tool_name}")
                            except:
                                print(f"[ToolCall] Could not fix JSON arguments for {tool_name}, using empty dict")
                                tool_args = {}
                        
                        # add wiki content mask
                        if tool_name == "search":
                            entity_url_list = kwargs['item'].get('entity_url_list', [])
                            tool_args['mask_url_list'] = [entity_url_list[-1]] if entity_url_list else []  # the last url is wiki page, need to mask
                            entity_title_list = kwargs['item'].get('entity_title_list', [])
                            tool_args['mask_entity_list'] = entity_title_list[1:] if entity_title_list else []  # the first title is wiki page, no need to mask
                        if tool_name == "visit":
                            tool_args['mask_url_list'] = kwargs['item'].get('entity_url_list', [])
                            tool_args['mask_entity_list'] = kwargs['item'].get('entity_title_list', [])
                        
                        tool_result = self._call_tool_with_timeout(tool_name, tool_args)
                        
                        if tool_result:
                            print(f"[ToolCall] Tool call {tool_name} invocation success with length {len(tool_result)}")
                        else:
                            tool_result = f"[ToolCall] ToolError: Timeout for {tool_name} invocation failed."
                            print(tool_result)
                    except Exception as e:
                        tool_result = f"[ToolCall] ToolError: Tool call invocation error: {str(e)}"
                        print(f"[ToolCall] Exception details: {tool_call}")  # Log the problematic tool call for debugging
                    # add results into both online and log ones
                    LOG_MSGS.append({"role": "tool", "content": tool_result, "tool_call_id": tool_call['id']})
                    # separately processing response and chat completion api
                    if "o3-pro" in self._model or "gpt-oss" in self._model:
                        if re.fullmatch(r"call_\d+", str(tool_call['id'])):

                            print(f"[ToolCall] Detected manually extracted tool call: {tool_call['id']}")
                            messages.append({
                                "role": "user",
                                "content": tool_result
                            })
                        else:
                            messages.append({
                                "type": "function_call_output",
                                "call_id": tool_call['id'],
                                "output": tool_result
                            })
                    else:
                        messages.append({"role": "tool", "content": tool_result, "tool_call_id": tool_call['id']})
            else:
                LOG_MSGS.append({"role": "assistant", "content": reasoning_content})
                last_user_msg = next(msg for msg in reversed(LOG_MSGS) if msg.get("role") == "user")
                user_hint = "Call available tools if you need further investigation, or use <answer></answer> tag to wrap your final conclusion (answer or refusal)."
                if last_user_msg.get('role') == 'user' and last_user_msg.get('content') == user_hint:
                    prediction = reasoning_content
                    termination = 'Answer'
                    break
                else:
                    messages.append({"role": "user", "content": user_hint})
                    LOG_MSGS.append({"role": "user", "content": user_hint})
                
            # control context length
            token_count = self.count_tokens(LOG_MSGS)
            print(f"round: {round}, token count: {token_count}")
            if token_count > MAX_CONTEXT_SIZE:
                print(f"Token num exceeds:{token_count} > {MAX_CONTEXT_SIZE}")
                termination = 'Token Limit Reached'
                prediction = '[Error Pred]'
                result = {
                    "rollout_id": kwargs['rollout_id'],
                    **kwargs['item'],
                    "messages": LOG_MSGS,
                    "prediction": prediction,
                    "termination": termination
                }
                return result
        
        # Exceed available llm calls
        if prediction is None:
            prediction = '[Error Pred]'
            termination = 'Answer Not Found'
            if num_llm_calls_available == 0:
                termination = 'Exceed Available LLM Calls'

        try:
            result = {
                "rollout_id": kwargs.get('rollout_id', 0),
                **kwargs.get('item', {}),
                "messages": LOG_MSGS,
                "prediction": prediction if prediction is not None else '[Error Pred]',
                "termination": termination
            }
        except Exception as e:
            print(f"[Result] Error creating result dictionary: {str(e)}")
            # Fallback result in case of any errors
            result = {
                "rollout_id": kwargs.get('rollout_id', 0),
                "messages": LOG_MSGS,
                "prediction": '[Error Pred]',
                "termination": f'Result Creation Error: {str(e)}'
            }
            # Try to add item data if possible
            try:
                if 'item' in kwargs and isinstance(kwargs['item'], dict):
                    result.update(kwargs['item'])
            except:
                pass
                
        return result
    
    def run(self, data: Dict[str, Any], user_prompt: str, **kwargs: Any) -> Dict[str, Any]:
        try:
            question: str = data['item']['question']
        except Exception:
            raw_msg: str = data['item']['messages'][1]["content"]
            question = raw_msg.split("User:")[1].strip() if "User:" in raw_msg else raw_msg

        if "gpt-oss" in self._model:
            messages = [
                {"role": "system", "content": f"You are OpenAI GPT OSS.\nKnowledge cutoff: 2024-06\n\nReasoning: {REASONING_EFFORT}"},
                {"role": "developer", "content": self.system_message},
                {"role": "user", "content": user_prompt + question}
            ]
        else:
            messages: List[Dict[str, str]] = [
                {"role": "system", "content": str(self.system_message)},
                {"role": "user", "content": str(user_prompt + question)}
            ]

        return self._run(messages, **data)
