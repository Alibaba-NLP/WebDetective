import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List

import mwparserfromhell
import requests
import litellm
from qwen_agent.tools.base import BaseTool, register_tool

from .process_utils import extract_entity_from_url, mask_wiki_content, check_vllm_server, wiki_page_request
from .prompt import EXTRACTOR_PROMPT

WEBCONTENT_MAXLENGTH = int(os.getenv("WEBCONTENT_MAXLENGTH", 150000))
SUMMARY_MODEL_PATH = os.getenv("SUMMARY_MODEL_PATH", "path/to/Qwen2.5-72B-Instruct")
SUMMARY_MODEL_ADDRESS = os.getenv("SUMMARY_MODEL_ADDRESS", "http://0.0.0.0:6002/v1")
SUMMARY_MODEL_APIKEY = os.getenv("SUMMARY_MODEL_APIKEY", "EMPTY")

@register_tool('visit', allow_overwrite=True)
class Visit(BaseTool):
    name = 'visit'
    description = "Visit wikipage(s) for more details than just snippets and return the summary of the intended content."
    parameters = {
        "type": "object",
        "properties": {
            "url": {
                "type": ["string", "array"],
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
        "required": ["url", "goal"]
    }
    # The `call` method is the main function of the tool.
    def call(self, params: Dict, **kwargs) -> str:
        try:
            url = params["url"]
            goal = params["goal"]
            mask_url_list = params['mask_url_list']
            mask_entity_list = params['mask_entity_list']

        except:
            return "[Visit] Invalid request format: Input must be a JSON object containing 'url' and 'goal' fields"

        if isinstance(url, str):
            url = [url]
        response = []
        assert isinstance(url, List)
        
        # Use smaller thread pool and add timeout handling
        max_workers = min(2, len(url))  # Limit concurrent workers
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(self.read_page, u, goal, mask_url_list, mask_entity_list): u for u in url}
            
            try:
                for future in as_completed(futures, timeout=240):  # 4 minute timeout for all requests
                    try:
                        result = future.result(timeout=60)  # 1 minute timeout per individual request
                        response.append(result)
                    except Exception as e:
                        url_failed = futures[future]
                        print(f"[Visit] Error fetching {url_failed}: {str(e)}")
                        response.append(f"[Visit] Not successful request for '{url_failed}'. Try with new url, or again later.")
            except TimeoutError:
                print("[Visit] Overall timeout reached, processing completed requests")
                # Cancel remaining futures
                for future in futures:
                    if not future.done():
                        future.cancel()
                        
        response = "\n=======\n".join(response)
        
        # print(f'Summary Length {len(response)}; Summary Content {response}')
        return response.strip()
    
    def call_server(self, msgs: List[Dict], num_retries: int = 5) -> str:
        try:
            chat_response = litellm.completion(
                base_url=SUMMARY_MODEL_ADDRESS,
                api_key=SUMMARY_MODEL_APIKEY,
                model="hosted_vllm/" + SUMMARY_MODEL_PATH if check_vllm_server(SUMMARY_MODEL_ADDRESS) else SUMMARY_MODEL_PATH,
                messages=msgs,
                temperature=0.3,
                num_retries=num_retries,
                timeout=60,
            )
            content = chat_response.choices[0].message["content"]
            try:
                json.loads(content)
            except:
                # extract json from string 
                left = content.find('{')
                right = content.rfind('}') 
                if left != -1 and right != -1 and left <= right: 
                    content = content[left:right+1]
            return content
        except Exception as e:
            print(f"[Visit] Error summarization server: {str(e)}")
            return ""

    
    def wiki_readpages(self, url: str, mask_url_list: List[str], mask_entity_list: List[str], max_retries: int = 3) -> str:
        """
        Read webpage content using Wiki service.
        
        Args:
            url: The URL to read
            mask_url_list: List of URLs to check for masking
            mask_entity_list: List of entities to potentially mask
            
        Returns:
            str: The webpage content or error message
        """
        
        data = extract_entity_from_url(url).strip()
        for attempt in range(max_retries):
            try:
                webpage_content = wiki_page_request(data, max_retries)
                # 找到当前URL在mask_url_list中的index，获取对应要排除的entity
                entities_to_exclude = []
                if url in mask_url_list:
                    url_index = mask_url_list.index(url)
                    if url_index + 1 < len(mask_entity_list):
                        entities_to_exclude.append(mask_entity_list[url_index + 1])
                
                # Use mask_wiki_content with a filtered list of entities (excluding entity_to_exclude)
                entities_to_mask = [entity for entity in mask_entity_list if entity not in entities_to_exclude]
                masked_content = mask_wiki_content(webpage_content, entities_to_mask, exclude_entity_list=entities_to_exclude)
                # print(masked_content)
                return masked_content
            except Exception as e:
                print(f"[Visit] Error processing title '{data}': {str(e)}")
                time.sleep(random.uniform(1, 2))
                if attempt == max_retries - 1:
                    return "[Visit] Failed to read page."
                
        return "[Visit] Failed to read page."
    

    def read_page(self, url: str, goal: str, mask_url_list: List[str], mask_entity_list: List[str]) -> str:
        """
        Attempt to read webpage content via wiki services and summarize key information.

        Args:
            url (str): The URL to read.
            goal (str): The purpose for reading the page.
            mask_url_list (List[str]): List of URLs to check for masking.
            mask_entity_list (List[str]): List of entities to potentially mask.

        Returns:
            str: Extracted useful information or an error message.
        """
        max_attempts = 5
        summary_retry_limit = 3
        parse_retry_limit = 3
        max_content_length = WEBCONTENT_MAXLENGTH

        for attempt in range(max_attempts):
            content = self.wiki_readpages(url, mask_url_list, mask_entity_list)
            # print(content)
            
            if (
                content
                and not content.startswith("[Visit] Failed to read page.")
                and content != "[Visit] Empty content."
                and not content.startswith("[document_parser]")
            ):
                content = content[:max_content_length]
                messages = [{
                    "role": "user",
                    "content": EXTRACTOR_PROMPT.format(webpage_content=content, goal=goal)
                }]

                raw = self.call_server(messages)
                summary_retries = summary_retry_limit

                # Retry content summarization if output is too short
                while len(raw) < 10 and summary_retries > 0:
                    truncate_length = int(0.7 * len(content)) if summary_retries > 1 else 25000
                    print(
                        f"[Visit] Summary url[{url}] "
                        f"attempt {summary_retry_limit - summary_retries + 1}/{summary_retry_limit}, "
                        f"content length: {len(content)}, "
                        f"truncating to {truncate_length} chars"
                    )

                    content = content[:truncate_length]
                    messages = [{
                        "role": "user",
                        "content": EXTRACTOR_PROMPT.format(webpage_content=content, goal=goal)
                    }]
                    raw = self.call_server(messages)
                    summary_retries -= 1

                # Try to parse JSON response
                parse_retries = 0
                while parse_retries < parse_retry_limit:
                    try:
                        raw = json.loads(raw)
                        break
                    except Exception:
                        print(f"[Visit] Error parsing JSON response: {raw}")
                        raw = self.call_server(messages)
                        parse_retries += 1

                if parse_retries >= parse_retry_limit:
                    print(f"[Visit] Exceed the maximum number of retries for parsing JSON response: {raw}")
                    useful_information = (
                        f"The useful information in \"{url}\" for user goal \"{goal}\" as follows:\n\n"
                        "Evidence in page:\n"
                        "The provided webpage content could not be accessed. "
                        "Please check the URL or file format.\n\n"
                        "Summary:\n"
                        "The webpage content could not be processed, and therefore, "
                        "no information is available.\n\n"
                    )
                else:
                    useful_information = (
                        f"The useful information in \"{url}\" for user goal \"{goal}\" as follows:\n\n"
                        f"Evidence in page:\n{raw['evidence']}\n\n"
                        f"Summary:\n{raw['summary']}\n\n"
                    )

                return useful_information

            # 最后一轮失败处理
            if attempt == max_attempts - 1:
                print(f"[Visit] Failed to read page: {url}")
                return (
                    f"The useful information in \"{url}\" for user goal \"{goal}\" as follows:\n\n"
                    "Evidence in page:\n"
                    "The provided webpage content could not be accessed. "
                    "Please check the URL or file format.\n\n"
                    "Summary:\n"
                    "The webpage content could not be processed, and therefore, "
                    "no information is available.\n\n"
                )
